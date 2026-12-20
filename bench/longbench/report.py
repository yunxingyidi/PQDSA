import json
import sys

import numpy as np
import pandas as pd

from pqdsa.report import table
from bench.longbench.config import layout, topk, trained
from bench.longbench.metrics import metric, scorer
from bench.longbench.run import O, read, sample, source, tasks

modes = ["native", "g16", "g32"]


def summarize(partial=False):
    rows = sample()
    pairs = []
    answers = []
    replay = read(O / "replay.json")
    for r in rows:
        f = O / "parts" / (r["key"] + ".json")
        if not f.exists() and partial:
            continue
        obj = read(f)
        assert obj["key"] == r["key"] and obj["sha"] == r["sha"] and obj["weights"] == replay["weights"]
        preds = obj["predictions"]
        assert all(len(preds[m]["ids"]) <= r["limit"] for m in modes)
        text = {m: preds[m]["text"] for m in modes}
        scores = {m: metric(r, text[m]) * 100 for m in modes}
        assert abs(scores["native"] - 100 * read(source / "scores" / f.name)["native"]) < 1e-7
        rec = dict(task=r["task"], key=r["key"], length=r["length"], original=r["original"], **scores)
        rec.update(
            delta=scores["g32"] - scores["g16"],
            equal=preds["g32"]["ids"] == preds["g16"]["ids"],
            same16=preds["g16"]["ids"] == preds["native"]["ids"],
            same32=preds["g32"]["ids"] == preds["native"]["ids"],
        )
        pairs.append(rec)
        answers.append(dict(**rec, answers=r["answers"], predictions=text))
    df = pd.DataFrame(pairs)
    print("Paired", len(df))
    if not len(df):
        return
    print(df.groupby("task")[modes + ["delta", "equal"]].mean().round(2))
    print(
        "Win tie loss", sum(df.delta > 0), sum(df.delta == 0), sum(df.delta < 0), "same", sum(df.equal)
    )
    if partial:
        return
    assert len(df) == 60 and df.key.nunique() == 60
    df.to_csv(O / "items.csv", index=False)
    (O / "answers.jsonl").write_text("".join(json.dumps(a, ensure_ascii=False) + "\n" for a in answers))
    bytask = df.groupby("task")[modes + ["delta"]].mean().reindex(tasks)
    for task in tasks:
        qa = [a for a in answers if a["task"] == task]
        assert len(qa) == 12
        for m in modes:
            score = scorer(
                task,
                [a["predictions"][m] for a in qa],
                [a["answers"] for a in qa],
                next(r["all_classes"] for r in rows if r["task"] == task),
            )
            assert abs(score - bytask.loc[task, m]) < 0.00501
    bytask.loc["macro"] = bytask.mean()
    print(bytask.round(4))
    bytask.to_csv(O / "scores.csv")
    rng = np.random.default_rng(42)
    contrasts = []
    for left, right in [("g32", "g16"), ("g16", "native"), ("g32", "native")]:
        v = (df[left] - df[right]).values
        mat = np.stack(
            [(df[df.task == task][left] - df[df.task == task][right]).values for task in tasks]
        )
        boot = np.stack([rng.choice(s, (30000, 12)).mean(1) for s in mat], 1).mean(1)
        lo, hi = np.quantile(boot, [0.025, 0.975])
        contrasts.append([left, right, v.mean(), lo, hi, sum(v > 0), sum(v == 0), sum(v < 0)])
    contrasts = pd.DataFrame(
        contrasts, columns=["方法", "对照", "分差", "下界", "上界", "胜", "平", "负"]
    )
    print(contrasts)
    contrasts.to_csv(O / "contrasts.csv", index=False)
    lens = (
        df.assign(bucket=np.where(df.length <= 8192, "4K–8K", "8K–16K"))
        .groupby("bucket")
        .agg(n=("key", "size"), g16=("g16", "mean"), g32=("g32", "mean"), delta=("delta", "mean"))
    )
    lens.to_csv(O / "lengths.csv")
    wins = (
        df.assign(win=df.delta > 0, tie=df.delta == 0, loss=df.delta < 0)
        .groupby("task")[["win", "tie", "loss", "equal"]]
        .sum()
    )
    wins.to_csv(O / "wins.csv")
    blank = (
        pd.DataFrame(
            [
                {"task": row["task"], **{m: int(not row["predictions"][m].strip()) for m in modes}}
                for row in answers
            ]
        )
        .groupby("task")
        .sum()
    )
    blank.to_csv(O / "blank.csv")
    differences = df.query("delta!=0")[["key", "length", "native", "g16", "g32", "delta"]]
    differences.to_csv(O / "differences.csv", index=False)
    val = bytask.loc["macro"]
    text = f"""# E42　LongBench v1 配对生成测试

16 组宏平均 {val.g16:.2f}，32 组 {val.g32:.2f}，原生 DSA {val.native:.2f}。两种量化路由有 {df.equal.sum()} 道题的完整生成 Token 完全相同。32 组减 16 组的分差为 {val.delta:+.2f}，按任务分层的 95% 配对自助区间为 [{contrasts.iloc[0, 3]:.2f}, {contrasts.iloc[0, 4]:.2f}]。

## 任务分数

{table(bytask.reset_index())}

使用 LongBench v1 原始评分函数，分数范围为 0 至 100。前三项为问答 F1，passage_retrieval_en 为英文段落检索分数，lcc 为代码相似度。delta 为 32 组减 16 组。各任务独立取 12 道题，汇总时任务等权。

## 逐题配对

{table(contrasts)}

每个任务内部有放回抽取题目，两种方法始终使用同一组抽样题号，重复 30000 次。统计区间只反映本次样本内的抽样变化。equal 为完整 Token 序列一致的题数，tie 为评分相同的题数。

{table(wins.reset_index())}

## 有分差的全部题目

{table(differences)}

hotpotqa_0196 的参考年份为 1998，32 组和原生 DSA 的答案首行均为 1998，16 组为 1970。multifieldqa_zh_0167 上 16 组回答了松本零士，32 组与原生仅生成换行。词语重合或代码相似度分差不一定对应正确性差异，例如 lcc_0410 的两种量化输出均未补全目标代码行。

### 仅生成空白字符或空输出的题数

{table(blank.reset_index())}

## 实验设置和局限

使用当前 DeepSeek-V2-Lite-DSA 的全部 27 层，使用{"重新训练" if trained else "固定"}权重，选择模式为 {topk}。每个位置分别为 16 B 和 32 B，均使用{"每块 " + str(layout.size) + " Token" if layout.size else "全层共享码本"}、Gaussian EQ、一阶 8-bit，直接检索 Top-2048。预填充和逐步解码均采用各自路由，无精排。两种方案分别从提示开始贪心生成。使用已有 E26 流水线、官方提示、生成长度和 16K 头尾截断。原生结果来自 pq_full 的 16K 记录，逐条核对输入哈希和原生评分，抽查一题原生前八个生成 Token。每层的编码打分抽查对照展开的二进制特征点积。

在推理前按固定种子 E42-2026-加任务名抽样，只取输入超过 4096 Token 的题目。每项最多 4 题来自 4K 至 8K，其余来自超过 8K 的样本。共 {sum(df.length > 8192)} 题超过 8K。实际范围 {df.length.min()} 至 {df.length.max()}，平均 {df.length.mean():.0f}，{sum(df.original > 16384)} 题发生截断。长度组的任务构成不同，不能用分组均值估计变长的因果影响。仅为五任务小样本，不能代表完整 LongBench 或 32K 以上场景。

复现运行 ./run.sh longbench --block-size {layout.size} --topk {topk}{" --trained" if trained else ""}。见 manifest.json、items.csv、answers.jsonl 和 parts 目录。
"""
    (O / "REPORT.md").write_text(text)


if __name__ == "__main__":
    summarize("--partial" in sys.argv)
