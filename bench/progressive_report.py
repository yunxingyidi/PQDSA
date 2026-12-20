from pathlib import Path

import pandas as pd

from pqdsa.report import pilot, table

O = Path("results/e45")


def read(p):
    return pd.concat([pd.read_csv(O / f"{p}{i}.csv") for i in pilot])


a = read("time")
c = read("check")
keys = ["n", "batch", "g", "mode"]
assert len(a) == 5 * 12 * 8 * 2 * 25 and len(c) == 60
d = a.groupby(keys + ["layer", "stage"]).us.median().unstack()
d.to_csv(O / "layers.csv")
d = d.groupby(level=keys).median().reset_index()
d["speed"] = d.full / d.high
d["bit_gain"] = d.control / d.high
d["baseline_score"] = d.full_scan - d.prep
d["baseline_top"] = d.full - d.full_scan
d["threshold"] = d["sample"] - d.prep
d["filter"] = d.high_scan - d["sample"]
d["final"] = d.high - d.high_scan
d.to_csv(O / "summary.csv", index=False)
cols = ["n", "batch", "g", "full", "control", "high", "speed", "bit_gain"]
cold = d.query("mode=='cold'")
print(table(cold[cols]))
print(table(d.query("mode=='warm'")[cols]))
print(c[["fallback", "torch_tie_diff", "batch"]].sum())
warp = pd.read_csv(O / "warp.csv").groupby("g")[["token", "warp"]].mean().reset_index()
stages = d.query("n==131072")[
    ["batch", "g", "mode", "prep", "baseline_score", "baseline_top", "threshold", "filter", "final"]
]
report = f"""# E45　高 4 位渐进打分的 GPU 验证

RTX 4090 单卡 Decode 单层 Indexer，从新 Key 编码到输出 2048 个位置。沿用 E43 的 0、6、13、20、26 层及每批前 1 或 8 个真实样本末位置，256K 为外推。每种配置随机交错计时 25 轮 CUDA Graph，取各层中位数后再取五层中位数。单位为整批 μs。冷缓存每轮先写 192 MiB，热缓存预热后回放 8 次。未计投影输入生成、后续注意力和模型其余部分。

- full 为 E43 完整 PQ 位打分加 torch.topk(sorted=False)。
- control 对每个请求按步长 16、层号模 16 为偏移抽样，取第 160 高分为阈值。再对全历史做完整 8 位打分，压缩达到阈值的位置，使用块内基数选择输出 2048 项。
- high 为方法 2，与 control 共用阈值和选择逻辑。抽样时顺便计算每个位置块低 4 位最大贡献。全历史扫描时先用高 4 位和该上界排除不可能入选的位置，原地补算其余位置低 4 位。两个新路径均包含不足 2048 时的全量回退检查，按位置升序处理边界同分。抽样会额外读取索引，临时缓冲区按最坏长度预分配。
- speed 为 full / high，bit_gain 为 control / high。128K 冷缓存加速主要来自替换全历史选择。热缓存下批量 8 可观察到低位跳算的额外收益。冷缓存约 1 μs 的差异接近计时粒度。

## 冷缓存

{table(cold[cols])}

## 热缓存

{table(d.query("mode=='warm'")[cols])}

## 128K 分阶段时间

两条路径共用 prep。原路径再加 baseline_score、baseline_top。方法 2 再加 threshold、filter 和 final，依次为样本打分及阈值、渐进打分及候选压缩与回退检查、最终选择。各项由累积中位数相减估计。

{table(stages)}

## 正确性与低位分支

共 {c.batch.sum()} 个请求实例，包含批量重叠。两个新路径与稳定全排序的 Top-2048 集合逐行一致。自然回退 {c.fallback.sum()} 次，另逐批强制清零计数验证回退。torch.topk 与稳定选择集合不同的请求数为 {c.torch_tie_diff.sum()}，其接口不保证同分稳定。回退慢路径未计入自然未触发的时间。

128K 批量 8 回放同一批数据，按上界统计需要补算低位的 Token 比例和至少一个线程需要补算的 warp 比例。该比例由数学判定计算，未测硬件指令计数。

{table(warp)}

复现运行 ./run.sh progressive。原始逐轮计时见 time*.csv，分层中位数见 layers.csv，检查记录见 check*.csv。
"""
(O / "REPORT.md").write_text(report)
