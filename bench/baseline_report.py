from pathlib import Path

import pandas as pd

from aqdsa.report import table

O = Path("results/e43")
raw = pd.concat(
    [
        pd.read_csv(max(O.glob("timings*.csv"), key=lambda x: x.stat().st_mtime)),
        pd.read_csv(O / "short.csv"),
    ]
)
assert raw.groupby(["n", "batch", "mode", "method", "stage", "layer"]).size().eq(25).all()
df = (
    raw.groupby(["n", "batch", "mode", "method", "stage", "layer"])
    .us.median()
    .groupby(level=[0, 1, 2, 3, 4])
    .median()
    .unstack()
    .reset_index()
)
assert len(df) == 80
df["prepare"] = df.ready - df.encode
df["eq_add"] = df["eq"] - df.encode
df["projection"] = df.proj - df["eq"]
df["pack"] = df.ready - df.proj
df["scan"] = df.pre - df.ready.fillna(df.encode)
df["top"] = df.total - df.pre
df["top_pct"] = 100 * df.top / df.total
df["scan_pct"] = 100 * df.scan / df.total
df["pre_pct"] = 100 - df.top_pct
df.to_csv(O / "breakdown.csv", index=False)
k = ["n", "batch", "mode"]
native = df[df.method.str.startswith("native")].sort_values("total").drop_duplicates(k)
r = pd.concat([native, df[df.method.str.startswith("g")]]).sort_values(k + ["method"])
r = r.merge(native[k + ["total", "pre"]].rename(columns={"total": "base", "pre": "base_pre"}), on=k)
r["speedup"] = r.base / r.total
r["pre_speedup"] = r.base_pre / r.pre
r.to_csv(O / "comparison.csv", index=False)
a = r.query("n==131072")
print(a.round(2).to_string(index=False))
print(
    r.query('mode=="cold"')[k + ["method", "pre", "total", "top_pct", "speedup"]]
    .round(2)
    .to_string(index=False)
)
live = (
    pd.read_csv(O / "live.csv")
    .groupby(["method", "stage", "layer"])
    .us.median()
    .groupby(level=[0, 1])
    .median()
    .unstack()
)
print(live)
live.to_csv(O / "live_summary.csv")
p = live.reset_index()
summary = a[
    ["batch", "mode", "method", "encode", "prepare", "scan", "pre", "top", "total", "top_pct", "speedup"]
]
inc = live.copy()
inc["scan"] = inc.pre - inc.setup.fillna(0)
inc["select"] = inc.total - inc.pre
inc["setup"] = inc.setup - inc["eq"]
inc["eq"] = inc["eq"] - inc.enc
inc = inc[["enc", "eq", "setup", "scan", "select", "total"]]
inc.to_csv(O / "live_increments.csv")
print((inc.div(inc.total, axis=0) * 100).round(2))
print(r.query('batch==1 and mode=="warm"')[["n", "method", "pre", "total", "stable"]])
report = f"""# E43　16 组和 32 组单层 Decode 路由时间

使用 E41 的 16 组和 E39 的 32 组权重。时间单位为微秒，批量 8 是整批耗时。范围从新 Indexer Key 写入或编码到选出 2048 项，未包含上游 Q/K/W 投影、后续注意力和模型其他模块。

## 128K 优化内核

{table(summary)}

GPU 采用 RTX 4090，单卡跑第 0、6、13、20、26 层，同一批真实历史和末位置 Query。原生 DSA 对每个形状取矩阵乘法加归约与 warp 融合两种实现中总延迟较低的一种。各方法都输出 FP32 分数，再调用相同的 torch.topk(sorted=False)。此计时不保证与稳定全排序在边界同分时选择同一组索引。对 CUDA 位运算打分检查展开二进制内积，新 Key 逐字节对照。每项 CUDA Graph 随机顺序 25 轮，先按层取中位数再取五层中位数。冷缓存计时前写入 192 MiB，热缓存先预热再回放 8 次。

encode 为写入或编码，prepare 为有效 Query、投影与位打包，scan 为扫描打分，pre 为前三项合计，top 为选择阶段。用累积路径中位数相减估算各阶段增量，短阶段受约 1 μs 计时粒度、调度和缓存状态影响，尤其是 EQ、投影和打包细项，不能视为独立内核时间。top_pct 为选择占比（%）。

## 16K 单请求 E42 执行路径

{table(p)}

用真实 16K 捕获的最后位置回放 E42 的 Direct 和原生评分代码。单层、缓存追加之后到输出索引，不含前后公共步骤。原生 FP32 einsum、ReLU 加权及 sorted topk，PQ 包含 Python 调用、PyTorch 单 Key 编码、EQ、Scan 对象构建、位打分和稳定全排序。表中各列都是累计时间，enc 到编码，eq 到有效查询，setup 到构造 Scan 对象，pre 到打分结束，total 到输出索引。使用同步墙钟，重复 32 次取均值、21 轮取中位数，再取五层中位数。这里保留实际调用开销，不能与 CUDA Graph 数值直接相除。

### 16K 实际调用的估算增量（μs）

{table(inc.reset_index())}

16 组和 32 组的单 Key 编码与 EQ 共占大约 63% 和 67%。先复用历史码和预分配缓冲，将单 Key 编码与 EQ 接到已有内核，再测全模型。短序列下稳定排序可能更快，若要改变选择算法，需要保留同分时早位置优先的规则。

### 相同候选选择策略对比

{table(r.query('n in [16384,131072] and mode=="warm"')[["n", "batch", "method", "pre", "total", "stable"]])}

total 使用未排序 Top-K，stable 使用完整稳定排序。16K 时两种选择的相对速度与 128K 不同。稳定排序仅用于测量，不能以未排序 Top-K 直接替代 E42 的同分处理。

## 不同上下文的冷缓存对比

{table(r.query('mode=="cold"')[["n", "batch", "method", "pre", "total", "top_pct", "speedup"]])}

256K 为配置上限外推。所有冷热缓存、两个原生实现和稳定全排序的对照在 breakdown.csv，stable 为完整路径改用稳定全排序的时间。复现使用 ./run.sh baseline。
"""
(O / "REPORT.md").write_text(report)
