# AQDSA

主线为 DeepSeek-V2-Lite-DSA 的 16×1 和 32×1 单级 PQ 路由。27 层均使用 RoPE 后的 Indexer Key、Gaussian Effective Query、一阶二进制打分和直接 Top-2048。每组 256 个码字，每个权重保留符号和 8 位幅值。没有原始 Key 精排。

| 方法 | 每组维度 | 每 Token 索引 | 固定权重 | 训练 |
|---|---:|---:|---|---|
| 16×1 | 8 | 16 B | weights/16x1 | E41 best，5760 至 8640 步，逐层验证选优 |
| 32×1 | 4 | 32 B | weights/32x1 | E39 early，480 步内逐层验证选优 |

## 快速使用

在项目根目录运行。默认使用 ~/miniconda3/envs/kvquant，可用 AQDSA_ENV 指向其他环境。目标 GPU 为 RTX 4090，默认模型目录为 /mnt/home/ztr/Model/DeepSeek-V2-Lite-DSA，可用 DSA_MODEL 覆盖。Git 仓库仅包含代码。运行检查、训练和回放前需单独准备 `data/` 中的捕获数据和 `weights/` 中的权重。历史结果位于本地 `results/`，不随仓库分发。

程序沿用当前环境或调度器设置的 `CUDA_VISIBLE_DEVICES`，不会检查 GPU 是否空闲。单卡任务使用第一张可见卡，LongBench 需要生成预测时按顺序使用前两张可见卡。未设置时使用 CUDA 默认顺序。共享服务器上请提前指定已分配的设备。示例中的编号仅供参考。

```bash
CUDA_VISIBLE_DEVICES=0 ./run.sh train 16 0
CUDA_VISIBLE_DEVICES=1 ./run.sh recall 0
CUDA_VISIBLE_DEVICES=2 ./run.sh baseline
CUDA_VISIBLE_DEVICES=2,3 ./run.sh longbench
```

```bash
./run.sh check                           # CPU 核对固定权重、形状和数据清单
./run.sh build                           # 修改 CUDA 后重新编译
./run.sh test                            # GPU 分块、同分、因果掩码、跨块解码
./run.sh recall 0 --topk progressive     # 用两套固定权重测试第 0 层
./run.sh summary                         # 汇总已有 27 层固定权重结果
```

## 方法代码

| 功能 | Python | CUDA |
|---|---|---|
| 分块与权重路径 | [blocks.py](aqdsa/methods/blocks.py)、[weights.py](aqdsa/weights.py) | 由扫描入口传入块宽 |
| PQ 编码、训练时的软分配梯度 | [pq.py](aqdsa/methods/pq.py) | [encode.cuh](cuda/encode.cuh) |
| Gaussian EQ 与原生打分 | [query.py](aqdsa/methods/query.py) | [query.cuh](cuda/query.cuh)、[native.cuh](cuda/native.cuh) |
| 一阶 8-bit 权重投影、打分 | [binary.py](aqdsa/methods/binary.py) | [score.cuh](cuda/score.cuh) |
| GPU 运行时和缓存 | [scan.py](aqdsa/methods/scan.py) | [pq.cu](cuda/pq.cu) |
| Top-2048 选择、抽样阈值与回退 | [topk.py](aqdsa/methods/topk.py) | [progressive.cu](cuda/progressive.cu) |

## 训练

入口为 [scripts/train.py](scripts/train.py)。[训练目录](aqdsa/training/) 中的 data、sampling、initialize、loss 和 trainer 分别负责加载数据、分层采样、初始化、排序损失与训练循环。可附加层号，省略时训练完整 27 层。

```bash
./run.sh train 16 0 6                   # 默认 8K，训练第 0、6 层
./run.sh train 32 0 --block-size 0      # 单层共享一套码本
./run.sh train 32 0 --block-size 4096   # 每 4096 个位置独立训练
```

分块单位为 Token。训练、召回测试和 LongBench 共用同一参数。固定权重仅适用于 8192。其余布局需要先按目标配置训练，再加 --trained 读取新权重。

| --block-size | 128K 内每层码本套数 | 32×1 的训练输出目录 |
|---|---:|---|
| 0 | 1，所有位置共享 | results/train/shared/32x1 |
| 4096 | 32 | results/train/block_4096/32x1 |
| 8192（默认） | 16 | results/train/32x1 |
| 16384、32768、65536、131072 | 8、4、2、1 | results/train/block_对应长度/32x1 |

每层保存 transform、centers、basis 和 bias。weights/eq 提供固定 EQ 统计量。weights/SHA256SUMS 记录全部 81 个固定文件的哈希。新训练结果独立存放。训练和回放按层跳过已有结果，更换同一配置的训练配方前应先移走对应训练与回放目录。

## 召回与任务测试

[scripts/recall.py](scripts/recall.py) 调用 [evaluation/recall.py](aqdsa/evaluation/recall.py)。省略 --groups 时同时测试两套方法。省略层号时测试 27 层。

```bash
./run.sh recall 0 --groups 32 --trained --block-size 0 --topk progressive
./run.sh recall 0 --groups 32 --trained --block-size 4096 --topk threshold
./run.sh recall --topk stable
./run.sh summary results/recall         # 汇总完整 27 层的新回放
./run.sh longbench                      # 校验并续跑 16K 五任务子集
./run.sh scores                         # 仅重新评分
```

| --topk | 选择方法 |
|---|---|
| stable（默认） | 完整打分。LongBench 稳定排序，召回统计用等价的阈值与同分计数 |
| threshold | 抽取 1/16 位置估计阈值，全量 8 位打分后压缩候选 |
| progressive | 使用同一阈值，先算高 4 位，通过上界筛选后补算低 4 位 |

两种优化均在候选不足时回退全量打分。同分优先较早位置。优化内核返回无序索引集合。召回测试额外计算完整分数，核对优化结果并统计 Coverage@4096，耗时不作为性能数据。

[scripts/longbench.py](scripts/longbench.py) 支持同样的 --block-size、--trained 和 --topk。它对比两套配置，重训模式需要两套完整的 27 层权重。非默认结果与 results/e42 分开保存。使用 ./run.sh scores 时传入与生成时相同的参数。

## 评测目录

- [bench/longbench/](bench/longbench/) 负责 LongBench 任务评测，包括模型加载、双卡推理、生成与评分。[scripts/longbench.py](scripts/longbench.py) 是命令行入口。
- [bench/](bench/) 下的 baseline 和 progressive 分别负责单层延迟和 GPU 选择器对照。live.py 复用 LongBench 的路由实现。
- [aqdsa/evaluation/](aqdsa/evaluation/) 负责基于捕获数据的召回率和覆盖率评估。

## 性能实验

两组基准均使用固定的 8192 Token 分块配置，重新运行会更新本地结果。

| 命令 | 内容 | 输出目录 |
|---|---|---|
| `./run.sh baseline` | 单层 Decode 路由延迟 | `results/e43/` |
| `./run.sh progressive` | GPU Top-2048 选择器对照 | `results/e45/` |

召回率按层、文档及 Query 位置对齐，Recall@2048 和 Coverage@4096 以百分数表示。训练长度为 16K 至 128K。256K 超过模型的 160K 配置，分块时超过 128K 的位置复用最后一块参数。
