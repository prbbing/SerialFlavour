# A/B 训练分配扫描

本目录保存正文使用的 3M 配置。1M 和 5M 的配置见附录对应的
[Data Size Scaling](../data_size_scaling/)，可使用下文同一组启动器。

固定使用 122,077 参数的 Parallel Transformer，在每个总数据量下分别
扫描 upstream A-train / downstream B-train 的训练池分配比例。
Upstream loss 系数在每个配置中显式固定为：

```text
L = 1.0 * L_jet + 0.5 * L_origin + 1.5 * L_pair
```

## 数据与配置矩阵

沿用总数据 70/10/20 协议：

| 总数据量 | A+B 训练池 | 共享验证集 | Y-test |
|---|---:|---:|---:|
| 1M | 700,000 | 100,000 | 200,000 |
| 3M | 2,100,000 | 300,000 | 600,000 |
| 5M | 3,500,000 | 500,000 | 1,000,000 |

每个总数据量均有 100/0 到 50/50、步长 5 的 11 个配比，共 33 个配置。
新增 1M、5M 共 22 个配置，沿用现有模型、loss、调度器和 recipes；
上游 seeds 1–5 与下游 seeds 1–5 作 Cartesian 配对，后续再扩展上游 seeds。
每个数据量需 55 次上游和 1,500 次下游训练，两组新增实验共
110 次上游、3,000 次下游训练。

下表以原 3M 为例，比例仅作用于训练池；1M、5M 的 A/B 样本数分别为
700,000、3,500,000 乘对应百分比。
每个配置启用 `shared_validation: true`，其 A-val 和 B-val 共享对应总量的
验证数据，汇总数据量时只计一次；其他子集沿用事件互斥协议。
归一化统计仅由该配置的 A-train 拟合。

| A/B 比例 | A-train jets | B-train jets | 文件名后缀 |
|---|---:|---:|---|
| 100/0 | 2,100,000 | 0 | `a100_b000` |
| 95/5 | 1,995,000 | 105,000 | `a095_b005` |
| 90/10 | 1,890,000 | 210,000 | `a090_b010` |
| 85/15 | 1,785,000 | 315,000 | `a085_b015` |
| 80/20 | 1,680,000 | 420,000 | `a080_b020` |
| 75/25 | 1,575,000 | 525,000 | `a075_b025` |
| 70/30 | 1,470,000 | 630,000 | `a070_b030` |
| 65/35 | 1,365,000 | 735,000 | `a065_b035` |
| 60/40 | 1,260,000 | 840,000 | `a060_b040` |
| 55/45 | 1,155,000 | 945,000 | `a055_b045` |
| 50/50 | 1,050,000 | 1,050,000 | `a050_b050` |

每个数据量有 11 个实验 JSON，文件名格式为
`experiment1_ex_v2_p122k_n<N>m_a<AAA>_b<BBB>.json`，`N` 为 1、3、5。
`100/0` 的 `b_train=0` 且 `dnn_enabled=false`，作为 Transformer-only 基线；
其余配置均为 Transformer 加下游 refiner。

## 训练和验证

- Upstream 监控 A-val 加权 jet CE，学习率调度的 patience 为 8。Tabular DNN 和
  graph-DNN 监控 B-val 加权 jet CE，patience 为 4。两个阶段的初始 LR 均为
  `1e-3`，衰减系数为 0.5，最小 LR 为 `1e-5`，relative threshold 为 `1e-4`，
  cooldown 为 0。
- b/c/light 类别权重为 `[2, 2, 1]`。下游训练、B-val checkpoint 选择、
  early stopping 和学习率调度沿用同一加权 jet CE。

## 继承设置与实验标识

所有配置引用现有组件：

- `../../data/experiment1_ex_n<N>m.json`，对应 1M、3M、5M
- `../../parallel/experiment1_p122k.json`
- `../../refiner/dnn_default.json`

通过 `overrides.data` 指定各配置的 A/B 样本数及独立 split 目录，
通过 `overrides.parallel.loss_weights` 固定三个 loss 系数。
其余设置沿用组件，包括 `data_seed=42`、模型结构、类别权重、优化器、
学习率调度、upstream seeds 1–5 和 downstream seeds 1–5 的 Cartesian 配对。
非零 B-train 配置继承 recipes：
`DNN-embed`、`DNN-embed-double`、`DNN-origin`、`DNN-pair-no-statistics`、`DNN-pair`、`DNN-ori-pair`、`DNN-ori-pair-104`、`DNN-jet-embed-aux`、`DNN-graph-2layer`、`DNN-graph-1layer`、`DNN-graph-104`、`DNN-graph-2layer-32d`、`DNN-graph-2layer-jet`。
`DNN-graph-104` 使用一层消息传递、48 维 GNN 隐藏状态；图输出维度、上下文输入和分类器沿用 DNN-graph-1layer。在 48 维 track embedding 下共 40,483 个参数，比 DNN-graph-1layer 减少 19.1%。节点输入仍为 track embedding。
`DNN-graph-2layer-32d` 沿用 DNN-graph-2layer 的两层消息传递，仅将 GNN 隐藏维度从 64 改为 32；其余设置不变。在 48 维 track embedding 下共 37,171 个参数。
其中 `DNN-origin` 相对 `DNN-embed` 增加冻结 track-origin 概率的 attention 汇总，
`DNN-pair-no-statistics` 增加冻结 pair 概率加权的邻居 embedding 汇总，用于比较额外输入的作用。
`DNN-embed-double` 将同一个 global jet representation 拼接两次，与 `DNN-pair-no-statistics` 参数量相同，
用于比较相同参数量下额外 pair 信息的作用；它不增加输入信息或可表示的函数类别。

每个配置使用独立的 v2 实验名和 split 目录：

```text
结果：$SERIALFLAVOUR_RUN_ROOT/results/parallel_refine/<experiment.name>/
划分：$SERIALFLAVOUR_RUN_ROOT/parallel_refine/cache/splits/experiment1_ex_v2_n<N>m_a<AAA>_b<BBB>/
```

同一总数据量的 `comparison_group` 为
`experiment1_ex_v2_p122k_n<N>m_training_allocation`。
Markers 记录模型参数量、总数据量、训练池大小、A/B 比例和样本数、
下游启用状态及三个 loss 系数。
不同 A/B 比例对应不同的 split 请求；各自的数据索引和 processed cache
需在准备阶段生成并根据缓存标识复用，不假设不同配置使用同一份 A-train。

## GPU 生产训练脚本

按[根目录运行说明](../../../../README.md#run-a-training-experiment)设置
`SERIALFLAVOUR_JETSET` 和 `SERIALFLAVOUR_RUN_ROOT`。训练、缓存、评估和汇总
各阶段使用同一组路径。不同协议的入口如下。

| 协议 | 入口与前置条件 |
| --- | --- |
| 基础 disjoint 分配 | `allocation_sweep.sh`，覆盖 100/0 至 50/50 |
| 延伸至 5/95 | `extend_allocations.py` 默认跑 3M，`--total-m 1 5` 跑 1M 和 5M。先完成对应数据量的 50/50 split |
| 按分配复用 A-train | `matched_reuse.py --allocation-sweep`，使用各分配已有的 Transformer checkpoint。使用 `--stage all` 完成训练、锁定 Y 评估和聚合 |
| 固定 100/0 复用 A-train | `fixed_reuse.py`，使用已准备的 3M 100/0 split 和 checkpoint。使用 `--recipe DNN-embed` 重建包含 DNN-embed 的复用曲线所需结果 |

入口为 `scripts/production/allocation_sweep.sh`，通过
`TOTAL_M=1|3|5` 每次选择一个总数据量，默认仍为 3M。
三个 `all_configs` 分支分别显式列出各自的 11 个配置，
按本 README 表格中从 100/0 到 50/50 的顺序排列。
复用 `scripts/production/_recipe_queue.py` 和
`_seed_worker.py`，部署时需要这两个 worker 及其训练/评估依赖。

在 Linux GPU 节点激活训练环境后，从仓库根目录运行：

```bash
# 新增数据量：先分别检查，再在分配好的 GPU 上启动各组。
TOTAL_M=1 GPU_POOL="0 1 2 3" bash scripts/production/allocation_sweep.sh --dry-run
TOTAL_M=5 GPU_POOL="0 1 2 3" bash scripts/production/allocation_sweep.sh --dry-run

# 完整运行 1M；改为 TOTAL_M=5 则运行 5M。
TOTAL_M=1 GPU_POOL="0 1 2 3" bash scripts/production/allocation_sweep.sh

# 校验全部配置并显示本节点命令，不写日志、生成数据或启动训练。
GPU_POOL="0 1 2 3" bash scripts/production/allocation_sweep.sh --dry-run

# 只准备数据。
PREPARE_WORKERS=8 bash scripts/production/allocation_sweep.sh --prepare-only

# 运行完整训练、缓存生成、Y-test 评估和适用的跨 seed 聚合。
GPU_POOL="0 1 2 3" bash scripts/production/allocation_sweep.sh

# 后台运行。
mkdir -p logs/parallel_refine/experiment1_ex_v2
nohup env GPU_POOL="0 1 2 3" PYTHON=python \
  bash scripts/production/allocation_sweep.sh \
  > logs/parallel_refine/experiment1_ex_v2/launcher.log 2>&1 &
```

每个总数据量共 55 个 upstream 训练；10 个非零 B-train 配置各有
11 recipes × 5 upstream seeds × 5 downstream seeds，共 2,750 个 downstream
训练。`100/0` 仅准备 A-train、A-val 和 Y-test 的 processed cache，
跳过 B 缓存、下游训练和 DNN 对比结果生成。

数据准备按本节点配置顺序串行执行；之后队列按
`Parallel → B cache → recipe → Y cache → evaluation → prune` 依赖派发。
训练并发进行，配置之间可以交错执行，不等待前一配置全部结束。
每张 GPU 同时接收一个队列单元；每个 recipe 单元沿用现有 worker，
在同一 GPU 并发运行 5 个 downstream seeds。
`REFINE_GPUS` 默认为 GPU 数减一（最小为一），在 upstream 仍排队时限制
下游并发，upstream 队列清空后可使用其余 GPU。

多节点通过 `NODE_COUNT`（1–11）和 `NODE_RANK`（从 0 开始）按
`all_configs` 下标取模分片，各节点使用同一 `NODE_COUNT` 和不同 rank，
并访问相同的数据、processed cache、split 和结果路径。
这是独立任务并行，不是 DDP；GPU 由用户或作业系统提前分配。
例如四节点中的第一个节点运行：

```bash
NODE_COUNT=4 NODE_RANK=0 GPU_POOL="0 1 2 3" \
  bash scripts/production/allocation_sweep.sh
```

共享 processed-cache 目录的 `.locks/experiment1_ex_v2/` 中保存
数据准备锁和各节点分片启动锁，文件系统必须支持跨节点 `flock`。
各总数据量共用数据准备锁；1M、5M 使用带总量前缀的节点启动锁，
分别使用不同 GPU 资源时可独立运行，日志和队列状态按总量隔离。
各 A/B 比例使用自己的 split 和 A-train 归一化；prepared cache 仅按
实际数据标识命中复用，不能假定 11 组配置共用同一份预处理数据。

默认日志和状态目录为
3M 为 `logs/parallel_refine/experiment1_ex_v2/full/node<RANK>/`，
1M、5M 为 `logs/parallel_refine/experiment1_ex_v2/n<N>m/full/node<RANK>/`，包括 `stage1/`、
`scheduler.log`、`failed_jobs.log`、`units/`、`state/` 和 `aggregate/`。
重跑跳过已完成 seed，复用已完成 checkpoint；不完整训练阶段从头重训，
不恢复 epoch 或优化器状态。默认每阶段额外重试一次，耗尽后返回非零退出码。
每个 seed 评估成功后清理其 frozen/graph B/Y 缓存，保留 processed cache、
归一化统计、checkpoint、结果和日志。非零 B 配置在全部 5 个 upstream seeds
流程完成后生成 DNN 对比的跨 seed 聚合。

`GPU_POOL` 为不同数字设备 ID 的空格分隔列表；未设置时优先使用数字形式的
`CUDA_VISIBLE_DEVICES`，否则默认 `0 1 2 3`。
`TOTAL_M`、`PYTHON`、`PREPARE_WORKERS`、`RETRIES`、`PATIENCE`、`REFINE_GPUS`、
`LOG_BASE`、`MIN_FREE_GB`、`SPACE_PATH` 的含义见脚本 `--help`。
默认在准备和队列启动前检查 `/data` 至少有 200 GiB 空闲；这是启动门槛，
不是整个 11 组实验的空间估计。

跨总数据量的比较沿用各自的 70/10/20 划分；验证集和测试集大小随总量改变，
现有 split 逻辑不保证不同总量或不同 A/B 配比的训练集嵌套。


## Refiner comparisons

基础配置一次训练并评估 `dnn_default.json` 中的全部配方，每个有 B-train 的分配
执行 5 个 upstream seeds × 5 个 downstream seeds。`DNN-pair`、
`DNN-pair-no-statistics`、`DNN-ori-pair` 和 `DNN-ori-pair-104` 共用同一
Transformer 和锁定的 Y-test。双 embedding 和图宽度对照也由同一次运行生成。

3M 75/25 使用[仓库根目录的默认实验](../../../../README.md#run-a-training-experiment)。
1M 和 5M 用本页的分配扫描命令选择对应的 `TOTAL_M`，配方集合由对应的基础配置指定。
