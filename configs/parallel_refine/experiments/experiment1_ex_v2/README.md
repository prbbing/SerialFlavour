# Experiment 1 EX V2：1M、3M、5M 数据的 A/B 训练分配扫描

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
请求中的 `85/150` 按 `85/15` 处理；已补充 `75/25`。
`100/0` 的 `b_train=0` 且 `dnn_enabled=false`，作为 Transformer-only 基线；
其余配置均为 Transformer 加下游 refiner。

## v2 相对于之前实验的变动

### 配置矩阵与实验身份

以下对比以仓库当前的 `../../Archived/experiments/experiment1_ex/` 配置为准：

| 项目 | 原 Experiment 1 EX | Experiment 1 EX V2 |
|---|---|---|
| 总数据量 | 1M–6M，每种数据量扫描 7 个比例，共 42 组 | 原固定 3M；新增 1M、5M，各扫描 11 个比例 |
| A/B 比例 | 100/0、95/5、90/10、85/15、80/20、75/25、70/30 | 保留原 7 个比例，新增 65/35、60/40、55/45、50/50 |
| Upstream loss 权重 | 从共享 Parallel 组件继承 1、0.5、1.5 | 每个实验 JSON 显式固定 1、0.5、1.5，并记录到 markers |
| 实验与输出身份 | `experiment1_ex_p122k_...` | 独立的 `experiment1_ex_v2_p122k_...` 及 comparison group |
| Split 目录 | `experiment1_ex_n<N>m_a..._b...` | 独立的 `experiment1_ex_v2_n<N>m_a..._b...` |

Loss 权重的数值没有改变；v2 将其显式写入配置，便于检查实验条件。
122,077 参数的模型结构、总数据 70/10/20 协议、A/B 共享验证、
`data_seed=42`、A-train 归一化、类别权重和 5 × 5 seed 配对保持一致。
下游 recipes 沿用当前 `dnn_default.json`，没有在 v2 中另行修改。
已有比例在去除实验身份与 split 目录差异后，当前解析出的训练设置一致。
独立 split 目录不代表索引内容一定不同；与历史划分是否一致，需核对
实际生成的 `index_sha256`。

### 当前训练流程相对于早期版本的修订

V2 配置继承当前代码中已经合入的两项训练流程修订：

- `ed39f64` 引入验证集驱动的 `ReduceLROnPlateau` 学习率衰减。
  Upstream 监控 A-val 加权 jet CE，patience 为 8；tabular DNN 和
  graph-DNN 监控 B-val 加权 jet CE，patience 为 4。
  两阶段初始 LR 均为 `1e-3`，衰减系数 0.5，最低 LR 为 `1e-5`，
  relative threshold 为 `1e-4`，cooldown 为 0。
- `83740c3` 将下游 tabular DNN 和 graph-DNN 的 jet CE 与 upstream
  的类别权重对齐，当前 b/c/light 权重为 `[2, 2, 1]`。
  同一加权 CE 用于下游训练、B-val checkpoint 选择、early stopping 和
  学习率调度；下游监督仍只有 jet 标签，不增加 origin/pair 标签监督。

这些修订已经作用于共享组件和训练入口，因此当前重新运行原
`experiment1_ex` 配置也会使用它们；它们并非只对 v2 生效。
与早期已完成结果比较时，应核对该次运行保存的 resolved config、
loss/class weights、scheduler 信息及代码版本。本次未审计历史运行产物，
不据旧实验名推断某个历史结果是否使用了上述修订。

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
`F1_embed`、`F1_double`、`F2_origin`、`F2_vertex`、`F3_embed_aux`、`F4_all`、`FG2`、`FG2s`、`FG1_48d`、`FG2_32d`、`FG4`。
`FG1_48d` 使用一层消息传递、48 维 GNN 隐藏状态；图输出维度、上下文输入和分类器沿用 FG2s。在 48 维 track embedding 下共 40,483 个参数，比 FG2s 减少 19.1%。节点输入仍为 track embedding。
`FG2_32d` 沿用 FG2 的两层消息传递，仅将 GNN 隐藏维度从 64 改为 32；其余设置不变。在 48 维 track embedding 下共 37,171 个参数。
其中 `F2_origin` 相对 `F1_embed` 增加冻结 track-origin 概率的 attention 汇总，
`F2_vertex` 增加冻结 pair 概率加权的邻居 embedding 汇总，用于比较额外输入的作用。
`F1_double` 将同一个 global jet representation 拼接两次，与 `F2_vertex` 参数量相同，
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
| 基础 disjoint 分配 | `run_experiment1_ex_v2_full.sh`，覆盖 100/0 至 50/50 |
| 延伸至 5/95 | `run_experiment1_ex_v2_disjoint_3m_extension.py` 或 `run_experiment1_ex_v2_disjoint_1m_5m_extension.py`，先完成对应数据量的 50/50 split |
| 按分配复用 A-train | `run_experiment1_ex_v2_refiner25.py --allocation-sweep`，使用各分配已有的 Transformer checkpoint。按 `--stage prepare`、`train`、`evaluate` 顺序运行 |
| 固定 100/0 复用 A-train | `run_experiment1_ex_v2_reuse_scan.py`，使用已准备的 3M 100/0 split 和 checkpoint。使用 `--recipe F1_embed` 重建包含 DNN-embed 的复用曲线所需结果 |

入口为 `scripts/production/run_experiment1_ex_v2_full.sh`，通过
`TOTAL_M=1|3|5` 每次选择一个总数据量，默认仍为 3M。
三个 `all_configs` 分支分别显式列出各自的 11 个配置，
按本 README 表格中从 100/0 到 50/50 的顺序排列。
复用 `scripts/production/run_experiment1_ex_recipe_queue.py` 和
`run_experiment1_ex_seed.py`，部署时需要这两个 worker 及其训练/评估依赖。

在 Linux GPU 节点激活训练环境后，从仓库根目录运行：

```bash
# 新增数据量：先分别检查，再在分配好的 GPU 上启动各组。
TOTAL_M=1 GPU_POOL="0 1 2 3" bash scripts/production/run_experiment1_ex_v2_full.sh --dry-run
TOTAL_M=5 GPU_POOL="0 1 2 3" bash scripts/production/run_experiment1_ex_v2_full.sh --dry-run

# 完整运行 1M；改为 TOTAL_M=5 则运行 5M。
TOTAL_M=1 GPU_POOL="0 1 2 3" bash scripts/production/run_experiment1_ex_v2_full.sh

# 校验全部配置并显示本节点命令，不写日志、生成数据或启动训练。
GPU_POOL="0 1 2 3" bash scripts/production/run_experiment1_ex_v2_full.sh --dry-run

# 只准备数据。
PREPARE_WORKERS=8 bash scripts/production/run_experiment1_ex_v2_full.sh --prepare-only

# 运行完整训练、缓存生成、Y-test 评估和适用的跨 seed 聚合。
GPU_POOL="0 1 2 3" bash scripts/production/run_experiment1_ex_v2_full.sh

# 后台运行。
mkdir -p logs/parallel_refine/experiment1_ex_v2
nohup env GPU_POOL="0 1 2 3" PYTHON=python \
  bash scripts/production/run_experiment1_ex_v2_full.sh \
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
  bash scripts/production/run_experiment1_ex_v2_full.sh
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

本地仅验证配置、Bash 语法和 dry-run 调度命令，未准备真实数据、
训练模型或进行 Y-test 评估。

跨总数据量的比较沿用各自的 70/10/20 划分；验证集和测试集大小随总量改变，
现有 split 逻辑不保证不同总量或不同 A/B 配比的训练集嵌套。
新增配置不代表训练已经完成，结果应以生产运行后的评估产物为准。

## 在已有 upstream 上补跑输入与 GNN 容量实验

专用入口 `scripts/production/run_experiment1_ex_v2_refine.sh` 调用同目录下的
`run_experiment1_ex_v2_refine.py`，默认只训练 B 上的 5 个新增配方：
`F1_double`、`F2_origin`、`F2_vertex`、`FG1_48d`、`FG2_32d`。
它不会调用 upstream 训练或数据重新划分，也不会修改原实验 manifest。

脚本在父配置同目录创建 `<parent.name>_refine_inputs_v1.json`，完整继承父配置
的组件引用和 data/parallel overrides，显式指定 `upstream_experiment_name` 为原
upstream 身份。新 manifest、refiner 和评估结果写入独立的扩展实验目录。
运行前需要原 split 文件、所选 upstream seeds 的 `best_jet.pt`（或配置指定的
checkpoint）和 `last.pt`；脚本在启动所有任务前检查它们存在。仍应核对历史
resolved config 与当前共享组件的 upstream/data 设置一致，文件存在不代表配置一致。

```bash
# 仓库根目录；只检查计划，不写配置、日志或缓存，也不检查远端 checkpoint。
TOTAL_M=3 GPU_POOL="0 1 2 3" bash scripts/production/run_experiment1_ex_v2_refine.sh \
  --allocation 75 --dry-run

# 先补跑 3M、75/25；每个配方包含 5 upstream × 5 downstream seeds。
TOTAL_M=3 GPU_POOL="0 1 2 3" bash scripts/production/run_experiment1_ex_v2_refine.sh \
  --allocation 75

# 省略 --allocation 时，补跑该总量的全部 10 个非零 B 分配。
TOTAL_M=1 GPU_POOL="0 1 2 3" bash scripts/production/run_experiment1_ex_v2_refine.sh

# 配置锁定后，显式生成 Y 缓存并评估；不会重复下游训练。
TOTAL_M=3 GPU_POOL="0 1 2 3" bash scripts/production/run_experiment1_ex_v2_refine.sh \
  --allocation 75 --stage evaluate
```

`--allocation` 可以重复，例如 `--allocation 75 --allocation 80`；`100/0` 自动跳过。
Python 入口顶部的 `PARENT_CONFIGS` 按 1M、3M、5M 显式列出全部 33 个父配置，
运行时从该清单选择，不通过字符串模板推导文件名；启动输出逐项列出所选父配置及扩展配置路径。
`--seed` 可以重复以选择 upstream seeds；不指定时沿用父配置全部 seeds。
每个配方始终沿用父配置的全部 downstream seeds。每个 allocation 共补跑 125 个
refiner，全分配扫描为 1,250 个。`TOTAL_M=1|3|5` 选择总数据量；也可用重复的
`--config <parent.json>` 显式指定父配置。完整 CLI 见 Python 入口的 `--help`。

每张 GPU 同时运行一个 upstream seed 的补跑流程，配方和 downstream seeds
顺序执行；空闲 GPU 从队列领取下一 seed。缓存优先复用，已清理的缓存通过
原 checkpoint 重新生成。默认 `--stage train` 只生成 B-train/B-val 缓存；
`--stage evaluate` 和 `--stage all` 显式启用 Y。所有配置的所选 seed 流程成功后，
评估阶段为选齐 upstream seeds 的配置生成跨 seed 聚合；seed 子集不生成聚合。

日志默认写入 `logs/parallel_refine/experiment1_ex_v2/refine_inputs/<extension>/seed<N>/`，
可用 `--log-base` 更改。共享冻结特征及图缓存保留，不自动 prune；不要同时运行会
清理同一 upstream 缓存的旧 full 队列。重复执行使用 `--skip-complete` 跳过已完成
refiner，不依赖旧队列的 `.done` 标记。中断留下的不完整 refiner 目录会由原 trainer
拒绝覆盖，需先检查并移走该未完成目录后重跑。失败 seed 不再进入其后续阶段，
其余 seed 继续执行，最终返回非零退出码。

已有扩展 JSON 内容或 manifest 身份与当前配置不一致时拒绝运行；有意改变方案应
使用新的 `--suffix`（默认 `refine_inputs_v1`）。原结果目录和 Archived 配置不修改。
本入口已在本地做模拟流程测试；尚未执行 GPU 训练或 Y-test 评估。


### 1M / 5M refiner ablation

The 20 `*_refiner_ablation_v1.json` configs for 1M and 5M cover A/B 95/5
through 50/50 and enable DNN-double (`F1_double`), DNN-origin (`F2_origin`),
DNN-vertex (`F2_vertex`), and DNN-graph (`FG1_48d`). They reuse the original
Transformer checkpoints and split files. Each GPU builds or reuses the frozen
and pair-graph B caches for one upstream seed, trains the five downstream seeds of one
recipe concurrently, then does the same for the next recipe. Each downstream
seed writes a separate log and completed seeds are skipped on reruns.

The launcher attempts training, locked-Y evaluation, and the upstream-seed
aggregate one configuration at a time. Independent jobs continue after a
failure. Before advancing, the launcher releases the attempted configuration's
private frozen and graph caches, which can be regenerated from the original
inputs. Existing shared feature caches are reused and retained. Completed
training and evaluation stages are reused on a retry. The launcher reports
failed configurations and returns a nonzero status after the queue finishes.

```bash
# Review the full 1M + 5M training and evaluation plan.
GPU_POOL="0 1 2 3" bash scripts/production/run_experiment1_ex_v2_refiner_ablation.sh --dry-run

# Train on B, evaluate on locked Y, and aggregate the five upstream seeds.
GPU_POOL="0 1 2 3" bash scripts/production/run_experiment1_ex_v2_refiner_ablation.sh

# Run only one stage if needed.
GPU_POOL="0 1 2 3" bash scripts/production/run_experiment1_ex_v2_refiner_ablation.sh --stage train
GPU_POOL="0 1 2 3" bash scripts/production/run_experiment1_ex_v2_refiner_ablation.sh --stage evaluate
```

Set `PYTHON` to the server environment's interpreter as needed.
`TOTAL_M=1` or `TOTAL_M=5` limits the run to one size.
`--allocation 75` limits it to 75/25 and `--seed 1` limits it to one
upstream seed. `--prepare-configs-only` materializes the selected configs
without starting jobs. Per-seed logs are under
`logs/parallel_refine/experiment1_ex_v2/refine_inputs/` by default.
