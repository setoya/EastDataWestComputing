<div align="center">

# 东数西算中多智能体算力调度方法研究

**基于 IDQN 与 QMIX 的跨区域算力调度仿真、对比实验与可复现结果**

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.13-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20Linux%20%7C%20macOS-lightgrey)]()
[![GitHub](https://img.shields.io/badge/GitHub-setoya%2F--181717?logo=github)](https://github.com/setoya/-)

</div>

本仓库是《东数西算中多智能体算力调度方法研究》的配套代码与完整实验结果，包含：

- 10 个算力集群（东部 6 + 西部 4）的跨区域调度仿真环境；
- 3 种规则基线（就近优先、算力优先、混合启发式）、1 个参数共享 IDQN、1 个 QMIX 值分解实现；
- 对比实验、奖励/算法调优、任务占比与负载敏感性、组件消融、时延权重扫描共 **8 组实验、8 张图**；
- 从 CSV 到 PNG 的统一绘图模块，任何一张图都可以用一条命令重绘。

所有实验在普通 CPU 上离线运行，不依赖外部数据集或网络服务。

---

## 目录

1. [研究背景](#1-研究背景)
2. [主要结果](#2-主要结果)
3. [仓库结构](#3-仓库结构)
4. [环境与依赖](#4-环境与依赖)
5. [快速开始](#5-快速开始)
6. [分步运行](#6-分步运行)
7. [仿真环境与评价口径](#7-仿真环境与评价口径)
8. [算法设计](#8-算法设计)
9. [实验结果](#9-实验结果)
10. [可复现性验证](#10-可复现性验证)
11. [已知问题与修复记录](#11-已知问题与修复记录)
12. [结论与局限](#12-结论与局限)
13. [后续工作](#13-后续工作)
14. [数据来源](#14-数据来源)
15. [常见问题](#15-常见问题)

---

## 1. 研究背景

“东数西算”工程把全国算力需求与西部绿色能源、土地资源在空间上重新匹配。东部数据中心靠近用户，RTT 低但电价高；西部数据中心电价低、可再生比例高，但跨区时延大。“把什么任务、在什么时候、调度到哪个集群”是一个典型的**多约束在线决策问题**：

- 时延敏感任务（A 类）必须在东部就近完成，否则超时违约；
- 算力密集任务（B 类）可以西迁，换取更低的能耗成本；
- 各集群容量有限，任务排队会带来拥塞；
- 调度者需要在**完成率、净收益、时延、能耗**之间做权衡。

本项目把 10 个集群建模为 10 个决策智能体，将调度建模为每个任务到达时的离散动作选择，并比较规则策略、独立 DQN（IDQN）与 QMIX 值分解方法。

---

## 2. 主要结果

统一评测环境：`base_rate=5.0`、A 类占比 0.55、超时罚金 30、拥塞权重 0.8、时延权重 0.5、动作掩码开启、200 步 × 5 个随机种子（42–46）。

| 策略 | 任务完成率 ↑ | 调度净收益 ↑ | 平均时延（步）↓ | 总能耗成本 ↓ |
|---|---:|---:|---:|---:|
| 就近优先（Nearest） | 0.405 | 31,450 | 10.95 | 40,841 |
| 算力优先（Capacity） | 0.681 | 72,595 | 7.59 | 25,511 |
| 混合启发式（Hybrid） | 0.672 | 71,138 | 7.83 | 30,063 |
| IDQN（默认） | 0.593 | 69,937 | 9.21 | 30,519 |
| **QMIX** | **0.906** | **100,387** | 8.12 | 48,494 |

> 表中为 5 个评估种子的均值；“调度净收益”的定义见 [7.4](#74-评测指标)，**不含时延项、跨区项与拥塞项**，也不扣除未完成任务的能耗。

**要点：**

- QMIX 相对最好的规则基线“算力优先”：完成率 **+22.4 个百分点**，净收益 **+38.3%**；
- QMIX 相对统一环境下的调优 IDQN（C3）：完成率 **+23.7 个百分点**，净收益 **+16.0%**；
- 在任务占比与负载扫描的 10 个场景中，QMIX 的完成率与净收益均排第一；
- “算力优先”的净收益是“就近优先”的 **2.31 倍**，验证了“东数西算”跨区调度的经济性；
- 代价是 QMIX 的能耗最高（48,494），说明它换来了更多完成量与更高价值，而非更省电；
- 诚实报告的负结果：在当前奖励和超参下，**A 类任务硬掩码反而使完成率下降 12.9pp、净收益下降 45.6%**；把时延权重放大 100 倍也未能改变这一结论。详见 [9.5](#95-组件消融) 与 [9.6](#96-时延权重扫描)。

---

## 3. 仓库结构

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── run_all.py                  # 一键复现（9 步）
├── train.py                    # 训练 IDQN 主模型
├── evaluate.py                 # 规则基线 vs IDQN 评估 + 对比图
├── ablation_train.py           # 消融变体训练
├── ablation_eval.py            # 消融评估 + 图
├── agents/
│   ├── __init__.py
│   ├── dqn_agent.py            # 参数共享 IDQN（支持 Double DQN）
│   └── qmix_agent.py           # QMIX 值分解实现
├── environment/
│   ├── __init__.py
│   ├── topology.py             # 10 集群、城市权重、RTT 估计
│   ├── task_generator.py       # A/B 两类任务的泊松生成器
│   ├── scheduler_env.py        # 调度环境、奖励、指标、run_simulation
│   └── baselines.py            # NearestFirst / CapacityFirst / Hybrid
├── experiments/
│   ├── tune_idqn.py            # C0–C3 四组调优配置
│   ├── eval_tuned.py           # 统一环境下 C3 与 QMIX 对比
│   ├── compare_qmix.py         # 基线 / IDQN / QMIX 对比
│   ├── sensitivity.py          # A 类占比、负载强度扫描
│   └── latency_sweep.py        # 时延权重 × 动作掩码扫描
├── utils/
│   ├── __init__.py
│   └── plotting.py             # 统一绘图（中文字体、误差棒、自适应坐标）
├── tools/
│   ├── replot.py               # 由 results/*.csv 重绘全部 8 张图
│   ├── check_repro.py          # 环境与训练确定性自检
│   ├── diag_loss.py            # 训练损失诊断
│   ├── diag_double.py          # Double DQN 掩码诊断
│   ├── diag_probe.py           # 网络输出探针
│   └── diag_update.py          # 单步更新复算
├── results/
│   ├── eval_metrics.csv
│   ├── tune_metrics.csv
│   ├── compare_qmix.csv
│   ├── compare_tuned.csv
│   ├── sensitivity_ratio.csv
│   ├── sensitivity_load.csv
│   ├── ablation_metrics.csv
│   ├── latency_sweep.csv
│   ├── train_curve.csv
│   ├── train_curve_no_congestion.csv
│   ├── train_curve_no_mask.csv
│   └── _before_fix/            # 修复 Double DQN 掩码前的旧结果（对照用）
└── figures/
    ├── compare.png
    ├── train_curve.png
    ├── tune_compare.png
    ├── compare_qmix.png
    ├── compare_tuned.png
    ├── sensitivity.png
    ├── ablation.png
    ├── latency_sweep.png
    └── _before_fix/
```

> 模型权重 `results/*.pt` 体积较大，未提交到仓库（已在 `.gitignore` 中忽略）。运行 `train.py` / `run_all.py` 即可重新生成。

---

## 4. 环境与依赖

| 项目 | 版本 / 说明 |
|---|---|
| 操作系统 | 实测 Windows 11；Linux、macOS 同样适用 |
| Python | 作者环境 3.14.6，整理时在 3.12 复测；固定依赖要求 3.11+ |
| PyTorch | 2.13.0（CPU 即可，无需 GPU） |
| NumPy | 2.4.6 |
| Matplotlib | 3.11.0 |
| python-docx | 1.1.2 |
| 内存 | 约 1–2 GB |
| 全量运行时间 | `run_all.py` 约 2.5 小时（4 核 CPU）；`latency_sweep.py` 另约 100 分钟 |

`requirements.txt`：

```text
numpy==2.4.6
matplotlib==3.11.0
torch==2.13.0
python-docx==1.1.2
```

> `python-docx` 仅用于论文文档生成脚本，不参与本仓库的仿真与实验；如果只跑代码可以删掉。

---

## 5. 快速开始

### 5.1 安装

Windows PowerShell：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Linux / macOS：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

以下命令均在**仓库根目录**执行。

### 5.2 一键复现（9 步）

```bash
python run_all.py
```

依次执行：

1. 训练 IDQN 主模型（200 episode × 200 步）；
2. 规则基线与 IDQN 评估；
3. IDQN 四组调优（C0–C3）；
4. QMIX 对比；
5. 敏感性分析（任务占比 + 负载）；
6. 消融训练（去拥塞惩罚）；
7. 消融训练（去动作掩码）；
8. 消融评估；
9. 统一评测环境下 C3 调优 IDQN 与 QMIX 对比。

完成后，`results/` 下的 CSV 与 `figures/` 下的图会被全部覆盖重写。

### 5.3 快速冒烟（约 3–5 分钟）

```bash
python run_all.py --quick
```

`--quick` 使用 20 episode、100 步、2 个种子的缩小配置，只用于确认代码能跑通；**数值不能与论文结果比较**。若要恢复到正式结果，请重新执行 `python run_all.py` 或分步命令。

### 5.4 只重绘图表

```bash
python tools/replot.py
```

只依赖 NumPy 与 Matplotlib，读取 `results/*.csv` 并重画全部 8 张图，不加载 torch，也不会重新训练。适合改论文排版、调字号或色盲配色时使用。

### 5.5 关于模型权重

`results/*.pt` 未入库。以下脚本需要已有权重：

| 脚本 | 依赖的权重 |
|---|---|
| `evaluate.py` | `results/idqn_model.pt` |
| `experiments/eval_tuned.py` | `results/tune_C3_full.pt`、`results/qmix_compare.pt` |
| `ablation_eval.py` | `results/idqn_model.pt`、`results/ablation_no_congestion.pt`、`results/ablation_no_mask.pt` |

先跑 `python run_all.py` 会自动生成全部权重。也可以按下面的顺序分步训练。

---

## 6. 分步运行

```bash
# 1. 训练 IDQN 主模型（C1 配置：Double DQN + timeout=30 + cong=0.8）
python train.py --episodes 200 --steps 200 --seed 42

# 2. 规则基线与 IDQN 对比
python evaluate.py --steps 200 --runs 5 --seed 42

# 3. IDQN 四组调优（C0–C3）
python experiments/tune_idqn.py --episodes 200 --steps 200 --runs 5 --seed 42

# 4. 规则基线 / IDQN / QMIX 对比
python experiments/compare_qmix.py --episodes 200 --steps 200 --runs 5 --seed 42

# 5. 敏感性分析
python experiments/sensitivity.py --episodes 200 --steps 200 --runs 5 --seed 42

# 6. 消融：去拥塞惩罚
python ablation_train.py --variant no_congestion --episodes 200 --steps 200 --seed 42

# 7. 消融：去动作掩码
python ablation_train.py --variant no_mask --episodes 200 --steps 200 --seed 42

# 8. 消融评估
python ablation_eval.py --runs 5 --steps 200 --seed 42

# 9. 统一环境下 C3 调优 IDQN 与 QMIX 对比
python experiments/eval_tuned.py --steps 200 --runs 5 --seed 42

# 可选 10. 时延权重扫描（不包含在 run_all 中，约需 100 分钟）
python experiments/latency_sweep.py --episodes 200 --steps 200 --runs 5 --seed 42
```

输出文件：

| 步骤 | CSV | 图 / 权重 |
|---|---|---|
| 1 | `results/train_curve.csv` | `results/idqn_model.pt` |
| 2 | `results/eval_metrics.csv` | `figures/compare.png`、`figures/train_curve.png` |
| 3 | `results/tune_metrics.csv` | `figures/tune_compare.png`、`results/tune_C*.pt` |
| 4 | `results/compare_qmix.csv` | `figures/compare_qmix.png`、`results/qmix_compare.pt`、`results/idqn_compare.pt` |
| 5 | `results/sensitivity_ratio.csv`、`results/sensitivity_load.csv` | `figures/sensitivity.png` |
| 6 | `results/train_curve_no_congestion.csv` | `results/ablation_no_congestion.pt` |
| 7 | `results/train_curve_no_mask.csv` | `results/ablation_no_mask.pt` |
| 8 | `results/ablation_metrics.csv` | `figures/ablation.png` |
| 9 | `results/compare_tuned.csv` | `figures/compare_tuned.png` |
| 10 | `results/latency_sweep.csv` | `figures/latency_sweep.png` |

---

## 7. 仿真环境与评价口径

### 7.1 集群与网络

10 个集群（“8 大枢纽 + 10 个集群”），单位容量为相对值；有效容量 = 名义容量 × 0.9。

| 集群 | 区域 | 名义容量 | 电价（相对） |
|---|---|---:|---:|
| 张家口 | 东部 | 120 | 0.62 |
| 长三角 | 东部 | 85 | 0.95 |
| 芜湖 | 东部 | 70 | 0.72 |
| 韶关 | 东部 | 90 | 0.68 |
| 天府 | 东部 | 65 | 0.55 |
| 重庆 | 东部 | 55 | 0.58 |
| 贵安 | 西部 | 150 | 0.32 |
| 和林格尔 | 西部 | 135 | 0.28 |
| 庆阳 | 西部 | 160 | 0.26 |
| 中卫 | 西部 | 150 | 0.25 |

东部总有效容量 436.5，西部总有效容量 535.5。

RTT 由城市间距离估计（光纤传播速度取 200,000 km/s，另加固定处理时延）：

```text
one_way_ms = dist_km / 200000 * 1000 + 2.0
RTT_ms     = 2 * one_way_ms          # 范围 4.0 – 24.34 ms
latency_cost = (RTT_ms / 100) * latency_weight
```

默认 `latency_weight=0.5` 时，单次调度时延成本为 0.020–0.122，远小于任务价值与电价成本。

### 7.2 任务

- 任务按泊松过程到达，`base_rate=5.0` 个/步，200 步一回合约 977 个任务；
- A 类占比由 `a_ratio` 控制，默认 0.55；
- 任务来源城市按需求权重抽样，A 类对城市权重取 1.5 次方，更集中于东部核心城市。

| 任务类型 | 算力需求 demand | 服务时长 service_len | 等待预算 budget | 单位收益 unit_value |
|---|---|---|---|---|
| A 类（时延敏感） | U(1, 5) | 2–7 步 | 1–3 步 | 3.0 |
| B 类（算力密集） | U(6, 30) | 6–19 步 | 8–20 步 | 1.5 |

`value = round(demand * service_len * unit_value, 1)`；`budget` 是**排队等待预算**（不含服务时长）：调度时若目标队列已有工作量 `queue_wait > budget` 直接丢弃并罚 30；入队后若从分配到当前时刻的等待达到 `budget` 仍未开始执行，同样判超时丢弃。

任务归属（`SchedulerEnv.get_task_owner`）：

- A 类：属于最近的**东部**集群（由该节点的智能体决策）；
- B 类：在 4 个西部节点中，按剩余算力比例抽样决定归属（`self.rng`，初始种子 `seed + 12345`）。

### 7.3 状态、动作与奖励

**状态（57 维）** = 任务特征 7 + 决策者 one-hot 10 + 各节点利用率 10 + 各节点队列长度/10（10）+ 各节点电价 10 + 各节点剩余算力比 10。

**局部观测（11 维）**（QMIX 使用）= 任务特征 7 + 本节点（利用率、队列/10、电价、剩余算力比）4。

**动作**：选择承接任务的集群 `a ∈ {0,…,9}`；A 类任务的动作掩码限制为东部 6 个集群。

调度一个任务到目标集群时：

```text
queue_wait   = sum(service_len of tasks already in target queue)
if queue_wait > budget:
    r = -timeout_penalty            # 丢弃，不产生完成价值
else:
    energy_cost       = price * demand * service_len
    latency_cost      = (RTT / 100) * latency_weight
    transfer          = 0.0 if A else transfer_cost   # 默认 0.2
    congestion        = congestion_weight * (queue_wait / budget) * value
    r = value - energy_cost - latency_cost - transfer - congestion
```

随后在 `advance()` 中，对每个已到达且 `waited >= budget` 仍未完成的任务记 `-timeout_penalty` 并丢弃。`advance()` 返回的这一步奖励由训练循环按本步到达任务数均摊，写入最近若干条 transition（`ReplayBuffer.add_reward_to_last`）。

默认参数：`timeout_penalty=30.0`、`wait_cost=0.5`（保留字段）、`transfer_cost=0.2`、`congestion_weight=0.8`、`latency_weight=0.5`、`use_action_mask=True`。`SchedulerEnv` 类默认 `total_steps=400`，本仓库所有训练/评估脚本均显式传入 200。

### 7.4 评测指标

对每个评估种子统计：

| 指标 | 定义 |
|---|---|
| `completion_rate` | 已完成任务数 / 到达任务总数 |
| `total_value` | 已完成任务的价值之和 |
| `energy_cost` | 已完成任务所消耗的电价成本之和 |
| `net_reward` | **已完成任务价值 − 已完成任务能耗 − timeout_penalty × 丢弃任务数** |
| `avg_latency` | 已完成任务从到达至完成服务的平均时间步（到达 → 完成，含排队与执行） |

> 注意：`net_reward` 是**经济口径**的净收益，不包含 `latency_cost / transfer / congestion` 三项 shaping 项（它们只影响训练奖励），也不扣除未完成任务的能耗。因此表格中“净收益”与训练曲线中的“episode 累计奖励”不是同一个量。
>
> 回合结束时仍在队列或执行中的任务不会被额外结算：它们计入 `total`，但不计入 `completed` 或 `dropped`，不产生完成价值、能耗或超时罚金。因此 `completion_rate = completed / total`，`net_reward` 只统计已完成任务的价值与能耗以及已丢弃任务的罚金。

---

## 8. 算法设计

### 8.1 参数共享 IDQN

- 10 个节点共享一个 Q 网络（`state_dim=57 → 128 → 128 → 10`），通过“决策者 one-hot”区分角色；
- 当前任务的归属由 `get_task_owner` 决定，但动作空间始终是 10 个集群；
- 训练：经验回放 100,000、batch 256、Adam lr 1e-3、γ 0.99、目标网络每 200 次更新硬同步、每 4 次决策更新一次；
- 探索：ε 从 1.0 开始，每次训练更新 ×0.999，每回合结束再 ×0.999，下限 0.05；
- 动作掩码：A 类任务的非法（西部）动作在选动作与 TD 目标中被屏蔽为 −1e9。

### 8.2 Double DQN 与掩码缺陷修复

`MultiAgentDQN` 默认 `double_dqn=True`（即 C1 配置）。Double DQN 的目标为：

```python
best_a = self.q(ns).masked_fill(~m, -1e9).argmax(1)          # 在线网络先掩码再选动作
max_q_next = self.q_target(ns).masked_fill(~m, -1e9).gather(1, best_a.unsqueeze(1))
```

修复前，在线网络在 `argmax` 前没有掩码，导致约 **57.4%** 的样本在下一状态选中非法动作，目标值一度达到 −9.9e8，单批 MSE 高达 5.628e17（普通 DQN 约 1.7e7）。修复后同批损失 1.669e7，训练 200 步后降到 4314。详见 [11.1](#111-double-dqn-掩码缺陷修复前后结论变化)。

### 8.3 调优配置

| 配置 | timeout_penalty | congestion_weight | Double DQN |
|---|---:|---:|:---:|
| C0_baseline | 30 | 0.8 | ✗ |
| C1_double | 30 | 0.8 | ✓ |
| C2_reward | 40 | 1.0 | ✗ |
| C3_full | 40 | 1.0 | ✓ |

主模型 `idqn_model.pt` 使用 C1；统一环境对比中的“IDQN(C3 调优)”使用 C3 权重，在默认评测环境（timeout=30、cong=0.8）下评估。

### 8.4 QMIX 实现

- 局部网络 `AgentNet`：11 → 64 → 64 → 1，10 个 agent 共享参数，输入为 10×11 的局部观测；
- 混合网络 `MixingNet`：超网络由 57 维全局状态生成本层的非负权重（取绝对值），把 10 个局部效用混合为 `Q_tot`；
- 动作：按各节点局部效用加掩码后取最大；
- 训练：TD 目标由目标网络 + 目标混合网络给出，损失为 MSE(Q_tot, y)，梯度裁剪 10；
- 其余超参与 IDQN 对齐（lr 1e-3、γ 0.99、buffer 100,000、batch 256、target 每 200 次更新、train_freq 4）。

> **如实说明的实现局限**：本环境每个任务只由一个决策者接管，其余节点不产生动作，因此 `Q_tot` 实际用于“各节点效用的信用分配/全局价值拟合”，并不是标准 QMIX 意义上的联合动作 `Q_tot(s, u)`；动作由局部效用独立择优给出。这一点在 `agents/qmix_agent.py` 的文件头注释中也已写明。后续工作会实现真正的联合动作版本。

### 8.5 规则基线

- **NearestFirst（就近优先）**：A/B 都选择 RTT 最近的集群（A 只在东部中选）；
- **CapacityFirst（算力优先）**：A 选最近的东部集群；B 选剩余有效容量最大的集群；
- **Hybrid（混合启发式）**：A 在东部中最大化 `-RTT/100 + 0.1 × free_ratio`；B 最大化 `1.0 × free_ratio - 0.6 × RTT/200 - 0.4 × price/max_price`。

### 8.6 敏感性与消融设计

- **敏感性**：在默认环境（a_ratio=0.55、base_rate=5）分别训练 IDQN 与 QMIX，再在 `a_ratio ∈ {0.30, 0.45, 0.55, 0.70, 0.85}` 与 `base_rate ∈ {3, 4, 5, 6, 7}` 上评估，**不重新训练**；
- **消融**：以 IDQN（Double DQN）为基础，分别训练“去拥塞惩罚”（congestion_weight=0）与“去动作掩码”（A 类可选西部）；另有“完整 IDQN”作为对照；
- **时延权重扫描**：`latency_weight ∈ {0.5, 5, 20, 50}` 下分别训练“掩码开”和“掩码关”两个 IDQN，再在相同权重的环境中评估。

---

## 9. 实验结果

所有图由 `results/*.csv` 自动生成；`python tools/replot.py` 可一次重绘。误差棒为 5 个评估种子的标准差。

### 9.1 规则基线 vs IDQN

![规则基线与 IDQN 对比](figures/compare.png)

| 策略 | 完成率 | 净收益 | 能耗 | 平均时延 |
|---|---:|---:|---:|---:|
| 就近优先（Nearest） | 0.405 | 31,450 | 40,841 | 10.95 |
| 算力优先（Capacity） | 0.681 | 72,595 | 25,511 | 7.59 |
| 混合启发式（Hybrid） | 0.672 | 71,138 | 30,063 | 7.83 |
| IDQN（默认，Double DQN） | 0.593 | 69,937 | 30,519 | 9.21 |

**解读：**

- “就近优先”完成率只有 0.405，却能耗最高——它把 B 类大任务也留在东部，既挤占东部容量，又付出高电价；
- “算力优先”把 B 类分给西部空闲算力，净收益是就近优先的 **2.31 倍**，但平均时延略高；
- IDQN 的**完成率显著低于算力优先**（低 8.8pp，约 7–10 个标准差）；能耗高 5,008；净收益均值差 2,658，与一次标准差（3,085 / 2,083）同量级，5 种子下**不足以判定谁更高**。按当前学习目标与训练规模，IDQN 没有超过“算力优先”这一强基线，这是一个需要如实报告的负结果。

训练收敛曲线：

![IDQN 训练曲线](figures/train_curve.png)

训练前 40 回合累计奖励从约 7 万回落到 4 万左右，随后随经验积累（以及 ε 衰减）震荡上升；125 回合后大致在 6.5–8.5 万之间波动，末段接近 8 万。

### 9.2 奖励与算法调优（C0–C3）

| 配置 | 完成率 | 净收益 | 能耗 | 平均时延 |
|---|---:|---:|---:|---:|
| C0_baseline | 0.633 | 75,889 | 35,116 | 9.16 |
| C1_double | 0.593 | 69,937 | 30,519 | 9.21 |
| C2_reward | 0.600 | 63,493 | 25,477 | 8.78 |
| C3_full | **0.668** | **83,662** | 38,565 | 9.32 |

![IDQN 调优对比](figures/tune_compare.png)

- C3（Double DQN + 更强罚金）在完成率与净收益上均为四组第一，但能耗和平均时延也是四组最高；
- 单独打开 Double DQN（C1 vs C0）：完成率 **−4.0pp**、能耗 **−13.1%**、净收益 **−7.8%**；在当前设置下 Double DQN 没有带来收益；
- 单独加权奖励（C2 vs C0）：完成率 −3.2pp、净收益 −16.3%，但能耗下降 27.5%——权重变化会同时改变奖励尺度，使策略变得更保守；
- 组合后（C3）反而得到最高的 0.668 与 83,662，说明两项改动存在交互作用；
- C3 在自己的训练环境（timeout=40、cong=1.0）得 83,662；放到默认统一评测环境后升至 86,548，见 [9.3](#93-qmix-与统一环境调优对比)。

### 9.3 QMIX 与统一环境调优对比

![规则基线 / IDQN / QMIX 对比](figures/compare_qmix.png)

![统一评测环境：C3 调优 IDQN 与 QMIX](figures/compare_tuned.png)

统一评测环境（timeout=30、cong=0.8、base_rate=5、a_ratio=0.55、200 步 × 5 种子）：

| 策略 | 完成率 | 净收益 | 能耗 | 平均时延 |
|---|---:|---:|---:|---:|
| 就近优先 | 0.405 | 31,450 | 40,841 | 10.95 |
| 算力优先 | 0.681 | 72,595 | 25,511 | 7.59 |
| 混合启发式 | 0.672 | 71,138 | 30,063 | 7.83 |
| IDQN（默认） | 0.593 | 69,937 | 30,519 | 9.21 |
| IDQN（C3 调优） | 0.668 | 86,548 | 38,565 | 9.32 |
| **QMIX** | **0.906** | **100,387** | 48,494 | 8.12 |

- QMIX 相对最优规则基线（算力优先）：完成率 **+22.4pp**、净收益 **+38.3%**；
- QMIX 相对调优 IDQN（C3）：完成率 **+23.7pp**、净收益 **+16.0%**；
- QMIX 的能耗是全部策略最高的（48,494），比算力优先高 90.1%、比 IDQN(C3) 高 25.7%；但净收益仍领先，说明它完成了更多高价值任务；
- QMIX 的平均时延（8.12）高于算力优先（7.59），但低于 IDQN（9.21）和就近优先（10.95）。

### 9.4 任务占比与负载敏感性

![任务占比与负载强度敏感性分析](figures/sensitivity.png)

**A 类任务占比扫描**（`base_rate=5`）：

| 指标 | 策略 | 0.30 | 0.45 | 0.55 | 0.70 | 0.85 |
|---|---|---:|---:|---:|---:|---:|---:|
| 完成率 | QMIX | 0.832 | 0.890 | 0.906 | 0.934 | 0.929 |
| 完成率 | IDQN | 0.612 | 0.630 | 0.593 | 0.560 | 0.562 |
| 净收益 | QMIX | 124,523 | 111,654 | 100,387 | 82,026 | 55,574 |
| 净收益 | IDQN | 89,136 | 82,696 | 69,937 | 54,893 | 34,432 |

**负载强度扫描**（`a_ratio=0.55`）：

| 指标 | 策略 | 3 | 4 | 5 | 6 | 7 |
|---|---|---:|---:|---:|---:|---:|
| 完成率 | QMIX | 0.955 | 0.939 | 0.906 | 0.849 | 0.777 |
| 完成率 | IDQN | 0.703 | 0.632 | 0.593 | 0.580 | 0.546 |
| 净收益 | QMIX | 63,447 | 82,121 | 100,387 | 113,573 | 121,179 |
| 净收益 | IDQN | 52,548 | 60,085 | 69,937 | 79,184 | 82,530 |

- QMIX 在 10 个扫描点上的完成率与净收益均排名第一；
- 负载从 3 增到 7，QMIX 完成率下降 17.8pp，IDQN 下降 15.7pp，两者的完成率差距从 0.252 缩小到 0.231；负载越高，调度越难，优势被压缩；
- A 类占比从 0.30 升到 0.85，两种 RL 策略的净收益都单调下降（A 类任务单任务价值低、对时延敏感），而完成率在 0.70 后趋于平台；
- 在 0.85 时，就近优先完成率回升到 0.621，超过 IDQN 的 0.562——当高时延敏感任务占绝大多数时，简单就近反而是 IDQN 没有学好的强基线，这是当前 IDQN 训练目标的另一个短板；
- 负载 3→7 时，算力优先净收益从 53,692 升到 80,140，IDQN 从 52,548 升到 82,530，说明“更多任务 → 更多价值”的整体趋势吻合。

### 9.5 组件消融

![消融实验](figures/ablation.png)

| 变体 | 完成率 | 净收益 | 能耗 | 平均时延 |
|---|---:|---:|---:|---:|
| 完整 IDQN（Double DQN） | 0.593 | 69,937 | 30,519 | 9.21 |
| 去拥塞惩罚 | 0.543 | 69,691 | 31,374 | 9.78 |
| 去动作掩码 | **0.722** | **101,861** | 35,666 | 9.30 |

**解读（如实报告）：**

- **拥塞惩罚**：去掉它后完成率下降 5.0pp，净收益几乎不变（−0.4%）。说明拥塞 shaping 主要改善完成率，对最终经济收益贡献有限；
- **动作掩码**：去掉后完成率 **+12.9pp**、净收益 **+45.6%**。也就是说，当前“A 类只能在东部的硬掩码”反而损害了净收益。可能原因包括：西部电价足够低，愿意承担额外时延；掩码缩小了探索空间，使 Q 值学习更难；任务价值密度上 B 类远高于 A 类，策略更愿意把容量留给 B 类。这只是一个基于现有实验的假设，需要在后续工作中控制变量验证。
- 参考训练曲线：`results/train_curve_no_congestion.csv`、`results/train_curve_no_mask.csv`。

### 9.6 时延权重扫描

![时延权重与动作掩码](figures/latency_sweep.png)

| latency_weight | 掩码 | 完成率 | 净收益 | 平均时延 |
|---:|:---:|---:|---:|---:|
| 0.5 | 开 | 0.593 | 69,937 | 9.21 |
| 0.5 | 关 | 0.722 | 101,861 | 9.30 |
| 5 | 开 | 0.490 | 75,168 | 11.30 |
| 5 | 关 | 0.701 | 100,827 | 9.28 |
| 20 | 开 | 0.389 | 47,897 | 12.05 |
| 20 | 关 | 0.641 | 86,465 | 9.24 |
| 50 | 开 | 0.524 | 63,541 | 10.29 |
| 50 | 关 | 0.675 | 90,503 | 9.15 |

- 四个权重下，掩码开的完成率与净收益全部低于掩码关，**没有交叉点**；
- 把时延权重从 0.5 放大 100 倍到 50，也没有让“掩码开”反超，说明这一负结果不是时延成本太小造成的；
- 两条曲线都非单调（权重 20 时最差，50 时回升），因为同时放大了奖励中的惩罚尺度，改变了有效的折扣/学习尺度，不能简单解释为“更厌恶时延”；
- 因此“用硬掩码强制 A 类就近”在当前实现中不成立为有效设计；更合理的方向是让奖励权重可学习或采用拉格朗日约束。

### 9.7 图表索引

| 图 | 内容 | 生成方式 | 数据文件 |
|---|---|---|---|
| [compare.png](figures/compare.png) | 规则基线 vs IDQN | `evaluate.py` | `results/eval_metrics.csv` |
| [train_curve.png](figures/train_curve.png) | IDQN 训练曲线 | `evaluate.py` | `results/train_curve.csv` |
| [tune_compare.png](figures/tune_compare.png) | C0–C3 调优 | `experiments/tune_idqn.py` | `results/tune_metrics.csv` |
| [compare_qmix.png](figures/compare_qmix.png) | 基线与 IDQN / QMIX | `experiments/compare_qmix.py` | `results/compare_qmix.csv` |
| [compare_tuned.png](figures/compare_tuned.png) | C3 调优 IDQN vs QMIX | `experiments/eval_tuned.py` | `results/compare_tuned.csv` |
| [sensitivity.png](figures/sensitivity.png) | 占比 / 负载敏感性 | `experiments/sensitivity.py` | `results/sensitivity_ratio.csv`、`sensitivity_load.csv` |
| [ablation.png](figures/ablation.png) | 消融实验 | `ablation_eval.py` | `results/ablation_metrics.csv` |
| [latency_sweep.png](figures/latency_sweep.png) | 时延权重 × 掩码 | `experiments/latency_sweep.py` | `results/latency_sweep.csv` |

> 所有图均可由 `python tools/replot.py` 从 CSV 重新生成；脚本位于 `utils/plotting.py`。若修改了 CSV，重绘即可，无需重训模型。

---

## 10. 可复现性验证

```bash
python tools/check_repro.py
```

该脚本做两件事：

1. 用同一种子分别评估 NearestFirst 与 CapacityFirst 5 次，输出完成率与净收益；
2. 进行 30 episode 的小规模训练，输出 TD 损失总和与更新次数。

整理仓库时在 Windows 11 + Python 3.12 + torch 2.13.0+cpu 上设置 `OMP_NUM_THREADS=4` 实测，两次独立进程的输出完全相同：

```json
{"capacity": [[0.6929212363, 71189.7], [0.6855614973, 73530.7], [0.66765286, 76112.1], [0.6836628512, 72023.2], [0.677286742, 70117.6]], "nearest": [[0.4257228315, 32644.7], [0.4, 33458.0], [0.3727810651, 29647.3], [0.4047866805, 30006.7], [0.421377184, 31491.7]], "train": [46479922.39697266, 7428]}
```

其中 `train` 为 `[TD 损失总和, 更新次数]`。不设置 `OMP_NUM_THREADS` 时环境评估部分完全相同，训练损失总和为 45,758,120.55444336（7428 次更新）——线程数不同会改变 CPU 浮点累加顺序，所以损失绝对值和机器/线程配置有关，但同配置下逐位可复现。

同一环境、同一命令在两个独立进程中运行，输出逐位一致；固定本仓库的评估顺序时，CSV 中的结果也可逐位复现。可复现性的边界：

- 每个算法只训练一次（seed=42），5 个种子覆盖的是**评估阶段**的环境随机性（任务到达、任务归属、城市分布），不覆盖网络初始化；
- 评估与训练均使用 CPU，`torch.manual_seed / numpy.random.seed / random.seed` 同步设置；
- 训练会写入 `results/*.pt`，但仓库不提交权重；数值等价由重新训练保证，而非权重快照。

---

## 11. 已知问题与修复记录

### 11.1 Double DQN 掩码缺陷（修复前后结论变化）

修复前的逻辑：

```python
best_a = self.q(ns).argmax(1)                 # 没有掩码
max_q_next = self.q_target(ns).masked_fill(~m, -1e9).gather(...)
```

在线网络会把西部动作选为 `best_a`，再从目标网络的掩码 Q 值中取到 −1e9，导致目标值巨大且错误。诊断结果：256 个样本中 57.4% 选到被屏蔽动作、TD 损失 p50=5.628e17 / max=6.279e17、target 最小约 −9.9e8（普通 DQN 约 1.7e7）。修复后同批损失 1.669e7，训练 200 步后降到 4314。

这影响了 C1、C3 和主模型 `idqn_model.pt`。因此：

- 旧结论“Double DQN 优于普通 DQN”和“去动作掩码会使完成率降到 0.425”**都被推翻**；
- 旧结果保存在 `results/_before_fix/` 与 `figures/_before_fix/`，仅作出题/调试对照，**不参与最终结论**；
- 当前论文中的结果均来自修复后的代码。

### 11.2 注释笔误

- 环境状态维度原注释写 58，实际为 **57**；
- 任务特征原注释写 8 维，实际为 **7** 维；
- 局部观测原注释写 12 维，实际为 **11** 维。

代码与 README 已统一为 57 / 7 / 11。

### 11.3 `reset(seed)` 与 B 类任务归属的 RNG

`SchedulerEnv.reset(seed)` 会重建任务生成器（种子 `seed`），但承担 B 类任务归属抽样的 `self.rng` 只在环境构造时初始化（`seed + 12345`），`reset` 不会重新播种。因此同一 seed 的结果依赖此前的评估顺序；本仓库所有脚本使用固定顺序执行，所以结果可复现。若需要在任意评估顺序下都严格可复现，应在 `reset` 中同时重置该 RNG——这一改动会改变结果，故留给后续版本处理。

### 11.4 其他局限

- QMIX 不是联合动作版本（见 [8.4](#84-qmix-实现)）；
- 奖励权重同时改变奖励尺度，时延扫描存在混杂；
- 仅一次训练、5 次评估，未报告训练方差；
- 参数为相对建模，不代表真实集群运营数据。

---

## 12. 结论与局限

**结论：**

1. 在本仿真中，西部承接 B 类任务的“算力优先”策略净收益是“就近优先”的 2.31 倍，体现了跨区调度的经济性；
2. QMIX 在默认环境取得 0.906 完成率与 100,387 净收益，在 10 个敏感性场景中全部领先；相对最优规则基线的提升为 +22.4pp / +38.3%；
3. 拥塞惩罚对完成率有约 +5.0pp 的贡献，对净收益贡献有限；
4. 硬动作掩码、放大时延权重、单独使用 Double DQN 都没有带来预期收益，这些负结果需要如实反映在论文中。

**局限：**

- QMIX 的 `Q_tot` 是节点效用混合而非联合动作价值，理论上更接近“带混合网络辅助的独立决策”；
- 时延权重与奖励尺度无法解耦；
- 训练只跑一次，5 个种子仅覆盖评估随机性；
- 环境参数（电价、容量、任务分布）是相对设定，RTT 为距离近似；
- 未加入碳排、SLA 违约率、任务碎片率等约束。

---

## 13. 后续工作

- 实现真正的联合动作 QMIX 与 CTDE 训练（集中训练 critic、去中心化执行）；
- 对奖励归一化后重新扫描时延权重，消除尺度混杂；
- 每个算法做 3–5 次独立训练，报告均值 ± 标准差与显著性检验；
- 引入更真实的集群负载、电价与任务 trace；
- 增加 SLA 违约率、碳排放、碎片率等约束；
- 对比 MAPPO、MADDPG 等策略梯度类多智能体算法；
- 研究可学习的动作约束或拉格朗日约束，替代 A 类硬掩码。

---

## 14. 数据来源

- 政策与枢纽布局：2022 年 2 月国家批复的全国一体化大数据中心体系（“8 大枢纽、10 个国家数据中心集群”）建设方案；
- 10 个集群的容量、电价、城市需求权重、任务分布、超时预算：**相对建模参数**，用于机制对比而非真实运营数据；
- RTT：由城市间直线距离按光纤传播速度 200,000 km/s 估算，另加固定处理时延；
- 本仓库不包含任何真实用户数据、业务日志或第三方数据集。

---

## 15. 常见问题

**Q1：`ModuleNotFoundError: No module named 'torch'`？**
先执行 `pip install -r requirements.txt`，并确认当前 Python 环境与运行脚本的是同一个解释器（`python -c "import sys; print(sys.executable)"`）。

**Q2：运行 `evaluate.py` 提示找不到 `results/idqn_model.pt`？**
模型权重未入库。先运行 `python train.py` 或直接 `python run_all.py`。`experiments/eval_tuned.py` 还需要先跑过 `tune_idqn.py` 与 `compare_qmix.py`。

**Q3：图中中文显示为方框？**
`utils/plotting.py` 会自动寻找 SimHei / Microsoft YaHei / PingFang / Noto Sans CJK 等字体。Linux 可安装 `fonts-noto-cjk` 后删除 `~/.cache/matplotlib` 再运行 `python tools/replot.py`；Windows 一般自带 Microsoft YaHei，无需处理。

**Q4：Windows 上报 `OMP: Error #15 ... KMP_DUPLICATE_LIB_OK`？**
`run_all.py` 已自动设置 `KMP_DUPLICATE_LIB_OK=TRUE`。手动运行脚本时可先设置：

```powershell
$env:KMP_DUPLICATE_LIB_OK="TRUE"
python evaluate.py
```

**Q5：只改了图例/字号，不想重训？**
改 `utils/plotting.py` 后运行 `python tools/replot.py`，只读 CSV，不加载 torch，几秒钟完成。

**Q6：`run_all.py --quick` 的数值和 README 不一样？**
这是 20 episode / 100 步 / 2 种子的冒烟配置，只验证流程能跑通。正式结果请用完整配置重跑。

**Q7：从哪里开始读代码？**
建议顺序：`environment/topology.py` → `task_generator.py` → `scheduler_env.py` → `agents/dqn_agent.py` → `agents/qmix_agent.py` → `run_all.py` → `experiments/`。

---

<p align="center"><sub>本仓库为毕业论文配套代码，实验结论以论文正文为准。仓库地址：<a href="https://github.com/setoya/-">https://github.com/setoya/-</a></sub></p>
