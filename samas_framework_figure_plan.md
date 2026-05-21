# SAMAS Overview Framework Figure Plan

本文档用于规划当前论文 `SAMAS: Adaptive Multi-Agent Collaboration via State-Aware Topology Activation` 的**总框架图 / overview figure**。目标不是画某个子模块的细节图，而是画一张读者在进入 Method 前后都能快速理解的 Figure 1：`SAMAS` 的问题背景、输入、核心闭环、输出与训练反馈。

建议 Figure 1 定位为：

> **Overall Framework / Overview Figure**：用一张图说明 `SAMAS` 如何把 LLM-based multi-agent collaboration 建模为一个闭环系统：给定 query 与 role-specialized agents，在候选通信边空间上进行 state-aware sparse topology activation，按 active topology 执行 topology-faithful propagation，产生 final decision，并用最终答案反馈优化 structural routing policy。

因此，这张图应优先服务于 **Overview**，而不是画成 `SATA` 或 `GraphTransformer` 的内部结构图。内部机制只保留最关键的一级标签与 1--3 个公式。

---

## 1. Figure 1 要传达的核心主旨

### 1.1 一句话主旨

建议整张图围绕下面这句话展开：

> **Topology specifies access; protocol enforces access; feedback improves access selection.**

中文解释：

> **拓扑定义谁能访问谁，协议保证访问约束被执行，反馈优化下一次应该打开哪些访问通道。**

这句话应成为 Figure 1 的逻辑骨架，而不是只把模块堆在一起。

### 1.2 论文主线对应到图中

当前 paper 的核心不是“生成一个新 MAS”，也不是“让所有 agent 共享信息”，而是：

```text
Role-specialized agents
        ↓
Candidate communication edge space
        ↓
State-aware sparse topology activation, SATA
        ↓
Sparse active topology / communication circuit
        ↓
Topology-faithful propagation protocol
        ↓
Agent-specific aggregated contexts and updated states
        ↓
Final decision
        ↓
Feedback-guided structural routing optimization
```

图中必须体现三个动作的区别：

| 动作 | 图中含义 | 对应模块 |
|---|---|---|
| Select access | 在候选边空间中选择当前轮可打开的通信通道 | `SATA` |
| Enforce access | 按 active topology 限制每个 agent 的可访问信息 | `Topology-Faithful Propagation Protocol` |
| Improve access selection | 用最终答案反馈优化下一次边选择策略 | `Feedback-Guided Structural Routing Optimization` |

---

## 2. 参考论文图示启发

本节只提炼可迁移到 `SAMAS` 框架图的表达方式，不照搬参考论文。

### 2.1 MPAS：把传播协议画成显式模块

参考文件：`/data/MPAS/mas/40231-Article Text-44322-1-2-20260314.pdf`

该文 Figure 1 的重点是 message propagation protocol，并把协议拆成：

```text
Message generation → Node aggregation → Response update
```

对 `SAMAS` 的启发：

- 不要只画一个黑盒 `GraphTransformer`。
- 要把 `Topology-Faithful Propagation Protocol` 拆成可理解的执行规则。
- 推荐在图中显示：

```text
Access → Transmission → Aggregation → Update → Cross-round propagation
```

需要强调的差异：

- `MPAS` 更关注如何突破顺序拓扑执行约束；
- `SAMAS` 更关注当前状态下哪些边应该被激活，以及这些边如何被严格执行为信息访问边界。

### 2.2 ARG-Designer：用范式对比突出定位

参考文件：`/data/MPAS/mas/39481-Article Text-43572-1-2-20260314.pdf`

该文 Figure 1 对比了两种范式：

```text
Template graph modification vs. autoregressive graph generation
```

对 `SAMAS` 的启发：

- Figure 1 左侧可以放一个小型对比 inset。
- 对比对象不是 `ARG-Designer` 本身，而是现有固定、模板化或稠密拓扑。
- 推荐对比写成：

```text
Existing MAS:
Fixed / template / dense topology before interaction

SAMAS:
Round-level sparse active topology conditioned on current thought states
```

必须避免的误解：

- `SAMAS` 不应画成从零生成 agent 数量、agent 角色和完整图。
- 更准确的图示是：在固定 agent 集合与候选边空间上，动态激活当前轮稀疏子图。

### 2.3 G-Designer：展示拓扑设计空间和常见拓扑

参考文件：`/data/MPAS/mas/2410.11782v3.pdf`

该文 Figure 1 强调 LLM-based MAS 中常见通信拓扑，包括 chain、star、tree、dynamic 等。

对 `SAMAS` 的启发：

- 左侧 problem inset 可以画 2-3 个常见拓扑缩略图：`chain`、`star/tree`、`full graph`。
- 这些拓扑用于说明现有结构通常在交互前固定，不能随 `H^(t)` 变化。
- 主图中再展示 `SAMAS` 的 active topology 是从灰色候选边中动态高亮出来的。

推荐视觉对比：

| Existing topology | SAMAS topology |
|---|---|
| Predefined graph | Candidate edge space + state-aware activation |
| Static before interaction | Recomputed at each round |
| Dense or manually sparse | Learned sparse active circuit |
| Topology may be descriptive | Topology is executable access constraint |

### 2.4 AFLOW：用 search space → execution → feedback 的流水线

参考文件：`/data/MPAS/mas/2410.10762v4.pdf`

该文整体框架图强调从 workflow search space 到执行与优化的流水线。

对 `SAMAS` 的启发：

- `SAMAS` 的图也适合画成 pipeline + feedback loop。
- 对应关系是：

```text
Candidate edge space → SATA activation → Protocol execution → Final reward → Policy update
```

需要注意：

- `SAMAS` 的 search space 不是 workflow node/operator search space，而是 candidate communication edge space。
- 优化对象不是 workflow program，而是 `SATA` 的 structural routing policy。

---

## 3. Overview 图推荐整体布局

建议采用一个**总览型三段式布局**：

```text
[Problem / Setting]  →  [SAMAS Closed-loop Framework]  →  [Output / Feedback]
```

整张图的视觉重心应放在中间的 `SAMAS` 闭环，而不是展开某个子模块的所有内部实现。

### 3.1 左侧：Problem / Setting 区

目的：让读者马上知道 `SAMAS` 解决的总体问题。

建议包含三类元素：

```text
Task query x
Role-specialized agents A={a_1,...,a_N}
Candidate communication edge space Ω
```

左下角可放一个很小的 existing-MAS 对比 inset：

```text
Fixed chain / star / dense graph
State-insensitive communication structure
```

注意：这个 inset 只是动机，不是主图主体。不要让读者误以为本文重点是重新分类所有 MAS 拓扑。

### 3.2 中间：SAMAS Closed-loop Framework 区

这是 overview 图的主体。建议画成三个大模块串联，并用循环箭头表示多轮 reasoning：

```text
[A] State-Aware Sparse Topology Activation
        ↓
[B] Topology-Faithful Propagation
        ↓
Updated agent states H^(t+1)
        ↺ next round
```

在这个区域中，读者应该一眼看懂：

```text
Current states H^(t) + candidate edges Ω
        ↓
SATA selects sparse active topology G^(t)
        ↓
Protocol executes G^(t) as information-access constraints
        ↓
Agents update to H^(t+1)
```

建议把 `SATA`、`Active topology`、`Propagation under masks` 三个视觉对象画得最醒目。

### 3.3 右侧 / 底部：Output and Feedback 区

从多轮更新后的 agent states 指向 final decision：

```text
Updated states H^(T)
        ↓
Final decision / readout
        ↓
prediction ŷ
```

再从 final decision 输出 reward，并用虚线回到 `SATA` / `π_θ`：

```text
ŷ → Eval(ŷ, y) → R(x,y)
        ↓
Update structural routing policy π_θ
        ↺
SATA
```

反馈箭头建议使用虚线，颜色与主流程区分，例如紫色或红色。这个反馈闭环是 overview 图必须保留的关键，因为它说明 `SAMAS` 不是一次性拓扑选择，而是可学习的结构路由系统。

---

## 4. Overview 图中三个核心模块的画法

本节是 overview 图的模块设计建议。绘图时不要把所有细节都塞进主图；优先保留模块之间的输入输出关系、拓扑激活、访问约束和反馈闭环。更细的 edge scorer、aggregator 或 policy loss 可作为后续 Figure 2 / appendix figure。

## 4.1 Module A：State-Aware Sparse Topology Activation

图中标题建议：

```text
A. State-Aware Sparse Topology Activation, SATA
```

### 输入

在 overview 图中不建议展开全部 scorer 输入。建议压缩成两个标签：

```text
Query + role information
Current thought states H^(t)
```

如果后续单独画 `SATA` 子图，再展开为：

```text
q_x, z_j, z_i, h_j^(t), h_i^(t) → edge utility scorer Γ_θ
```

### 处理过程

建议画成：

```text
Candidate edges Ω_r
   ↓ score each edge
Edge utilities u_θ^(t)(e;x)
   ↓ sigmoid / probability
Activation probabilities p_θ(e|x,H^(t))
   ↓ Top-K / Gumbel
Hard sparse route set E_route^(t)
```

### 输出

输出是：

```text
Sparse active topology G^(t)
```

视觉上建议：

- 候选边用灰色细线；
- 被激活的 Top-K 边用蓝色或橙色粗线；
- 未激活边保留为淡灰色虚线或直接淡化；
- `readout edges` 用绿色线指向 final decision node。

### 图中短注释

建议放：

```text
Selects active edges, not a complete MAS graph.
```

或者更短：

```text
Hard sparse edge activation
```

---

## 4.2 Module B：Topology-Faithful Propagation Protocol

图中标题建议：

```text
B. Topology-Faithful Propagation Protocol
```

这是整张图最需要画清楚的部分，因为它决定 `SAMAS` 和普通图可视化的区别。

### 核心视觉元素：active in-neighbor whitelist

对每个 receiver agent `a_i`，画一个小 mask / whitelist：

```text
Receiver a_i
Whitelist N_i^(t) = {a_j : a_j → a_i ∈ E^(t)}
```

画法示例：

```text
A2 receives from: [A1, A4]
A3 receives from: [A2]
A4 receives from: []
```

空入邻居 agent 可以加注：

```text
No external input; self-update only
```

### 五条传播规则

建议在模块内部用一条紧凑链表示：

```text
Access → Transmission → Aggregation → Update → Propagation
```

每个词下面放极短说明：

| Rule | 图中短标签 |
|---|---|
| Access | active in-neighbor whitelist |
| Transmission | admissible messages only |
| Aggregation | agent-specific context |
| Update | agent self-reasoning update |
| Propagation | H^(t+1) for next round |

### GraphTransformer / global aggregator 的画法

可以画一个大框：

```text
Graph-level aggregator
```

但必须加一个锁或 mask 图标，并写明：

```text
Global view ≠ all-to-all access
Per-agent output follows whitelist masks
```

推荐图内标注：

```text
Graph-level coordination under hard in-neighbor masks
```

### 输出

输出不是最终答案，而是：

```text
Agent-specific aggregated contexts {\tilde{h}_i^(t)}
Updated agent states H^(t+1)
```

需要避免画成 aggregator 直接替 agent 给最终答案。

---

## 4.3 Module C：Feedback-Guided Structural Routing Optimization

图中标题建议：

```text
C. Feedback-Guided Structural Routing Optimization
```

### 输入

来自最终决策：

```text
Final prediction ŷ
Gold answer y
Evaluator Eval(ŷ, y)
```

得到 reward：

```text
R(x,y)
```

### 优化对象

图中必须写清楚：

```text
Update structural routing policy π_θ
```

不要画成更新 LLM agents，也不要画成直接更新某一张固定 graph。

### 优化项

可以在反馈箭头旁边写：

```text
REINFORCE-style update
+ sparsity regularization
+ load-balance regularization
```

或者写成更短：

```text
Reward + Sparse + Balance
```

### 反馈箭头

建议从 `Reward R(x,y)` 用虚线箭头回到 `SATA router`，箭头标签：

```text
improve edge activation policy
```

---

## 5. 推荐图中公式

框架图不要放太多公式。建议最多放 3 个，每个对应一个模块。

### 5.1 SATA edge activation

可选公式 A：边效用。

```text
u_θ^(t)(e;x)=Γ_θ(q_x,z_j,z_i,h_j^(t),h_i^(t))+β_e+λ_sφ(e)+ρ_i
```

如果图空间较小，可改用 Top-K 公式：

```text
E_route^(t)=TopK_e(u_θ^(t)(e;x)+g_e;K)
```

推荐优先放 Top-K 公式，因为它更直接对应“稀疏激活”。

### 5.2 Active in-neighbor constraint

这是最必须保留的公式：

```text
N_i^(t)={a_j:(a_j→a_i)∈E^(t)}
```

它能直接说明 topology 如何变成信息访问边界。

### 5.3 Feedback optimization

可放整体 loss：

```text
L = L_pg + α_1 L_sparse + α_2 L_balance
```

如果图空间不足，可以只写：

```text
R(x,y) → update π_θ
```

---

## 6. 视觉编码方案

| 元素 | 推荐视觉表现 | 作用 |
|---|---|---|
| Agent nodes | 圆形节点，标注 `A1`, `A2`, ... 或角色名 | 表示 role-specialized agents |
| Candidate edges | 浅灰色细线 | 表示所有可能通信通道 |
| Active route edges | 蓝色或橙色粗实线 | 表示当前轮真正打开的信息访问通道 |
| Inactive edges | 灰色虚线 / 低透明度 | 表示未被激活，不能访问 |
| Readout edges | 绿色线指向 `FinalDecision` | 表示稳定 final readout 通道 |
| SATA router | Gate / router 方块 | 表示边打分与 Top-K 激活 |
| Top-K selector | 漏斗图标或 `Top-K` 小框 | 表示稀疏选择 |
| Whitelist / mask | lock 图标或小列表 | 表示 hard information-access boundary |
| Graph-level aggregator | 大矩形框 | 表示全局协调执行 |
| Feedback arrow | 紫色/红色虚线回环箭头 | 表示 delayed reward 更新 router |
| Regularizers | 小标签 `Sparse`, `Balance` | 表示防止 full graph 和 routing collapse |

建议颜色逻辑：

```text
Gray  = candidate / inactive
Blue  = active routing
Green = readout / decision
Purple = feedback optimization
Red lock = hard access constraint
```

---

## 7. Overview Figure 版式草图

下面是更符合“总框架图 / overview”的 ASCII 草图。绘制时应横向呈现整体闭环，而不是纵向堆叠实现细节。

```text
┌────────────────────────────────────────────────────────────────────────────────────┐
│ Figure 1. Overview of SAMAS                                                        │
├────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                    │
│  Problem / Setting                 SAMAS Closed-loop Framework          Output     │
│  ┌──────────────────────┐          ┌──────────────────────────────┐     ┌────────┐ │
│  │ Query x              │          │ Current agent states H^(t)   │     │ Final  │ │
│  │ Role agents A        │          │ + candidate edge space Ω     │     │Decision│ │
│  │ Candidate channels Ω │          │              │               │     │   ŷ    │ │
│  └──────────────────────┘          │              ▼               │     └───┬────┘ │
│                                    │ [A] SATA                     │         │      │
│  small inset:                      │ state-aware sparse           │         ▼      │
│  fixed / star / dense              │ topology activation          │   Eval(ŷ,y)    │
│  state-insensitive graphs          │              │               │         │      │
│                                    │              ▼               │         ▼      │
│                                    │ Active topology G^(t)        │   Reward R     │
│                                    │ sparse executable circuit    │         │      │
│                                    │              │               │         │      │
│                                    │              ▼               │         │      │
│                                    │ [B] Topology-faithful        │         │      │
│                                    │ propagation under masks      │         │      │
│                                    │              │               │         │      │
│                                    │              ▼               │         │      │
│                                    │ Updated states H^(t+1) ──────┼─────────┘      │
│                                    │          ↺ next round        │                │
│                                    └──────────┬───────────────────┘                │
│                                               │                                    │
│                              [C] update structural routing policy π_θ              │
│                              Sparse + Balance regularization → back to SATA        │
└────────────────────────────────────────────────────────────────────────────────────┘
```

这版草图的重点是：左侧交代 setting，中间展示 `SAMAS` 闭环，右侧展示 answer 与 feedback。`Access → Message → Aggregation → Update` 等细节可以放在 `[B]` 框内部的小字中，但不应抢占总览图的视觉中心。

---

## 8. 图中推荐短标签

为了保证图不拥挤，标签应短而准。

### 主标题

```text
SAMAS: State-Aware Sparse Topology Activation with Topology-Faithful Propagation
```

### 模块标题

```text
A. State-Aware Sparse Topology Activation
B. Topology-Faithful Propagation Protocol
C. Feedback-Guided Structural Routing Optimization
```

### 核心标签

```text
Candidate communication edge space
Sparse active topology
Hard information-access boundary
Active in-neighbor whitelist
Agent-specific aggregated context
Final-answer feedback
Structural routing policy
```

### 对比 inset 标签

```text
Fixed before interaction
Dense or template-based topology
Topology may not constrain propagation
```

### 禁止或不建议使用的标签

不建议在图中写：

```text
Graph generation
All-agent sharing
Global communication among all agents
Feedback updates agents
Aggregator updates agents
```

更准确替代：

```text
Topology activation
Graph-level execution under masks
Feedback updates routing policy
Aggregator produces agent-specific contexts
```

---

## 9. 英文 Caption 草稿

### 9.1 简洁版

```text
Figure 1: Overview of SAMAS. Given role-specialized agents and a query, SAMAS constructs a candidate communication edge space and uses SATA to activate a sparse round-level topology from the current agent thought states. The activated topology is executed by a topology-faithful propagation protocol, where each receiver aggregates only admissible messages from its active in-neighbors. The final answer is evaluated by task-level feedback, which updates the structural routing policy with sparsity and load-balancing regularization.
```

### 9.2 强调对比版

```text
Figure 1: Overview of SAMAS. Unlike fixed, template-based, or dense multi-agent communication structures, SAMAS performs state-aware sparse topology activation over a fixed candidate edge space. At each reasoning round, SATA scores candidate agent-to-agent channels using query, role, and thought-state information, and activates a hard sparse communication circuit. The topology-faithful propagation protocol then enforces the active graph as an information-access boundary: each agent-specific context is computed only from active in-neighbors. Final-answer feedback optimizes the structural routing policy rather than the LLM agents, encouraging useful, sparse, and balanced communication circuits.
```

### 9.3 更适合 NeurIPS/ICLR 风格的正式版

```text
Figure 1: SAMAS formulates LLM-based multi-agent collaboration as a closed loop of state-aware topology activation, topology-faithful protocol execution, and feedback-guided structural optimization. Given a query and current agent thought states, SATA activates a sparse communication circuit from a candidate edge space. The propagation protocol executes this active topology through hard in-neighbor whitelists, producing agent-specific aggregated contexts without collapsing into all-to-all communication. The final decision receives task-level feedback, which updates the structural routing policy with sparsity and load-balancing regularization.
```

推荐最终使用 9.3，并根据版面长度微调。

---

## 10. Figure 1 绘制 checklist

### 10.1 绘制前检查

- [ ] 确认图标题使用 `SAMAS`，不要使用早期 `SAGF`。
- [ ] 确认 `SATA` 全称为 `State-Aware Topology Activation`。
- [ ] 确认图中 agent 集合是给定的 role-specialized agents。
- [ ] 确认 candidate edge space 是预先构造的，不是 `SATA` 从零生成。
- [ ] 确认 `active topology` 是当前轮稀疏子图。
- [ ] 确认 `global propagation` 被解释为 graph-level execution，而不是 all-to-all sharing。

### 10.2 绘制中检查

- [ ] 是否画出了候选边和激活边的区别？
- [ ] 是否画出了 `Top-K / Gumbel` 稀疏激活？
- [ ] 是否画出了每个 receiver 的 active in-neighbor whitelist？
- [ ] 是否画出了 `Access → Transmission → Aggregation → Update → Propagation`？
- [ ] 是否画出了 final decision 和 reward？
- [ ] 是否画出了 reward 回到 `SATA` / `π_θ` 的反馈箭头？
- [ ] 是否明确 feedback 更新的是 structural routing policy，而不是 LLM 参数？

### 10.3 插入论文前检查

- [ ] 图中文字是否过多？如果过多，保留模块名、核心公式和短标签即可。
- [ ] 图中公式是否超过 3 个？若超过，删减。
- [ ] caption 是否明确说明三模块闭环？
- [ ] caption 是否避免过强实验 claim？
- [ ] 图是否能在双栏或单栏下阅读？
- [ ] 是否需要在 Method 开头引用：`As shown in Figure 1, ...`？

---

## 11. 推荐后续 Figure 2 / Figure 3

Figure 1 应聚焦方法总览。已有实验图可以作为后续 empirical figures。

### 11.1 Figure 2：Learned Topology Heatmaps

候选来源：

```text
/data/MPAS/analysis/run_gsm8k/04-29-13-21/edge_heatmap.png
/data/MPAS/analysis/run_math/04-29-13-21/edge_heatmap.png
/data/MPAS/analysis/run_mmlu/04-29-13-21/edge_heatmap.png
/data/MPAS/analysis/run_humaneval/04-29-13-21/edge_heatmap.png
```

推荐四宫格：

```text
GSM8K | MATH
MMLU  | HumanEval
```

写作口径：

```text
Learned topology patterns are interpretable and task-dependent.
```

注意：`HumanEval` 当前 `analysis_summary.json` 中 `eval_samples=0`，如放主文需确认结构化 evaluation 记录。

### 11.2 Figure 3：Topology Evolution and Correct-vs-Incorrect Diagnostics

候选来源：

```text
/data/MPAS/analysis/run_gsm8k/04-29-13-21/topology_evolution.png
/data/MPAS/analysis/run_math/04-29-13-21/topology_evolution.png
/data/MPAS/analysis/run_mmlu/04-29-13-21/topology_evolution.png
/data/MPAS/analysis/run_gsm8k/04-29-13-21/correct_vs_incorrect.png
/data/MPAS/analysis/run_math/04-29-13-21/correct_vs_incorrect.png
/data/MPAS/analysis/run_mmlu/04-29-13-21/correct_vs_incorrect.png
```

推荐用途：

- 证明 topology 不是静态图，而是训练中演化；
- 分析正确和错误样本的通信模式差异；
- 支撑 feedback-guided structural optimization 的可解释性。

### 11.3 Figure 4：Cost and Training Dynamics

候选来源：

```text
/data/MPAS/analysis/run_gsm8k/04-29-13-21/cost_training.png
/data/MPAS/analysis/run_math/04-29-13-21/cost_training.png
/data/MPAS/analysis/run_mmlu/04-29-13-21/cost_training.png
```

注意：当前还缺少 matched cost baselines，不能只凭 `SAMAS` token cost 声称效率优于所有方法。

---

## 12. 建议绘图工具与落地路径

本次只制定计划，不实际画图。后续可以按以下路径落地。

### 12.1 推荐工具

| 工具 | 适合场景 | 建议 |
|---|---|---|
| PowerPoint / Keynote | 快速画论文框架图 | 最推荐，便于反复改布局 |
| Figma | 需要更精细的视觉设计 | 适合最终美化 |
| draw.io | 结构图、流程图 | 适合快速输出 pipeline |
| TikZ | 需要 LaTeX 原生矢量图 | 成本较高，适合最终定稿后重绘 |

建议先用 PowerPoint/Figma 画，再导出 PDF。

### 12.2 推荐文件路径

如果后续要插入论文，可使用：

```text
/data/MPAS/paper/figures/samas_framework.pdf
```

对应 LaTeX 位置建议：

- 如果论文后续增加 `Overview` 小节，优先插在 `Overview` 小节开头；
- 如果不单独增加 `Overview` 小节，可插在 `/data/MPAS/paper/sections/1_introduction.tex` 提出 `SAMAS` 之后，作为全论文总览图；
- 也可以插在 `/data/MPAS/paper/sections/4_method.tex` 开头，但正文应先用一段 overview 文字引导，而不是直接进入公式细节。

因为用户当前要画的是**总框架图，对应 overview**，最终推荐位置是 Introduction 末尾或 Method 开头的 Overview 段，而不是某个具体子模块小节内部。

### 12.3 LaTeX 插入草稿

后续需要时可使用：

```latex
\begin{figure*}[t]
    \centering
    \includegraphics[width=0.95\textwidth]{figures/samas_framework.pdf}
    \caption{SAMAS formulates LLM-based multi-agent collaboration as a closed loop of state-aware topology activation, topology-faithful protocol execution, and feedback-guided structural optimization. Given a query and current agent thought states, SATA activates a sparse communication circuit from a candidate edge space. The propagation protocol executes this active topology through hard in-neighbor whitelists, producing agent-specific aggregated contexts without collapsing into all-to-all communication. Final-answer feedback updates the structural routing policy with sparsity and load-balancing regularization.}
    \label{fig:samas_framework}
\end{figure*}
```

---

## 13. 风险提醒：三类最容易画错的地方

### 13.1 不要画成从零生成完整 MAS

错误画法：

```text
Query → generate agents + roles + full graph
```

正确画法：

```text
Given role-specialized agents + candidate edge space → activate sparse edges
```

推荐图中标注：

```text
Activate sparse communication circuit over fixed candidate edges
```

### 13.2 不要画成全连接共享所有信息

错误画法：

```text
All agent thoughts → global aggregator → all agents
```

正确画法：

```text
Graph-level aggregator + per-agent active in-neighbor whitelist
```

推荐图中标注：

```text
Global view, masked agent-specific outputs
```

### 13.3 不要画成 feedback 更新 LLM 参数

错误画法：

```text
Reward → update agents / LLMs
```

正确画法：

```text
Reward → update SATA structural routing policy π_θ
```

推荐图中标注：

```text
Delayed task-level feedback for routing policy
```

---

## 14. 最终推荐版本

如果只能画一张图，建议采用以下 **overview 版本**：

```text
左侧：Problem / Setting
Query x + role-specialized agents + candidate communication edge space Ω
旁边小 inset：fixed / star / dense topology 是 state-insensitive 的

中间：SAMAS Closed-loop Framework
H^(t) → [A] SATA → sparse active topology G^(t)
     → [B] topology-faithful propagation under masks
     → updated states H^(t+1) ↺ next round

右侧 / 底部：Output and Feedback
H^(T) → FinalDecision → ŷ → Eval(ŷ,y) → R(x,y)
     → [C] update structural routing policy π_θ → back to SATA
```

图中建议最多保留两到三条核心公式。overview 版优先保留：

```text
E_route^(t)=TopK_e(u_θ^(t)(e;x)+g_e;K)
N_i^(t)={a_j:(a_j→a_i)∈E^(t)}
R(x,y) → update π_θ
```

图中保留一句核心标语：

```text
Topology specifies access; protocol enforces access; feedback improves access selection.
```

这张 overview 图应当让审稿人在 10 秒内理解：

1. `SAMAS` 的输入是什么：query、role agents、candidate edges；
2. `SAMAS` 的核心闭环是什么：state-aware activation → topology-faithful propagation → state update；
3. `SAMAS` 的输出和学习信号是什么：final decision 与 reward-driven routing-policy update。
