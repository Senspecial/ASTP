# Figure1/Figure2 驱动的 SAMAS Paper 润色修改指南

本文档用于指导后续润色 `/data/MPAS/paper` 中的 SAMAS 论文正文。当前阶段**不直接修改 LaTeX**，而是先统一两张框架图的图序、叙事功能、章节承接、术语口径与实验 claim 边界。

---

## 1. 当前状态审计

### 1.1 图文件状态

当前已有两张图的 PDF 与 PNG 版本：

```text
/data/MPAS/paper/figures/Figure1.pdf
/data/MPAS/paper/figures/Figure1.png
/data/MPAS/paper/figures/Figure2.pdf
/data/MPAS/paper/figures/Figure2.png
```

但当前 LaTeX 正文实际引用的是 **PNG**，不是 PDF：

| 图 | 当前引用文件 | LaTeX 位置 | label | 当前 caption 功能 |
|---|---|---|---|---|
| `Figure1` | `figures/Figure1.png` | `paper/sections/1_introduction.tex` | `fig:intro_comparison` | Introduction 中的问题范式对比图 |
| `Figure2` | `figures/Figure2.png` | `paper/sections/4_method.tex` | `fig:method_overview` | Method 开头的方法总览图 |

如后续想改用 PDF，应只改 `\includegraphics` 路径，例如从 `Figure1.png` 改为 `Figure1.pdf`，并重新编译检查图中文字清晰度和边界裁切。

### 1.2 当前 Figure 1 内容

`Figure1` 是上下两行对比：

- 上方：`Template Graph and Message Passing in Sequence`，强调 `Fixed Link`、`Predefined Propagation`。
- 下方：`State-Aware Topology Activation and Global Message Propagation`，强调 `Dynamic Link`、`Flexible Propagation`，并有 `Global Aggregator` 和 agent-specific 更新示意。

最适合定位为：**Introduction 的 paradigm comparison / motivation figure**。

### 1.3 当前 Figure 2 内容

`Figure2` 是完整 pipeline：

```text
Query x
→ Agentic Expert Pool / state embeddings
→ Candidate Space Ω
→ State-Aware Topology Activation
→ Access-Constrained Propagation Protocol
→ System Decision
→ Eval / Policy Optimization / Combined Loss
→ Sparsity + Balance Regularization
```

最适合定位为：**Method 的 overview / mechanism figure**，对应三模块：

1. `State-Aware Topology Activation`；
2. `Access-Constrained Propagation Protocol`；
3. `Outcome-Guided Routing Optimization`。

---

## 2. 最终推荐图序与叙事分工

建议**保留当前 LaTeX 图序**，不要再按旧文档大幅重排：

| 图号 | 推荐定位 | 放置章节 | 读者应获得的信息 |
|---|---|---|---|
| `Figure 1` | 问题范式对比图 | Introduction | 现有固定/预定义传播 vs SAMAS 状态感知拓扑激活 |
| `Figure 2` | 方法总览图 | Method | SAMAS 如何从 candidate space 到 SATA、协议执行、决策反馈与策略优化 |

这样做的好处：

- 与当前正文 `\Cref{fig:intro_comparison}` 和 `\Cref{fig:method_overview}` 一致；
- 避免把两张图都写成 overview，造成重复；
- 可以回应 reviewer 曾指出的 `architecture diagram` / `topology visualization` 缺失问题；
- 后续实验热力图、training dynamics 应改为 `Figure 3` / `Figure 4`，不要再占用 `Figure 1/2`。

### 2.1 解决旧计划冲突

已有文档之间存在图号冲突：

- `samas_framework_figure_plan.md` 曾建议 `Figure 1 = overall framework / hero figure`；
- `mas_collaboration_paradigm.md` 曾建议 `Figure 1 = fixed protocol vs SAMAS`，`Figure 2 = topology heatmaps`；
- `section5_experiment_design.md` 曾建议 `Figure 1 = training dynamics`，`Figure 2 = topology heatmap`。

本指南建议以当前实际稿件为准：

```text
Figure 1 = Introduction paradigm comparison
Figure 2 = Method overview
Figure 3+ = experiments / topology diagnostics
```

---

## 3. 章节级润色修改建议

### 3.1 Abstract：补强两图对应的主线

目标文件：`paper/sections/0_abstract.tex`

当前摘要已经较谨慎，但建议进一步让摘要提前埋下 Figure 1 / Figure 2 的叙事：

- 先说现有 MAS 的核心问题是 `fixed / state-insensitive communication`；
- 再说 SAMAS 不是从零生成 graph，而是在固定候选通信空间中做 `state-aware sparse topology activation`；
- 再强调 active topology 被 `access-constrained propagation protocol` 执行为 hard information-access constraints；
- 最后用保守实验表述，不写 `outperforms all baselines`。

推荐保留的 abstract 口径：

```text
SAMAS learns sparse, state-conditioned communication circuits over a fixed candidate communication space and executes them through an access-constrained propagation protocol that enforces active in-neighbor information access.
```

避免：

```text
SAMAS generates an optimal MAS graph and significantly outperforms all baselines.
```

### 3.2 Introduction：让 Figure 1 成为 gap 的视觉证据

目标文件：`paper/sections/1_introduction.tex`

当前 Figure 1 插入位置合理，建议重点改三处：

1. **Figure 1 引用句**：不要只说 `contrast`，要明确它对应三类 gap。
2. **caption**：当前 `predefined propagation Graph template` 表述略生硬，`Graph` 大写不自然。
3. **contribution**：继续保持 `topology-constrained communication`、`access-constrained propagation`、`outcome-guided routing optimization` 三点。

推荐 Figure 1 引用句：

```text
As illustrated in \Cref{fig:intro_comparison}, existing template-based workflows reuse fixed links and predefined propagation orders, whereas \samas{} re-activates communication channels from the current agent states and executes the resulting active topology as information-access constraints.
```

推荐 Figure 1 caption：

```text
Comparison between predefined template-based propagation and state-aware topology activation in LLM-based multi-agent collaboration. Existing workflows reuse fixed communication links and predefined propagation orders, while \samas{} activates dynamic links from current agent states and executes them through access-constrained propagation.
```

如果版面压力大，可用短版：

```text
Predefined propagation versus state-aware topology activation. \samas{} opens dynamic communication links from current agent states and executes them as access-constrained information flow.
```

### 3.3 Related Work：保持三类 work 与两图呼应

目标文件：`paper/sections/2_related_work.tex`

当前 Related Work 已经按三段组织，建议保留：

1. `Multi-agent topology design`；
2. `Communication protocols and message propagation`；
3. `Collaborative LLM agents and sparse routing`。

润色时要让 Figure 1 的对比有文献背景：

- fixed topology / template topology → Figure 1 上半部分；
- dynamic topology design / graph generation → 相关但不同；
- SAMAS → Figure 1 下半部分与 Figure 2 方法闭环。

关键句建议：

```text
Unlike graph-generation methods that construct a complete MAS topology, \samas{} activates a sparse executable circuit over a fixed candidate edge space at each reasoning round.
```

### 3.4 Problem Formulation：与 Figure 2 的符号完全对齐

目标文件：`paper/sections/3_problem.tex`

Problem 部分应为 Figure 2 提供符号基础，重点检查以下概念是否一一对应：

| Figure 2 元素 | Problem 中应对应的定义 |
|---|---|
| `Agentic Expert Pool` | `\cA=\{a_1,\ldots,a_N\}` |
| `Candidate Space Ω` | `\Omega_{\mathrm{agent}}` / `\Omega` |
| active channels | `\cE^{(t)}\subseteq\Omega` |
| active topology | `\cG^{(t)}=(\cA,\cE^{(t)})` |
| active in-neighbor set | `\cN_i^{(t)}` |
| system decision | final decision operation `a_d` / `\hat{y}` |
| feedback | `\cR(x,y)=\operatorname{Eval}(\hat{y},y)` |

建议增加或确认的强调句：

```text
An edge is an information-access channel rather than a descriptive relation: when inactive, the sender's thought is excluded from the receiver's update context.
```

尤其要检查 `readout channels`：

- 是否 deterministic；
- 是否计入 routing cost；
- 是否参与 `\pi_\theta` 优化；
- Figure 2 中 `Final Decision Agent` 的输入是否与 Problem / Appendix 一致。

### 3.5 Method：让 Figure 2 成为三模块地图

目标文件：`paper/sections/4_method.tex`

当前 Figure 2 放在 Method 开头是合理的。润色方向：

1. 在 Figure 2 后补一句 overview transition，明确下文三小节分别解释图中三个大框；
2. 检查图中文字 `Topology Generation` 是否需要改为 `Topology Activation` 或 `Active Topology`；
3. 强化 `global aggregation` 不等于 all-to-all access；
4. 强化 feedback 更新的是 `structural routing policy`，不是 LLM agents。

推荐 Method overview 引用句：

```text
\Cref{fig:method_overview} summarizes the closed loop of \samas{}: SATA scores and activates sparse route edges from a candidate space, the propagation protocol enforces the active graph through receiver-specific in-neighbor constraints, and final-answer feedback updates the structural routing policy with sparsity and balance regularization.
```

推荐 Figure 2 caption：

```text
Overview of \samas{}. Given a query and role-specialized agents, SATA activates a sparse route set from a candidate communication space using query, role, and current thought-state information. The access-constrained propagation protocol executes the active topology through receiver-specific in-neighbor sets, message generation, masked aggregation, and state updates. The final decision is evaluated against task feedback, which updates the structural routing policy with sparsity and load-balancing regularization.
```

如果 caption 太长，可用短版：

```text
Overview of \samas{} as a closed loop of state-aware topology activation, access-constrained propagation, and outcome-guided routing optimization over a fixed candidate communication space.
```

### 3.6 Experiments：不要让 Figure 1/2 承担未完成实验 claim

目标文件：`paper/sections/5_experiments.tex`

当前实验表中 baseline 多数为 `--`，因此后续所有实验段落都应保守：

- 可以说 `current results show that SAMAS can be trained and executed`；
- 可以说 `diagnostics analyze learned sparse communication structures`；
- 不能说 `SAMAS outperforms all baselines` 或 `state-of-the-art`。

建议把后续实验图重新编号：

```text
Figure 3 = topology heatmap / active-edge diagnostics
Figure 4 = training dynamics / cost-effectiveness
Figure 5 = correct-vs-incorrect topology comparison
```

实验部分应明确 Figure 1/2 只是方法图，不是结果证据。结果证据仍需：

- matched baselines；
- core ablations；
- multi-seed；
- cost-matched comparison；
- topology diagnostics。

### 3.7 Conclusion：回扣两图但保持 claim 边界

目标文件：`paper/sections/6_conclusion.tex`

当前 conclusion 已较谨慎。建议后续精修时回扣 Figure 1/2 的主线：

```text
SAMAS turns multi-agent communication from predefined propagation into state-aware, executable, and optimizable topology activation.
```

但仍需保留限制：

```text
The present results should be interpreted as a consolidated performance and diagnostic report until matched baselines, ablations, and multi-seed studies are completed.
```

### 3.8 Appendix：支撑 Figure 2 中最容易被质疑的细节

目标文件：`paper/sections/A_appendix.tex`

Appendix 应补强 Figure 2 的实现可信度：

- `Candidate Edge Construction`：说明候选边方向、agent-to-agent edge、readout edge；
- `GraphTransformer Prompt Contract`：说明 global view 如何受 in-neighbor whitelist 约束；
- `Hyperparameters`：补齐所有 benchmark；
- `Agent Role Definitions`：与 Figure 2 的 expert pool 对齐；
- `Additional Topology Analysis`：承接后续 Figure 3+。

---

## 4. 图中文字与术语修改建议

### 4.1 Figure 1 建议检查

当前 Figure 1 下半部分写了 `Global Message Propagation`，正文应避免被 reviewer 误读为 all-to-all sharing。建议在 caption 或正文中解释：

```text
global aggregation is graph-level execution under active in-neighbor masks, not all-agent information sharing.
```

### 4.2 Figure 2 建议检查

Figure 2 中若有 `Topology Generation` 标签，建议改为以下之一：

```text
Topology Activation
Sparse Active Topology
Active Communication Circuit
```

原因：`Topology Generation` 容易让 reviewer 误解为 SAMAS 从零生成完整 MAS graph，而当前论文主线是：

```text
activate sparse route edges over a fixed candidate communication space
```

---

## 5. 术语统一 checklist

全文统一使用：

| 推荐术语 | 用途 |
|---|---|
| `state-aware topology activation` | 核心机制，不写 graph generation |
| `candidate communication space` | 固定候选边集合 |
| `sparse active topology` / `communication circuit` | 当前轮激活子图 |
| `active in-neighbor set` | 每个 receiver 可访问信息集合 |
| `access-constrained propagation protocol` | 执行 active topology 的协议 |
| `agent-specific aggregated context` | aggregator 输出，不是 agent state |
| `outcome-guided routing optimization` | final-answer feedback 优化 router |
| `structural routing policy \pi_\theta` | 被更新的对象 |

避免或慎用：

| 避免表述 | 风险 | 替代表述 |
|---|---|---|
| `graph generation` | 像从零生成 MAS graph | `topology activation` |
| `all-agent sharing` | 像 all-to-all fusion | `access-constrained information flow` |
| `global propagation` | 容易误读 | `graph-level execution under masks` |
| `aggregator updates agents` | aggregator 代替 agent 推理 | `aggregator produces agent-specific contexts` |
| `feedback updates agents` | 像更新 LLM 参数 | `feedback updates routing policy` |
| `learned graph visualization` | 像 post-hoc 图 | `executable communication circuit` |

---

## 6. Claim 风险 checklist

在 baseline / ablation / multi-seed 未完成前，禁止强 claim：

- [ ] 不写 `state-of-the-art`。
- [ ] 不写 `outperforms all baselines`。
- [ ] 不写 `comprehensive experiments demonstrate superiority`。
- [ ] 不把 placeholder baseline 表格解释为最终对比结果。
- [ ] 不把 Figure 1/2 当作实验有效性证据。

推荐保守表达：

```text
current results show
provide initial evidence
can be trained and executed across heterogeneous tasks
diagnostic analyses suggest
should be interpreted as a consolidated performance report
```

---

## 7. 后续 LaTeX edit targets

后续真正改论文时，建议按以下优先级：

| 优先级 | 文件 | 修改目标 |
|---|---|---|
| P0 | `paper/sections/1_introduction.tex` | 精修 Figure 1 引用句和 caption |
| P0 | `paper/sections/4_method.tex` | 精修 Figure 2 overview 句和 caption |
| P0 | `paper/sections/5_experiments.tex` | 修正当前结果段落中与表格数值不一致的问题，保持 baseline placeholder 风险说明 |
| P1 | `paper/sections/0_abstract.tex` | 用两图主线补强摘要叙事 |
| P1 | `paper/sections/3_problem.tex` | 检查 Figure 2 符号与 candidate/readout 定义一致性 |
| P1 | `paper/sections/A_appendix.tex` | 补 GraphTransformer prompt contract、readout edge、hyperparameters |
| P2 | `paper/sections/2_related_work.tex` | 进一步让 related work 与 Figure 1 范式对比对应 |
| P2 | `paper/sections/6_conclusion.tex` | 回扣 Figure 1/2 主线并保留 limitations |

若切换为 PDF 图，具体目标：

```text
paper/sections/1_introduction.tex: figures/Figure1.png → figures/Figure1.pdf
paper/sections/4_method.tex: figures/Figure2.png → figures/Figure2.pdf
```

---

## 8. Reviewer-facing 修改优先级

最优先让 reviewer 在 30 秒内看到：

1. `Figure 1` 解释为什么固定/预定义传播不够；
2. `Figure 2` 解释 SAMAS 的完整闭环；
3. 正文反复强调 `active topology = executable information-access constraints`；
4. `global aggregator` 不等于 all-to-all access；
5. feedback 更新的是 `routing policy`，不是 LLM agent；
6. 实验 claim 谨慎，不夸大未完成 baseline。

---

## 9. 一句话总主线

后续润色全文时，建议反复围绕这句话组织：

```text
Topology specifies access; protocol enforces access; feedback improves access selection.
```

对应中文：

```text
拓扑定义谁能访问谁，协议保证访问约束被执行，反馈优化下一轮应该打开哪些通信通道。
```

当前两张图的最终分工就是：

```text
Figure 1 shows why this shift is needed.
Figure 2 shows how SAMAS implements this shift.
```
