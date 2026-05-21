# Paper 章节重构方案：基于 MAS 拓扑、协议与结构优化主线

本文档基于 `mas_topology_protocol_discussion_notes.md` 和当前 `paper/sections/*.tex` 的内容，给出论文各章节的重构建议。核心目标是把论文从“动态图 + 全局传播”的宽泛表述，收束为一条更精确、更可辩护的主线：

> `SAMAS` 将 LLM 多智能体协作建模为一个闭环的拓扑约束通信过程：在给定 role-specialized agents 和候选通信边空间上，每轮根据 query 与当前 agent thought states 激活稀疏通信子图；随后通过拓扑忠实通信协议把 active topology 执行为 hard information-access constraints；最后利用最终任务反馈优化结构路由策略。

对应英文主张：

> SAMAS formulates LLM-based multi-agent collaboration as state-aware sparse topology activation over a candidate communication space, coupled with topology-faithful protocol execution that turns activated edges into executable information-access constraints, and feedback-guided optimization of the structural routing policy.

---

## 1. 总体重构判断

当前 paper 已经有较好的基本框架：

1. `Introduction` 讲 MAS 通信拓扑的重要性；
2. `Problem Formulation` 已经开始定义 candidate edge space、active graph、active in-neighbor；
3. `Method` 已经按 `SATA`、`Topology-Faithful Global Message Propagation`、`Feedback-Guided Structural Policy Optimization` 三模块组织；
4. `Experiments` 已经覆盖 reasoning、knowledge、code generation 三类任务。

但当前仍有几个需要统一的问题：

| 问题 | 当前风险 | 重构方向 |
|---|---|---|
| `topology generation` 表述偏强 | 容易被理解为从零生成完整 MAS / graph | 改为 `state-aware topology activation` / `active subgraph selection` |
| `global message propagation` 容易误读 | 容易被理解为 fully connected 信息融合 | 明确 `global = graph-level execution`，不是 all-to-all access |
| `communication protocol` 定义不稳定 | 有时像 workflow / debate script，有时像 message propagation | 统一为 active topology 的 executable semantics |
| `aggregator update agent` 表述不准 | 容易误解为 aggregator 替 agent 思考 | 改为 aggregator 生成 `agent-specific aggregated context`，agent 再 self-reasoning |
| `Feedback-Guided Optimization` 对象不清 | 容易被理解为优化 graph / LLM / prompt | 明确优化的是 `SATA` 的 structural routing policy \(\pi_\theta\) |
| Experiments 证据不完整 | baselines / ablations 为空，不能支撑强 superiority claim | 当前阶段写成 evidence scope，避免过强结论 |
| readout / decision edges 不一致 | Method 说 deterministic，Appendix 说 probability drops | 必须统一 readout edge 定义与统计口径 |

---

## 2. 推荐重构后的论文主线

### 2.1 一句话主线

中文：

> `SAMAS` 的核心不是生成完整 MAS，而是在候选通信空间中动态选择稀疏可执行拓扑，并通过拓扑忠实通信协议把这些边真正转化为 agent 状态更新中的信息访问边界。

英文：

> SAMAS does not generate a complete MAS from scratch; it activates sparse executable communication circuits over a fixed candidate edge space and executes them through topology-faithful information-access constraints.

### 2.2 三模块闭环

建议全文都围绕以下闭环展开：

```text
Candidate Communication Space
        ↓
State-Aware Topology Activation, SATA
        ↓
Sparse Active Topology / Communication Circuit
        ↓
Topology-Faithful Global Message Propagation
        ↓
Agent-Specific Aggregated Contexts
        ↓
Agent Self-Reasoning / Update
        ↓
Final Decision and Task Feedback
        ↓
Feedback-Guided Structural Policy Optimization
```

其中三件事必须始终区分：

1. **拓扑选择**：`SATA` 选择哪些候选边被激活；
2. **协议执行**：`Topology-Faithful Global Message Propagation` 按 active topology 控制信息访问；
3. **结构优化**：`Feedback-Guided Structural Policy Optimization` 根据最终答案反馈优化路由策略。

---

## 3. 章节级重构总览

建议保留当前章节顺序：

```text
Abstract
1 Introduction
2 Related Work
3 Problem Formulation
4 Method
5 Experiments
6 Conclusion
Appendix
```

但每章的叙事功能需要重新分工：

| 章节 | 重构后的功能 |
|---|---|
| Abstract | 用极短篇幅讲清 state-aware activation + topology-faithful execution + feedback optimization |
| Introduction | 建立问题：不是 agent 数量问题，而是 topology selection / execution / optimization 脱节 |
| Related Work | 将 prior work 分成 topology design、protocol/propagation、sparse routing 三条线 |
| Problem Formulation | 严格定义 candidate edge、active topology、active in-neighbor、protocol mapping、optimization objective |
| Method | 解释三模块如何实现 formulation，尤其澄清 global aggregation 不等于 fully connected |
| Experiments | 当前应定位为 performance report + diagnostic evidence；最终需补 baselines / ablations |
| Conclusion | 总结闭环贡献，谨慎陈述实验结论，明确 limitations |
| Appendix | 补实现细节：edge construction、GraphTransformer prompt contract、all benchmark hyperparameters、role sets、topology analysis |

---

## 4. Abstract 重构建议

### 当前问题

当前 `0_abstract.tex` 主要问题：

1. 结尾不完整，停在 `The experimental results`；
2. `treats the communication topology as a dynamic graph` 容易显得像从零 graph generation；
3. `global message propagation` 需要明确不是 fully connected fusion；
4. `Final-answer feedback further optimizes the graph` 应改为优化 structural routing policy。

### 建议结构

Abstract 建议采用 5 句结构：

1. **背景**：LLM-MAS 依赖通信结构，而不是简单增加 agent；
2. **缺口**：现有拓扑固定或 state-insensitive，且传播过程不一定忠实执行拓扑；
3. **方法**：提出 `SAMAS`，在候选边空间中进行 state-aware sparse topology activation；
4. **协议**：用 topology-faithful global propagation 执行 active graph，global 是图级执行，faithful 是 per-agent in-neighbor hard mask；
5. **优化与证据**：用 delayed final-answer feedback 优化 structural routing policy，并在多个任务上报告当前证据。

### 推荐写法骨架

> LLM-based multi-agent systems rely not only on agent specialization but also on the communication topology that determines which intermediate thoughts can influence each agent. Existing topology designs are often fixed, template-based, or selected before interaction, and message propagation may fail to enforce the selected topology as an executable information-access constraint. We propose `SAMAS`, a state-aware communication framework that activates sparse round-level communication circuits over a fixed candidate edge space. The activated graph is executed by topology-faithful global message propagation: although the aggregator has a graph-level view, each agent-specific aggregated context is constrained by a hard in-neighbor whitelist derived from the active topology. Finally, `SAMAS` optimizes the structural routing policy from delayed final-answer feedback with sparsity and load-balancing regularization, and we evaluate it across reasoning, knowledge, and code-generation benchmarks.

注意：如果 baselines 还没有补齐，不要在 abstract 中写 `outperforms`，只写 `we evaluate` / `current results show` / `provide evidence`。

---

## 5. Introduction 重构建议

### 当前问题

`Introduction` 当前的问题主要集中在贡献表述：

- 第一条 contribution 说 `adaptive graph structure generation`，偏离当前讨论中建议的 `topology activation`；
- 第一条还写了 `sequentially unconstrained global message propagation`，这与 `topology-faithful` 完全相反；
- 第三条 contribution 未完成；
- `protocol` 一词在 fixed communication protocols 与本文 protocol execution 之间容易混淆。

### 推荐叙事顺序

Introduction 建议按以下逻辑重写：

#### 5.1 第一段：为什么 MAS 需要通信结构

强调：

- 单 agent 受限于单一视角；
- MAS 通过 role specialization、cross-verification、evidence integration 提升能力；
- 但 MAS 的收益不是简单来自更多 agent，而是来自信息如何流动。

#### 5.2 第二段：通信拓扑是核心变量

强调：

- topology 决定谁可以读取谁的 thought；
- 好的 topology 可以促进互补推理；
- 不合适的 topology 会导致 redundant context、noise amplification、useful evidence isolation。

#### 5.3 第三段：现有工作局限

建议明确写三个 bottlenecks：

1. **state-insensitive topology selection**：拓扑通常在交互前固定，不能随 thought states 变化；
2. **topology-agnostic propagation**：生成或选择的图没有严格转化为信息访问边界；
3. **delayed-feedback structural optimization**：边激活是离散动作，LLM 是黑盒，不能普通反传。

#### 5.4 第四段：SAMAS 解决方案

用 `generate--activate--propagate--decide` 解释，但要避免让 `generate` 被误解为 graph generation。

推荐写法：

> At each round, agents first produce their own thought states. `SATA` then activates a sparse subset of candidate communication edges conditioned on the query, roles, and current states. The topology-faithful propagation module executes the resulting active graph by assigning each receiver a hard in-neighbor whitelist, so global aggregation does not collapse into all-to-all communication. Finally, task-level correctness feedback updates the structural routing policy.

#### 5.5 Contributions 建议

建议改为三条：

1. **Formulation**
   > We formulate LLM-based multi-agent collaboration as a topology-constrained communication problem, where candidate edges define possible information-access channels, active edges define executable communication constraints, and the collaboration protocol enforces admissible information flow.

2. **Method**
   > We propose `SAMAS`, which combines state-aware topology activation, topology-faithful global message propagation, and feedback-guided structural routing optimization into a closed-loop MAS communication framework.

3. **Evidence**
   > We evaluate `SAMAS` across reasoning, knowledge, and code-generation benchmarks and analyze the learned communication structures through sparsity, topology evolution, routing confidence, and correct-vs-incorrect comparisons.

如果 matched baselines 后续补齐，可以把第三条改成 stronger empirical claim；否则保持谨慎。

---

## 6. Related Work 重构建议

### 当前问题

当前 `Related Work` 只有两个 paragraph，内容较密：

1. topology design 与 topology execution 混在一起；
2. collaborative agents 与 MoE routing 混在一起；
3. `protocol` 既指 hand-crafted workflow，又指本文的 executable information-access rules，容易混淆。

### 推荐结构

建议改成三个 paragraph 或三个 subsection：

#### 6.1 Multi-agent Topology Design

覆盖：

- fixed graph：chain、star、tree、complete graph、debate topology；
- template optimization：GPTSwarm；
- graph generation / design：G-Designer、CARD、ARG-Designer、MASS；
- dynamic participation：DyLAN、AgentVerse 等。

重点对比：

> 这些方法证明 topology 很重要，但多数是在交互前决定结构，或者从模板 / graph generation 角度处理，而不是每轮基于 current thought states 在候选通信空间中激活稀疏通信 circuit。

#### 6.2 Communication Protocol and Message Propagation

覆盖：

- debate、workflow、role-assignment、chain-style collaboration；
- graph message passing、graph attention、graph transformer；
- MPAS、EIB-Learner 等。

重点对比：

> 本文中的 protocol 不是固定聊天脚本，而是 active topology 的执行语义。区别在于 topology must specify access, and protocol must enforce access。

#### 6.3 Sparse Routing and Feedback-driven Structure Optimization

覆盖：

- MoE sparse gating；
- router / expert selection；
- black-box LLM agents 与 discrete communication edges；
- delayed task-level feedback。

重点对比：

> 与标准 MoE 不同，SAMAS 的 experts 是 black-box LLM agents，routing actions 是 discrete communication edges，反馈来自最终任务正确性而不是可微分 token-level loss。

---

## 7. Problem Formulation 重构建议

当前 `Problem Formulation` 是最接近目标叙事的章节，建议保留三小节：

```text
3.1 MAS Communication Topology
3.2 MAS Collaboration Protocol
3.3 MAS Structure Optimization
```

但需要补强几个定义。

### 7.1 MAS Communication Topology

需要明确区分：

- agent set \(\mathcal{A}=\{a_1,\ldots,a_N\}\)；
- decision/readout operation \(a_d\)；
- candidate agent-to-agent edges；
- readout edges；
- active edge set。

推荐定义：

\[
\Omega_{\mathrm{agent}}
=
\{a_j\rightarrow a_i \mid a_j,a_i\in\mathcal{A}, j\neq i\}.
\]

如果保留 readout edges：

\[
\Omega = \Omega_{\mathrm{agent}} \cup \mathcal{E}_{\mathrm{readout}}.
\]

然后说明：

> An edge \(a_j\rightarrow a_i\) is an information-access channel. When active, receiver \(a_i\) may condition on sender \(a_j\)'s thought; when inactive, that thought is excluded from \(a_i\)'s update context.

### 7.2 MAS Collaboration Protocol

建议引入 protocol mapping：

\[
\Pi:(x,\mathbf{H}^{(t)},\mathcal{G}^{(t)})\rightarrow \mathbf{H}^{(t+1)}.
\]

其中：

\[
\mathcal{G}^{(t)}=(\mathcal{A},\mathcal{E}^{(t)}),
\]

\[
\mathcal{N}_i^{(t)}=\{a_j:(a_j\rightarrow a_i)\in\mathcal{E}^{(t)}\}.
\]

状态更新写成：

\[
\mathbf{h}_i^{(t+1)}
=
\Phi_i
\left(
    x,
    \mathbf{h}_i^{(t)},
    \{\mathbf{h}_j^{(t)}:a_j\in\mathcal{N}_i^{(t)}\}
\right).
\]

需要补一句空入邻居处理：

> If \(\mathcal{N}_i^{(t)}=\emptyset\), agent \(a_i\) receives no external messages in that round; it may still perform self-conditioned reasoning from \(x\) and \(\mathbf{h}_i^{(t)}\), but no other agent's thought enters its update context.

### 7.3 MAS Structure Optimization

需要明确优化对象：

\[
\pi_\theta(\mathcal{E}_{\mathrm{route}}^{(t)}\mid x,\mathbf{H}^{(t)},\Omega_{\mathrm{r}}).
\]

强调它不是优化：

- LLM 参数；
- agent role prompt；
- 候选边空间 \(\Omega\) 本身；
- 人工 edge label；
- final decision agent 的规则。

而是优化：

> 在当前 query 和 agent thought states 下，哪些候选通信边应该被激活。

---

## 8. Method 重构建议

Method 当前三模块方向正确，建议重点澄清实现语义。

### 8.1 State-Aware Topology Activation

当前小节基本可保留，但建议强化：

- `SATA` 不是 graph generator；
- 输入是 \(x,\mathbf{H}^{(t)},\Omega_{\mathrm{r}}\)；
- 输出是 \(\mathcal{E}_{\mathrm{route}}^{(t)}\)，即当前轮稀疏通信 circuit；
- activation probability 只用于结构选择 / policy optimization，不是 dense aggregation weight。

推荐开头：

> SATA turns a dense candidate communication space into a round-level sparse communication circuit. Its role is not to generate a new MAS topology from scratch, but to activate a small subset of existing candidate information-access channels under the current reasoning state.

### 8.2 Topology-Faithful Global Message Propagation

这是最需要精修的小节。

#### 必须澄清 `global` 的含义

`global` 指：

> aggregator 在一次调用中看到当前 active graph 的完整图级描述，包括所有 agent thoughts 和每个 agent 的 in-neighbor whitelist。

但它不表示：

> 每个 agent 可以读取所有其他 agent 的 thought。

推荐写法：

> The propagation module is global in execution but local in information access. The aggregator receives a full view of the active graph, but each agent-specific aggregated context is constrained by a hard in-neighbor whitelist derived from \(\mathcal{E}^{(t)}\).

#### 必须澄清 aggregator 不是替 agent 思考

当前讨论中已经明确：aggregator 生成的是 `agent-specific aggregated context`，不是最终 agent state，也不是 agent 参数更新。

推荐表述：

> The global aggregator does not replace agent reasoning. Instead, it executes the communication protocol by producing an agent-specific topology-faithful aggregated context. Each agent then uses this context to continue its own reasoning in the subsequent update step.

对应形式化：

聚合阶段：

\[
\tilde{\mathbf{h}}_i^{(t)}
=
\mathrm{Agg}_\phi
\left(
    x,
    \mathbf{h}_i^{(t)},
    \{\mathbf{h}_j^{(t)}:a_j\in\mathcal{N}_i^{(t)}\}
\right).
\]

agent 自己更新：

\[
\mathbf{h}_i^{(t+1)}
=
\Phi_i
\left(
    x,
    \mathbf{h}_i^{(t)},
    \tilde{\mathbf{h}}_i^{(t)}
\right).
\]

#### 必须澄清空入邻居

空入邻居：

\[
\mathcal{N}_i^{(t)}=\emptyset
\]

表示 agent 当前轮没有接收外部信息，不一定是图中完全孤立。它可能仍有 outgoing edges，被其他 agent 读取。

推荐写法：

> An empty in-neighbor set means that the agent is input-isolated in the current round: it receives no external thoughts, although its own thought may still be accessible to other agents through outgoing active edges. Therefore, empty in-neighbor does not necessarily imply complete graph isolation.

### 8.3 Feedback-Guided Structural Policy Optimization

当前小节方向正确，但需要检查一个建模一致性问题：

- 前面用 noisy Top-K 选择固定数量边；
- 后面用 Bernoulli log-prob 写 route set probability。

建议二选一：

1. 如果实际训练近似 Bernoulli policy，则写：
   > We use the Bernoulli log-probability as a surrogate objective for the hard Top-K structural action.

2. 如果希望严格写 Gumbel-Top-K policy，则需要改 log-prob 形式。

当前最简单稳妥写法是：

> Although the realized topology is projected to a hard Top-K set for propagation, we optimize a Bernoulli surrogate induced by the edge activation probabilities, which assigns feedback to selected and non-selected candidate edges.

---

## 9. Experiments 重构建议

### 当前问题

当前 `Experiments` 最大问题是：

- baselines 还是 `--`；
- ablation / cost / robustness / scalability 为空；
- 当前结果不能支撑最终 superiority claim；
- HumanEval 100.00 Pass@1 应谨慎解释；
- Appendix 只给 3 个 benchmark 的 hyperparameters，但 Experiments 有 7 个 benchmark。

### 推荐章节结构

建议重构为：

```text
5.1 Experimental Setup
5.2 Main Results / Current Performance Report
5.3 Ablation Study
5.4 Cost-effectiveness Analysis
5.5 Topology and Protocol Diagnostics
5.6 Robustness and Scalability
```

### 9.1 Experimental Setup

需要写清楚：

- datasets and metrics；
- evaluation split；
- backbone model；
- agent roles；
- communication rounds；
- training iterations；
- edge budget / Top-K；
- aggregation strategy；
- baselines matched setting。

### 9.2 Main Results

如果 baselines 还没完成，标题建议暂时写：

> Current Performance Report

或正文明确：

> Since matched baselines are still pending, this table should be interpreted as a consolidated report of the current SAMAS runs rather than a final superiority comparison.

### 9.3 Ablation Study

为了支撑核心方法，至少需要以下 ablations：

| Ablation | 目的 |
|---|---|
| w/o `SATA`，固定 topology | 验证 state-aware activation 的必要性 |
| random sparse topology | 验证 learned routing 优于随机稀疏结构 |
| complete graph / dense propagation | 验证不是越 dense 越好 |
| w/o topology-faithful mask | 验证 active topology 不是 visualization artifact |
| w/o feedback optimization | 验证 delayed correctness feedback 有效 |
| w/o sparsity regularizer | 验证稀疏正则作用 |
| w/o balance regularizer | 验证 load balancing 防止 routing collapse |
| different Top-K / edge budget | 验证通信成本与性能 trade-off |

### 9.4 Cost-effectiveness Analysis

建议报告：

- average active edge count；
- token cost；
- latency / LLM calls；
- accuracy-cost curve；
- sparse active graph vs complete graph；
- GraphTransformer one-call aggregation vs per-agent aggregation。

### 9.5 Topology and Protocol Diagnostics

这部分非常适合支撑本文创新：

- edge probability evolution；
- active edge heatmap；
- in-degree / out-degree distribution；
- active in-neighbor count；
- correct vs incorrect topology comparison；
- routing confidence vs correctness；
- expert pool usage；
- empty in-neighbor / input-isolated agent ratio。

### 9.6 Robustness and Scalability

建议至少规划：

- multi-seed；
- different number of agents；
- different rounds \(T\)；
- different edge budget \(K\)；
- larger candidate edge spaces；
- different backbone models。

---

## 10. Conclusion 重构建议

当前 `Conclusion` 基本为空，需要补三段。

### 10.1 Summary

重申：

> SAMAS transforms LLM-MAS collaboration from a fixed workflow into a learnable topology-constrained communication process.

### 10.2 Evidence

根据当前实验状态谨慎写：

> Current experiments show that SAMAS can be trained and executed across arithmetic reasoning, mathematical problem solving, knowledge-intensive QA, and code generation, while producing analyzable sparse communication structures.

如果 baselines 没补齐，不写 `outperforms all baselines`。

### 10.3 Limitations and Future Work

建议列：

- matched baselines 与 multi-seed 仍需补齐；
- prompt-based hard mask 依赖 LLM 遵循协议；
- discrete edge credit assignment 仍然粗粒度；
- Top-K 与 Bernoulli surrogate 的理论一致性需要更严谨；
- large-scale agents / longer-horizon tasks 需要验证；
- future work 可加入 protocol verifier、adaptive K、cost-aware routing、edge-level diagnostics。

---

## 11. Appendix 重构建议

Appendix 应承担“实现细节与诊断证据”的作用。

建议结构：

```text
A.1 Candidate Edge Construction
A.2 GraphTransformer Prompt Contract
A.3 Hyperparameters for All Benchmarks
A.4 Agent Role Definitions
A.5 Additional Topology Analysis
A.6 Cost Accounting and LLM Call Budget
```

### A.1 Candidate Edge Construction

说明：

- agent-to-agent non-self directed edges；
- readout / decision edges；
- paper 中使用 sender-to-receiver 语义；
- 如代码内部存储是 receiver-to-accessible-sender，需要在 appendix 简短说明或完全不暴露。

### A.2 GraphTransformer Prompt Contract

建议补：

- full graph view；
- per-agent in-neighbor whitelist；
- hard mask rule；
- output format；
- empty in-neighbor handling；
- parsing fallback。

这能帮助 reviewer 理解 `Topology-Faithful Global Message Propagation` 如何实际执行。

### A.3 Hyperparameters for All Benchmarks

当前只列 GSM8K / MATH / MMLU-Pro，但主实验有 7 个 benchmark。需要补齐：

- GSM8K；
- MATH；
- MMLU-Pro；
- AQUA；
- MultiArith；
- SVAMP；
- HumanEval。

并统一：

- `DeepSeek` vs `DeepSeek-V4-Flash`；
- `alpha_1` / `alpha_2` 是否固定还是 tuned per task；
- Top-K / backup routes；
- route EMA；
- pool bonus。

### A.4 Agent Role Definitions

需要补完整：

- arithmetic/math agents；
- MMLU-Pro agents；
- HumanEval programming agents；
- final decision agent；
- AQUA / SVAMP / MultiArith 是否复用 math agents。

### A.5 Additional Topology Analysis

当前已有 edge evolution 和 correct-vs-incorrect 分析，可以扩展为：

- centrality；
- active edge sparsity；
- load balance；
- routing confidence；
- expert-pool diagnostics；
- per-task learned topology summaries。

---

## 12. 需要优先修复的横向不一致

### 12.1 Contribution 第一条必须改

当前：

> adaptive graph structure generation as the communication topology and sequentially unconstrained global message propagation as the communication protocol

应改为：

> state-aware topology activation and topology-faithful protocol execution

这是最高优先级。

### 12.2 `global` 必须重新解释

全文出现 `global message propagation` 时，应补充：

> global in execution, topology-faithful in information access

避免 reviewer 误解为 all-to-all fusion。

### 12.3 readout / decision edge 必须统一

当前 Method 说 readout edges deterministic，但 Appendix 说 decision-agent edge probabilities decrease。必须确定：

1. decision edges 是否参与 routing policy；
2. readout edges 是否始终 active；
3. Appendix 中统计的 `decision-agent edges` 是否其实是代码存储方向下的 readable-agent edges；
4. cost / sparsity 是否计算 readout edges。

建议优先在 Problem 和 Method 中定义：

- \(\Omega_{\mathrm{r}}\)：stochastic routing edges；
- \(\mathcal{E}_{\mathrm{readout}}\)：deterministic readout edges；
- 若实际代码不一致，则以代码为准修正文稿。

### 12.4 Abstract 和 Conclusion 不能做强实验结论

在 baselines、multi-seed、ablation 未完成前，避免：

- `SAMAS significantly outperforms ...`；
- `state-of-the-art`；
- `comprehensive experiments demonstrate superiority`。

建议使用：

- `we evaluate`；
- `current results show`；
- `provide initial evidence`；
- `diagnostic analyses suggest`。

---

## 13. 推荐术语替换表

| 避免使用 | 推荐使用 |
|---|---|
| topology generation | state-aware topology activation |
| generate a graph | activate a sparse active subgraph |
| optimize the graph | optimize the structural routing policy |
| global propagation | topology-faithful global propagation |
| global = all agents communicate | global = graph-level execution |
| aggregator updates agents | aggregator produces agent-specific aggregated contexts |
| protocol agreement | executable communication protocol |
| message sharing | admissible information access |
| no edge means deleted agent | no active in-neighbor means input-isolated for that round |
| learned graph visualization | executable communication circuit |

---

## 14. 建议最终章节标题

当前标题可以保留，但如果想更贴合重构主线，可以考虑：

1. `SAMAS: State-Aware Sparse Communication for LLM Multi-Agent Systems`
2. `SAMAS: Topology-Faithful State-Aware Communication in LLM Multi-Agent Systems`
3. `SAMAS: Learning Executable Communication Topologies for LLM Multi-Agent Collaboration`
4. `SAMAS: State-Aware Topology Activation and Faithful Propagation for LLM Multi-Agent Systems`

如果保留当前标题：

> `SAMAS: State-Aware Multi-Agent Communication Topology via Global Message Propagation`

建议在 abstract 和 introduction 中明确 `Global Message Propagation` 不是 fully connected propagation。

---

## 15. 推荐写作优先级

建议按以下顺序修改 paper：

1. **先改 Introduction contributions**：修正错误主张，统一全文方向；
2. **补完 Abstract**：用新主线重写，并避免强实验 claim；
3. **强化 Problem Formulation**：补 candidate edge construction、protocol mapping、empty in-neighbor；
4. **精修 Method 4.2**：解释 global aggregator、in-neighbor whitelist、agent-specific aggregated context；
5. **解决 readout edge 一致性**：统一 Method / Appendix / analysis；
6. **重组 Related Work**：拆出 topology design、protocol execution、sparse routing；
7. **补 Experiments 的 ablation 与 diagnostics**：支撑机制而不只报性能；
8. **补 Conclusion 与 Limitations**；
9. **扩展 Appendix 实现细节**。

---

## 16. 最终建议

这篇 paper 最有说服力的叙事不是“我们提出了一个新的全局消息传播器”，而是：

> 现有 LLM-MAS 的问题不只是拓扑固定，而是拓扑选择、拓扑执行和拓扑优化彼此脱节。`SAMAS` 的贡献是把三者闭环：每轮按状态选择稀疏通信边，严格按照激活拓扑执行消息传播，并利用最终任务反馈优化结构路由策略。

因此全文应该让 reviewer 反复看到同一个逻辑：

```text
candidate edge space 给出可能通信范围；
SATA 选择当前轮 active topology；
topology-faithful protocol 把 active edges 执行为信息访问边界；
agent 基于 topology-faithful aggregated context 自己继续推理；
final-answer feedback 优化 structural routing policy。
```

只要这条线统一，`SAMAS` 的创新点会比单纯说 “dynamic graph + global propagation” 更清晰，也更不容易被质疑为只是换了一个 graph visualization 或 dense aggregation prompt。
