# MAS 协作新范式思考：拓扑结构与通信协议的联合设计

## 0. 结论先行

你的判断方向是合理的，而且非常适合作为这篇文章的核心叙事：**多智能体协作的关键不只是增加 agent 数量或设计角色 prompt，而是决定信息如何在 agent 之间流动。** 因此，把 LLM-based MAS collaboration 重新表述为围绕 `communication topology` 和 `collaboration / propagation protocol` 的联合设计，是有说服力的。

但建议不要直接写成：

> MAS 协作 = 拓扑结构生成 + 通信协议约定。

这个表述有两个风险：

1. **“拓扑结构生成”容易过度**：当前 `SAMAS` 不是像 `ARG-Designer` 那样从零生成 agent 数量、agent 角色和完整通信图，而是在给定 agent 集合与候选边空间 `\Omega` 上做每轮的稀疏边激活。
2. **“通信协议约定”偏弱**：当前方法强调的不是软性的协议约定，而是 `topology-faithful protocol execution`，即激活的边要真实约束消息访问。

更准确的核心命题应是：

> 本文将 LLM 多智能体协作建模为“状态感知通信拓扑选择”和“拓扑忠实传播协议执行”的闭环问题：系统在每轮根据 agent 当前推理状态激活稀疏通信子图，并通过硬信息访问边界保证消息传播严格遵守该拓扑，最终用任务正确性反馈优化通信结构。

英文核心表述：

> We formulate LLM-based multi-agent collaboration as a joint problem of state-aware communication topology activation and topology-faithful protocol execution. Rather than fixing a communication graph before interaction, SAMAS activates sparse communication circuits over a fixed candidate edge space according to agents' evolving thought states, executes message propagation under hard topology constraints, and refines the structural routing policy from downstream correctness feedback.

---

## 1. 这个 framing 为什么合理

### 1.1 它抓住了 MAS 协作的真正变量

传统 MAS 论文容易把协作写成：

- 多个 agent 分别承担不同角色；
- agent 之间进行 debate / discussion；
- 最后由一个 decision agent 汇总答案。

但这只是描述了“有多个 agent 在对话”，没有解释协作为什么有效。更核心的问题是：

- 谁能读取谁的中间 thought？
- 哪些 partial solution 应该被传播？
- 错误信息是否会扩散？
- 不同轮次是否需要不同通信路径？
- 最终正确性是否能反过来优化通信结构？

这些问题都指向 `communication topology` 和 `propagation protocol`。因此，把协作从“多 agent 对话脚本”提升到“信息流结构设计”，是这篇文章最有价值的抽象。

### 1.2 现有论文材料已经支持这个方向

当前论文的 `Problem Formulation` 已经采用三段式结构：

1. `MAS Communication Topology`
2. `MAS Collaboration Protocol`
3. `MAS Structure Optimization`

这说明论文已经在形式化层面把 MAS 协作拆成：

- **拓扑是什么**：agent 是节点，通信边是信息访问通道；
- **协议如何执行**：每轮 agent 只能读取 active in-neighbors；
- **结构如何优化**：用最终任务反馈优化离散边选择策略。

这正好支撑“拓扑 + 协议”的核心叙事。

### 1.3 方法三模块也天然对应这个 framing

`SAMAS` 的三个模块可以直接映射到这个新范式：

| 新范式要素 | SAMAS 模块 | 回答的问题 |
|---|---|---|
| 通信拓扑如何产生 | `SATA` / State-Aware Topology Activation | 当前状态下谁应该和谁通信？ |
| 通信协议如何执行 | `Topology-Faithful Global Message Propagation` | 选出的边如何真实约束消息传播？ |
| 拓扑与协议如何改进 | `Feedback-Guided Structural Policy Optimization` | 通信结构如何从最终结果中学习？ |

因此，论文可以围绕一个闭环写：

```text
agent thought generation
        ↓
state-aware topology activation
        ↓
topology-faithful protocol execution
        ↓
final decision
        ↓
feedback-guided structural optimization
```

这比单独罗列 `SATA`、`GraphTransformer`、`REINFORCE` 更像一篇完整论文的核心创新。

---

## 2. 需要修正的关键概念

### 2.1 从“拓扑结构生成”改为“拓扑激活 / 选择 / 学习”

建议主文中少用：

> topology generation

除非明确说明是 broad sense。更贴合当前方法的是：

- `state-aware topology activation`
- `round-level sparse topology selection`
- `sparse communication circuit activation`
- `active subgraph selection over a candidate edge space`
- `learnable structural routing policy`

原因是当前 `SAMAS` 的技术对象是：

\[
\mathcal{E}^{(t)} \sim \pi_\theta(\cdot \mid x, \mathbf{H}^{(t)}, \Omega),
\qquad \mathcal{E}^{(t)} \subseteq \Omega.
\]

也就是说，agent 集合 `\mathcal{A}` 和候选边集合 `\Omega` 已经存在；方法学习的是每一轮激活哪些边。

推荐中文表述：

> `SAMAS` 并不是从零生成完整 MAS，而是在给定 role-specialized agents 和候选通信边空间上，按当前 reasoning states 动态激活稀疏通信子图。

推荐英文表述：

> SAMAS does not generate a complete MAS from scratch. Instead, it performs round-level sparse topology activation over a fixed set of role-specialized agents and candidate communication edges.

### 2.2 从“通信协议约定”改为“拓扑忠实协议执行”

“协议约定”听起来像人为规定的 communication rule，而当前方法的关键是：

- 选出的拓扑不是图示；
- active edge 是真实的信息访问权限；
- inactive edge 是真实的信息屏蔽；
- 每个 agent 的更新只能使用 active in-neighbors。

因此建议使用：

- `topology-faithful protocol execution`
- `topology-constrained message propagation`
- `hard information-access boundary`
- `executable communication protocol`
- `mask-constrained global aggregation`

推荐中文表述：

> 通信协议不是静态对话脚本，而是对 active topology 的可执行语义：当且仅当边 `a_j -> a_i` 被激活时，receiver `a_i` 才能读取 sender `a_j` 的 thought。

推荐英文表述：

> The collaboration protocol gives operational semantics to the active topology: an agent may consume another agent's thought only if the corresponding directed edge is active.

### 2.3 从“新范式”改为“新视角 / 新框架”

可以在写作中强调 `new perspective`，但要避免过度宣称已经建立完整 paradigm。更稳妥的表达是：

- `we propose a topology-centric perspective`
- `we operationalize MAS collaboration as ...`
- `we formulate LLM-based MAS collaboration as ...`
- `this offers a practical framework for ...`

避免：

- `we establish a new paradigm`
- `we prove that MAS collaboration is ...`
- `we solve multi-agent collaboration`
- `we outperform all existing methods`

原因是当前实验仍缺少完整 matched baselines、核心 2×2 ablation、多 seed 和 cost-matched 对比。

---

## 3. 论文最核心创新命题

### 3.1 一句话版本

中文：

> `SAMAS` 将 LLM 多智能体协作从静态对话协议转化为一个状态感知、拓扑约束、反馈优化的信息流控制问题。

英文：

> SAMAS turns LLM-based multi-agent collaboration from a static interaction script into a state-aware, topology-constrained, and feedback-optimized information-flow control problem.

### 3.2 三句话版本

中文：

> 多智能体协作的关键不是 agent 越多越好，而是谁能在何时读取谁的中间推理。本文将协作建模为通信拓扑与传播协议的联合执行：通信拓扑定义可执行的信息访问边，传播协议保证 agent 更新严格遵守 active in-neighbor mask。基于这一视角，`SAMAS` 每轮根据当前 thought states 激活稀疏通信 circuit，并用最终正确性反馈优化结构路由策略。

英文：

> The effectiveness of multi-agent collaboration is not determined merely by the number of agents, but by which intermediate thoughts are exposed to which agents and when. We model collaboration as the joint execution of communication topology and propagation protocol: the topology specifies executable information-access edges, while the protocol enforces active in-neighbor constraints during state updates. Under this view, SAMAS activates sparse communication circuits from current thought states and optimizes the structural routing policy using final-answer feedback.

### 3.3 Contribution 版本

建议贡献写成三条或四条。

#### 版本 A：三条贡献

1. **Problem / Perspective**  
   We formulate LLM-based multi-agent collaboration as a topology-constrained communication problem, where active edges define executable information-access channels and collaboration protocols determine how admissible information propagates across rounds.

2. **Method**  
   We propose `SAMAS`, a state-aware communication framework that activates sparse round-level communication circuits via `SATA` and executes them through topology-faithful global message propagation.

3. **Optimization and Evidence**  
   We optimize the discrete structural routing policy from downstream correctness feedback with sparsity and load-balancing regularization, and provide empirical and topology-analysis evidence across reasoning, knowledge, and code-generation benchmarks.

#### 版本 B：四条贡献

1. We identify state-insensitive topology design and topology-agnostic propagation as two coupled bottlenecks in LLM-based MAS collaboration.
2. We formulate MAS collaboration as the joint problem of state-aware topology activation and topology-faithful protocol execution.
3. We propose `SAMAS`, which combines `SATA`, topology-faithful global propagation, and feedback-guided structural policy optimization into a closed loop.
4. We evaluate `SAMAS` across seven benchmarks and analyze learned communication structures through topology evolution, edge heatmaps, centrality, and expert-pool diagnostics, while clearly scoping current evidence and remaining ablation needs.

---

## 4. 整篇文章应该如何围绕这个来写

### 4.1 Abstract：用“拓扑 + 协议脱节”作为核心 gap

摘要应避免写成“我们提出一个新 routing 方法”。更好的写法是：

1. MAS 背景：LLM-based MAS 依赖 agent 间通信；
2. 关键变量：communication topology 决定中间证据如何交换；
3. Gap：现有拓扑固定 / 模板化，且 topology 与 propagation 经常脱节；
4. Method：`SAMAS` 学习 sparse executable communication circuits；
5. Mechanism：`SATA` 每轮激活边，propagation 只遵守 active in-neighbors，feedback 更新 router；
6. Evidence：GSM8K / MATH / MMLU 的可训练性与拓扑结构证据；
7. Takeaway：adaptive and interpretable topology-constrained collaboration。

可直接使用的英文摘要骨架：

```text
LLM-based multi-agent systems improve complex reasoning by distributing problem solving across role-specialized agents, but their effectiveness depends critically on how intermediate thoughts are exchanged and constrained. Existing topology designs are often fixed before interaction or learned as template modifications, making information flow insensitive to agents' evolving reasoning states. Moreover, learned or generated edges are not always enforced as executable constraints during message propagation. We propose SAMAS, a state-aware communication framework that learns sparse executable communication circuits and performs topology-faithful global message propagation. At each reasoning round, SATA scores candidate agent-to-agent channels from role and current thought-state representations and activates a sparse topology through Top-K Gumbel routing. The activated graph then serves as a hard information-access boundary: each agent aggregates only admissible messages from active in-neighbors, while final-answer feedback optimizes the structural routing policy with sparsity and load-balancing regularization. Experiments and topology analyses suggest that state-aware, topology-constrained propagation offers a practical path toward adaptive and interpretable LLM-based multi-agent collaboration.
```

注意：如果摘要中写实验数字，建议只强写最稳的 `GSM8K` 和 `MATH`，对 `MMLU` 写成 heterogeneous setting / stress case，不要写成全面胜利。

---

### 4.2 Introduction：围绕“协作不是 agent 数量，而是信息流结构”展开

Introduction 建议采用以下段落主线。

#### 第 1 段：为什么需要 MAS

说明单个 LLM agent 有单一视角、难以自我纠错、难以同时承担 solver / critic / verifier 等角色，因此需要 role-specialized agents。

#### 第 2 段：MAS 的关键不是数量，而是通信拓扑

核心句：

> The benefit of multi-agent collaboration does not arise merely from increasing the number of agents; it depends on the communication topology that determines which intermediate thoughts are exposed, routed, and integrated.

中文逻辑：

- agent 多不必然更强；
- 如果全连接，会引入噪声和成本；
- 如果固定拓扑，会错过状态相关的有效路径；
- 如果局部聚合，会碎片化证据。

#### 第 3 段：已有方法已经认识到 topology 重要，但仍有不足

按三类写：

1. fixed protocols：chain / star / tree / full / debate；
2. template optimization：GPTSwarm / G-Designer 等；
3. graph generation / conditional design：CARD / ARG-Designer / MASS 等。

关键不是批评它们“没有用”，而是指出它们多集中在 interaction-before topology 或 template-level topology。

#### 第 4 段：本文 gap

建议明确写四个 gap：

1. **state-insensitive topology**：很多图在推理前确定；
2. **topology-propagation mismatch**：图不一定真实约束消息访问；
3. **dense vs local dilemma**：全连接噪声高，局部聚合碎片化；
4. **feedback learning challenge**：离散边 + black-box LLM 使结构优化困难。

#### 第 5 段：提出 SAMAS

不要只说“我们提出一个框架”，要说它如何对应上述 gap：

- `SATA` 解决 state-aware topology activation；
- `Topology-Faithful Global Message Propagation` 解决 executable topology；
- `Feedback-Guided Structural Policy Optimization` 解决 delayed final feedback 下的结构学习。

#### 第 6 段：实验与贡献

实验表述要保守：

- 可以说 `SAMAS` can be trained and executed across seven benchmarks；
- 可以说 GSM8K / MATH 有稳定 loss reduction；
- 可以说 learned topology is analyzable；
- 不要说全面 SOTA 或 consistent superiority。

---

### 4.3 Problem Formulation：让“拓扑 + 协议”成为正式定义

这一节是最能体现新范式的地方。建议保持当前三小节：

```latex
\subsection{MAS Communication Topology}
\subsection{MAS Collaboration Protocol}
\subsection{MAS Structure Optimization}
```

每节承担不同功能：

#### MAS Communication Topology

定义：

- agent 集合 `\mathcal{A}`；
- thought state `\mathbf{h}_i^{(t)}`；
- candidate edge space `\Omega`；
- edge `a_j -> a_i` 是 information-access channel。

核心句：

> An edge is not a descriptive relation but an executable information-access channel.

#### MAS Collaboration Protocol

定义：

- active edge set `\mathcal{E}^{(t)}`；
- active graph `\mathcal{G}^{(t)}`；
- active in-neighbor `\mathcal{N}_i^{(t)}`；
- state update `\Phi_i(...)`。

核心句：

> The protocol gives operational semantics to the topology: inactive edges are real communication barriers rather than post-hoc visualization artifacts.

#### MAS Structure Optimization

定义：

\[
\mathcal{E}^{(t)} \sim \pi_\theta(\cdot \mid x, \mathbf{H}^{(t)}, \Omega)
\]

以及最终优化目标：

\[
\max_\theta \mathbb{E}[\mathcal{R}(x,y) - \lambda \sum_t C(\mathcal{E}^{(t)})].
\]

这一节的重点是把本文问题从“设计一个新模块”提升为“定义一种可优化的 MAS 协作结构”。

---

### 4.4 Method：不要写成模块堆叠，而要写成闭环

方法节建议围绕 `generate--activate--propagate--decide--optimize` 写。

#### 4.1 State-Aware Topology Activation

强调：

- 它不是完整图生成器；
- 它是 active edge selector；
- 输入是 query、role、current thought states；
- 输出是 sparse executable communication circuit。

推荐句：

> SATA turns a dense candidate communication space into a round-level sparse communication circuit.

#### 4.2 Topology-Faithful Global Message Propagation

强调：

- global 不等于全连接；
- global 表示一次图级协调处理；
- faithful 表示每个 agent 更新只能使用 active in-neighbors；
- 这是让 topology 从“图”变成“协议”的关键。

推荐句：

> Global propagation provides graph-level coordination, while topology-faithful masking ensures that each state update remains constrained by the selected active in-neighbors.

#### 4.3 Feedback-Guided Structural Policy Optimization

强调：

- 边选择是 discrete structural action；
- LLM agent 是 black-box；
- 没有 edge-level labels；
- reward 是 final correctness；
- regularizer 控制 sparsity 和 load balance。

推荐句：

> The selected communication circuit is treated as a discrete structural action, and final-answer correctness provides delayed feedback for updating the routing policy.

---

### 4.5 Experiments：围绕“这个新范式是否成立”设计证据

实验不是只证明 accuracy，而是要证明三个命题：

#### RQ1：拓扑协作框架是否可训练、可执行？

证据：七个 benchmark 的主结果，尤其是：

| Benchmark | 当前结果 | 写作口径 |
|---|---:|---|
| `GSM8K` | 96.66 | 强证据，可写训练稳定 |
| `MATH` | 95.50 | 强证据，可写训练稳定 |
| `MMLU` | 79.50 | 异构 9-agent stress case，需承认 loss noisy |
| `AQUA/MultiArith/SVAMP/HumanEval` | 有结果 | 可报主表，但结构分析证据要谨慎 |

#### RQ2：拓扑和协议是否都必要？

这是最重要的 ablation。建议核心 2×2：

| Topology | Propagation | Variant | 目的 |
|---|---|---|---|
| fixed | local / dense | `Fixed + Dense/Local` | 普通固定 MAS |
| fixed | topology-faithful global | `Fixed + TF-Global` | 验证协议本身 |
| SATA | local / dense | `SATA + Dense/Local` | 验证只学图但不执行是否足够 |
| SATA | topology-faithful global | `SAMAS` | 完整闭环 |

这张表最能支撑本文核心主张：**不是仅有 topology，也不是仅有 protocol，而是 topology selection + faithful protocol execution 的耦合。**

#### RQ3：状态感知是否必要？

建议补：

- `w/o state`：不输入当前 thought states；
- `task-only routing`：只依赖 query；
- `random sparse`：同样边预算随机路由；
- `w/o sparsity`；
- `w/o balance`。

#### RQ4：学到的 topology 是否可解释？

证据：

- edge heatmap；
- topology evolution；
- centrality；
- correct-vs-incorrect topology；
- pool discovery。

写作时要注意：

- `GSM8K/MATH/MMLU` 的结构化 analysis 更可靠；
- 4-agent pool agreement `33.3%` 不宜强解释；
- `MMLU` 可作为跨领域 agent pool 的重点解释对象。

---

### 4.6 Conclusion：回到“协作的信息流视角”

结论不要只重复模块名。建议写成：

> This work studies LLM-based multi-agent collaboration from a topology-centric perspective. Rather than treating collaboration as a fixed interaction script, SAMAS models it as a closed loop of state-aware topology activation, topology-faithful protocol execution, and feedback-guided structural optimization. This perspective suggests that effective MAS design should focus not only on what agents are instantiated, but also on which information-access channels are opened, how they are executed, and how they adapt from downstream outcomes.

Limitations 可写：

- matched baselines 和 core 2×2 ablation 仍需完善；
- 当前部分任务样本数较小；
- 单 seed；
- GraphTransformer 的 hard mask 是 prompt-level contract，不应宣称形式化安全隔离；
- `SAMAS` 当前不生成 agent composition，只做给定 agent set 上的 topology activation。

---

## 5. 与相关工作的差异化定位

### 5.1 与 fixed topology / debate protocol 的区别

固定拓扑方法依赖人工协议，例如 chain、star、tree、full graph、debate。它们的优点是简单、可解释；缺点是推理开始前就固定，不随 agent states 变化。

`SAMAS` 的区别：

> topology is activated at each reasoning round according to evolving thought states.

### 5.2 与 template pruning / edge optimization 的区别

如 `GPTSwarm`、`G-Designer` 等方法可学习图结构，但往往在模板或静态图上优化。

`SAMAS` 的区别：

> the topology is not a one-time optimized template, but a state-conditioned active circuit across reasoning rounds.

### 5.3 与 ARG-Designer / CARD 的区别

`ARG-Designer` 更像从零自动组队与生成协作图；`CARD` 根据外部环境条件生成 topology。

`SAMAS` 的区别：

> SAMAS does not generate the whole agent graph before interaction. It dynamically activates communication edges after agents produce current-round thoughts.

### 5.4 与 MPAS 的区别

`MPAS` 强调 message passing 以突破 sequential topology execution constraints。

`SAMAS` 的区别：

> MPAS focuses on how to execute communication over a given topology, while SAMAS focuses on learning which sparse topology should be active under the current reasoning state and ensuring that the chosen topology is faithfully executed.

---

## 6. 建议全文统一的术语

建议统一使用：

- `SAMAS`：整体框架；
- `SATA`：`State-Aware Topology Activation`；
- `communication topology`：通信拓扑；
- `active topology` / `active graph`：当前轮激活图；
- `active edge set`：当前轮激活边集合；
- `sparse communication circuit`：稀疏通信 circuit；
- `candidate edge space`：候选边空间；
- `topology-faithful global message propagation`：拓扑忠实全局消息传播；
- `hard information-access boundary`：硬信息访问边界；
- `active in-neighbor`：激活入邻居；
- `structural routing policy`：结构路由策略；
- `feedback-guided structural policy optimization`：反馈引导结构策略优化。

建议避免混用：

- `SAGF` 作为整体框架名；
- `Sparse Activation Topology Architecture` 作为论文中的正式 `SATA` 全称；
- `Global MoE Message Propagation`；
- `topology generation` 表示当前方法的具体技术动作；
- `communication protocol agreement` 作为最终术语。

---

## 7. 可直接替换到论文中的表述

### 7.1 Introduction 核心段落

```text
The central hypothesis of this work is that effective multi-agent collaboration requires not only specialized agents, but also state-aware and executable communication structures that evolve with the reasoning process. We therefore formulate LLM-based multi-agent collaboration as the joint problem of communication topology activation and topology-faithful protocol execution. The topology specifies which agents may access which intermediate thoughts, while the protocol determines how admissible information is aggregated, propagated, and refined across reasoning rounds.
```

### 7.2 Problem Formulation 开头

```text
We formulate LLM-based multi-agent collaboration as a state-aware sparse communication topology learning problem. Given role-specialized agents and a task query, the goal is to select, at each reasoning round, a sparse set of executable communication edges that controls how intermediate thoughts propagate and maximizes final task utility under a communication budget.
```

### 7.3 Method overview

```text
SAMAS implements this formulation through three coupled components. First, SATA scores candidate agent-to-agent channels using role and current thought-state representations, and activates a sparse communication circuit through Top-K Gumbel routing. Second, topology-faithful global message propagation executes the activated graph as a hard information-access boundary, ensuring that each agent aggregates only admissible messages from active in-neighbors. Third, feedback-guided structural policy optimization treats the sampled communication circuit as a discrete structural action and updates the router using downstream correctness feedback with sparsity and load-balancing regularization.
```

### 7.4 Contribution bullet

```text
We formulate LLM-based multi-agent collaboration as the joint design of state-aware communication topology and topology-faithful propagation protocol, where active edges define executable information-access channels rather than post-hoc graph descriptions.
```

### 7.5 谨慎实验表述

```text
The current results should be interpreted as evidence that the proposed topology-constrained collaboration framework can be trained and analyzed across heterogeneous tasks, rather than as a final superiority claim over all fixed or learned topology baselines. Matched baselines, core 2×2 ablations, and multi-seed evaluations remain necessary for stronger comparative conclusions.
```

---

## 8. 当前最需要补强的证据

如果要让“拓扑 + 协议联合设计”成为论文最核心创新，最应该补以下实验：

1. **核心 2×2 ablation**
   - fixed topology + local/dense propagation；
   - fixed topology + topology-faithful global propagation；
   - SATA topology + local/dense propagation；
   - SATA topology + topology-faithful global propagation。

2. **fixed-topology baselines**
   - `DirectAnswer`；
   - `Chain`；
   - `Star/Tree`；
   - `Complete Graph`；
   - `Random Sparse`。

3. **state-aware routing ablation**
   - `w/o state`；
   - `task-only routing`；
   - `random sparse same budget`。

4. **cost-matched comparison**
   - 不只报 `SAMAS` token cost；
   - 要和 full graph、chain、random sparse 比较。

5. **multi-seed**
   - 至少 `42/43/44`；
   - 报告 mean ± std。

6. **可视化主图**
   - Figure 1：现有 fixed protocol vs `SAMAS` active topology + faithful propagation；
   - Figure 2：GSM8K / MATH / MMLU / HumanEval topology heatmaps；
   - Figure 3：training dynamics + topology evolution。

---

## 9. 最终建议的论文主线

整篇论文可以围绕下面这条主线写：

> LLM-based MAS 的协作效果不应被理解为 agent 数量或对话轮数的简单函数，而应被理解为信息访问结构与传播协议的结果。现有方法虽然认识到 topology 重要，但往往在交互前固定拓扑，或者没有让拓扑真实约束消息传播。`SAMAS` 将协作建模为状态感知拓扑激活、拓扑忠实协议执行和反馈驱动结构优化的闭环，使通信图从静态配置转变为可执行、可学习、可解释的信息流控制机制。

对应英文主线：

> The effectiveness of LLM-based multi-agent systems should not be understood as a simple function of the number of agents or discussion rounds, but as a consequence of information-access structure and propagation protocol. Existing methods recognize the importance of topology, but often fix it before interaction or fail to enforce it during message propagation. SAMAS models collaboration as a closed loop of state-aware topology activation, topology-faithful protocol execution, and feedback-guided structural optimization, turning the communication graph from a static configuration into an executable, learnable, and interpretable mechanism for controlling information flow.

---

## 10. 最短可记版本

如果只保留一句话，建议记住这句：

> `SAMAS` 的核心创新不是“又设计了一个 MAS”，而是把 MAS 协作重新定义为一个可学习的信息流结构问题：每轮选择谁能读谁，通过拓扑忠实协议执行这种选择，并用最终任务反馈优化下一次选择。
