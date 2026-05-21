# 论文核心思路、问题定义与三点创新重构

本文档用于重新确定 paper 的主线：先定义全文应围绕的核心思想，再定义要解决的问题，最后重构三个创新点的小标题、写作重点和对应解决的问题。

---

## 1. 文章核心思路

### 1.1 一句话核心思想

本文的核心思想不是“生成一个新的多智能体系统”，也不是简单提出一个“动态图传播器”，而是：

> 将 LLM 多智能体协作重新建模为一个 **可学习的拓扑约束通信过程**：系统先在候选通信边空间中根据当前任务和 agent 推理状态动态激活稀疏通信拓扑，再通过拓扑忠实的传播协议把这些激活边真正执行为信息访问边界，最后利用最终答案反馈优化结构路由策略。

英文版本：

> We formulate LLM-based multi-agent collaboration as a learnable topology-constrained communication process, where sparse communication circuits are activated from a candidate edge space according to evolving agent states, executed through topology-faithful information-access constraints, and optimized from downstream task feedback.

### 1.2 全文应围绕的核心逻辑

全文应该始终围绕下面这条逻辑展开：

```text
给定 role-specialized agents
        ↓
构造 candidate communication edge space
        ↓
SATA 根据 query 和 current thought states 激活稀疏通信子图
        ↓
Topology-Faithful Propagation Protocol 执行访问、传递、聚合、更新和跨轮传播规则
        ↓
每个 agent 只接收 active in-neighbors 的信息，并基于聚合上下文继续自身推理
        ↓
Final decision agent 产生答案
        ↓
最终答案正确性反馈优化 SATA 的 structural routing policy
```

因此，文章主线不是：

> 设计一个新的 MAS workflow。

也不是：

> 用一个 global aggregator 让所有 agent 共享所有信息。

而是：

> 学习“当前状态下谁应该读取谁的信息”，并保证这个被选择的拓扑在传播阶段被严格执行。

### 1.3 需要反复强调的核心区分

全文应反复区分以下概念：

| 概念 | 含义 | 在本文中的作用 |
|---|---|---|
| `candidate edge space` | 所有可能通信边 | 给出最大可搜索通信空间 |
| `active topology` | 当前轮被激活的稀疏边集合 | 决定本轮实际通信结构 |
| `active in-neighbor` | 某个 receiver 当前可读取的 sender | 决定该 agent 的可访问信息 |
| `topology-faithful protocol` | 按 active topology 执行信息访问 | 保证 inactive edges 是真实屏蔽 |
| `global propagation` | 一次图级协调执行 | 不是 fully connected communication |
| `structural routing policy` | 选择哪些边被激活的策略 | 由最终任务反馈优化 |

最重要的一句话：

> Topology specifies access; protocol enforces access; feedback improves access selection.

中文：

> 拓扑定义谁能访问谁，协议保证访问约束被执行，反馈优化下一次应该选择哪些访问通道。

---

## 2. 文章要解决的问题

### 2.1 总问题定义

当前 LLM-based multi-agent systems 的关键问题不是“agent 不够多”，而是：

> 多智能体之间的信息流如何被动态选择、严格执行并从任务反馈中优化。

更形式化地说，给定任务 query \(x\)、agent 集合 \(\mathcal{A}=\{a_1,\ldots,a_N\}\)、候选通信边空间 \(\Omega\)，系统需要在每一轮 \(t\) 根据当前 agent thought states \(\mathbf{H}^{(t)}\) 选择一个稀疏激活边集合：

\[
\mathcal{E}^{(t)} \sim \pi_\theta(\cdot \mid x,\mathbf{H}^{(t)},\Omega),
\qquad
\mathcal{E}^{(t)}\subseteq\Omega.
\]

然后必须保证每个 agent \(a_i\) 的更新只能使用自身状态和当前 active in-neighbors：

\[
\mathcal{N}_i^{(t)}
=
\{a_j:(a_j\rightarrow a_i)\in\mathcal{E}^{(t)}\},
\]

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

最终，系统只能从最终答案正确性中得到 delayed feedback：

\[
\mathcal{R}(x,y)=\operatorname{Eval}(\hat{y},y),
\]

并用它来优化结构路由策略 \(\pi_\theta\)。

### 2.2 具体要解决的三个问题

全文可以把问题拆成三个递进子问题。

#### 问题一：如何根据当前推理状态选择通信边？

现有方法常见问题：

- topology 在交互前固定；
- chain、tree、star、fully connected 等结构不随当前 reasoning states 改变；
- template-based 方法依赖预设图；
- graph generation 方法可能生成完整拓扑，但不一定适合多轮状态变化。

本文要解决的是：

> 在给定候选通信边空间中，如何根据 query、agent roles 和当前 thought states 动态选择少量有效通信边。

#### 问题二：如何保证选出来的拓扑真的约束信息传播？

现有方法常见问题：

- topology 可能只是图结构描述或可视化结果；
- message propagation 仍可能退化为 all-to-all fusion；
- agent 可能读取不该读取的信息；
- active / inactive edges 没有成为真实的信息访问边界。

本文要解决的是：

> 如何把 active topology 执行为 topology-faithful communication protocol，使每个 agent 只能聚合 active in-neighbors 的信息。

#### 问题三：如何从最终答案反馈中优化离散通信结构？

现有方法常见问题：

- LLM agent 是黑盒，不能对 agent reasoning 普通反传；
- edge activation 是离散结构动作；
- 没有 edge-level supervision；
- 只有最终答案正确 / 错误的 delayed task feedback。

本文要解决的是：

> 如何用最终任务反馈优化 `SATA` 的 structural routing policy，让有用的通信 circuit 被鼓励，无效或昂贵的通信结构被抑制。

---

## 3. 三个创新点的重新定义

建议全文围绕三个创新点展开，每个创新点都对应一个明确问题。

---

## 创新点一：State-Aware Sparse Topology Activation

### 建议小标题

> **State-Aware Sparse Topology Activation over Candidate Communication Edges**

中文：

> **候选通信边空间上的状态感知稀疏拓扑激活**

### 对应解决的问题

解决问题一：

> 现有 MAS 通信拓扑多为固定、模板化或交互前确定，无法根据当前 query 和 agent thought states 动态调整通信结构。

### 核心思想

本文不从零生成完整 MAS，也不重新生成 agent 集合，而是在已有 role-specialized agents 上先构造一个最大候选通信边空间：

\[
\Omega_{\mathrm{agent}}
=
\{a_j\rightarrow a_i \mid a_j,a_i\in\mathcal{A}, j\neq i\}.
\]

然后 `SATA` 在每一轮根据当前状态选择少量边：

\[
\mathcal{E}^{(t)}\subseteq\Omega.
\]

也就是说，`SATA` 的技术定位是：

> active edge selector，而不是 complete graph generator。

### 写作重点

这一节要重点写清楚：

1. candidate edge space 是预先构造的；
2. 每条候选边代表一个 potential information-access channel；
3. `SATA` 根据 query、sender role、receiver role、sender thought、receiver thought 计算边 utility；
4. 通过 Top-K / sparse activation 得到当前轮 active topology；
5. 输出是 sparse communication circuit，不是 dense attention weights；
6. 激活边是 hard structure，后续传播必须遵守。

### 推荐公式

边 utility：

\[
 u_\theta^{(t)}(a_j\rightarrow a_i;x)
 =
 \Gamma_\theta(\mathbf{q}_x,\mathbf{z}_j,\mathbf{z}_i,\mathbf{h}_j^{(t)},\mathbf{h}_i^{(t)})
 +\beta_e+\lambda_s\phi(e)+\rho_i.
\]

边激活概率：

\[
 p_\theta(e\mid x,\mathbf{H}^{(t)})
 =
 \sigma(u_\theta^{(t)}(e;x)).
\]

稀疏激活：

\[
\mathcal{E}_{\mathrm{route}}^{(t)}
=
\operatorname{TopK}_{e\in\Omega_{\mathrm{r}}}
\left(u_\theta^{(t)}(e;x)+g_e;K\right).
\]

### 这一创新点要避免的误解

不要写成：

> SAMAS generates a communication graph.

更准确写成：

> SAMAS activates a sparse communication circuit over a fixed candidate edge space.

---

## 创新点二：Topology-Faithful Propagation Protocol

### 建议小标题

> **Topology-Faithful Propagation Protocol**

中文：

> **拓扑忠实传播协议**

如果希望在标题中直接展示机制，也可以写成：

> **Topology-Faithful Propagation Protocol: Access, Transmission, Aggregation, Update, and Propagation**

中文：

> **拓扑忠实传播协议：访问、传递、聚合、更新与传播**

### 对应解决的问题

解决问题二：

> 现有方法即使选择或生成了拓扑，也不一定保证信息传播严格遵守该拓扑，导致 topology 可能只是 descriptive artifact，而不是 executable communication protocol。

### 核心思想

`Topology-Faithful Propagation Protocol` 的关键不是只做 hard mask，也不是让所有 agent 互相通信，而是：

> 将 active topology 执行为一套完整传播规则：先由 active edges 确定每个 receiver 的 admissible information，再规定这些信息如何被传递、聚合，如何注入 receiver agent 的后续推理更新，以及更新后的 agent states 如何继续参与下一轮传播或最终 readout。

因此：

- `topology-faithful` 是协议属性，表示整个访问、传递、聚合、更新和跨轮传播过程都必须遵守当前 active topology；
- `propagation protocol` 是方法主体，表示它不只是访问权限，还包含信息如何流动、如何聚合、如何进入 agent state，以及更新后的 state 如何进入下一轮协作；
- active edge 定义可访问信息，inactive edge 是真实的信息屏蔽；
- 即使使用 graph-level aggregator，也不能让某个 agent 使用其 active in-neighbor 之外的信息。

### 写作重点

这一节要重点写清楚五个规则：

#### 1. Access Rule：当前拓扑决定谁能读谁

对于 receiver agent \(a_i\)：

\[
\mathcal{N}_i^{(t)}
=
\{a_j:(a_j\rightarrow a_i)\in\mathcal{E}^{(t)}\}.
\]

只有 \(\mathcal{N}_i^{(t)}\) 中的 agent thought 可以进入 \(a_i\) 的可访问信息集合：

\[
\mathcal{I}_i^{(t)}
=
\{\mathbf{h}_j^{(t)}:a_j\in\mathcal{N}_i^{(t)}\}.
\]

#### 2. Transmission Rule：被允许的信息如何形成 message

如果 \(a_j\in\mathcal{N}_i^{(t)}\)，则 sender \(a_j\) 的 thought 可以形成发往 receiver \(a_i\) 的 admissible message：

\[
\mathbf{m}_{j\rightarrow i}^{(t)}
=
\operatorname{Msg}_{j\rightarrow i}
\left(
    x,
    \mathbf{h}_j^{(t)},
    \mathbf{h}_i^{(t)}
\right),
\qquad
 a_j\in\mathcal{N}_i^{(t)}.
\]

如果 \(a_j\notin\mathcal{N}_i^{(t)}\)，则 \(\mathbf{h}_j^{(t)}\) 不能形成供 \(a_i\) 使用的 message。

#### 3. Aggregation Rule：只聚合 admissible messages

receiver \(a_i\) 只能聚合来自 active in-neighbors 的 messages：

\[
\mathcal{M}_i^{(t)}
=
\{\mathbf{m}_{j\rightarrow i}^{(t)}:a_j\in\mathcal{N}_i^{(t)}\}.
\]

聚合阶段得到 agent-specific aggregated context：

\[
\tilde{\mathbf{h}}_i^{(t)}
=
\operatorname{Agg}_\phi
\left(
    x,
    \mathbf{h}_i^{(t)},
    \mathcal{M}_i^{(t)}
\right).
\]

这里 \(\tilde{\mathbf{h}}_i^{(t)}\) 是：

- agent-specific aggregated context；
- propagated context；
- topology-faithful communication result；
- 后续 agent 自身推理的输入。

它不是最终 agent state，也不是 agent 参数更新。

#### 4. Update Rule：聚合上下文如何进入 agent 后续推理

`Update` 指单个 agent 如何把聚合上下文转化为自己的下一步 thought state。agent \(a_i\) 后续仍然自己推理：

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

因此，论文中不要说：

> aggregator updates the agent.

更准确写成：

> the propagation protocol produces an agent-specific topology-faithful aggregated context, which is then used by the agent for its own reasoning update.

#### 5. Propagation Rule：更新后的状态如何继续跨轮传播

`Propagation` 指更新后的 agent states 如何进入下一轮协作或最终 readout。完成 update 后，系统得到新的状态集合：

\[
\mathbf{H}^{(t+1)}
=
\{\mathbf{h}_i^{(t+1)}\}_{i=1}^{N}.
\]

这些状态会作为下一轮 topology activation 和 propagation 的输入：

\[
\mathcal{E}^{(t+1)}
\sim
\pi_\theta
\left(
    \cdot\mid x,\mathbf{H}^{(t+1)},\Omega
\right).
\]

因此，`Aggregation` 解决“如何整合当前 admissible messages”，`Update` 解决“agent 如何基于聚合上下文生成下一状态”，`Propagation` 解决“更新后的状态如何进入下一轮拓扑选择、消息传播或最终决策”。

#### 6. 空入邻居不等于完全孤立

如果：

\[
\mathcal{N}_i^{(t)}=\emptyset,
\]

则 \(a_i\) 当前轮不能读取任何外部 agent 的 thought。它是 input-isolated，但不一定完全 isolated，因为它可能仍有 outgoing edges，被其他 agent 读取。

推荐写法：

> An empty in-neighbor set means that the agent receives no external information in that round. It is input-isolated, but not necessarily isolated from the graph, since its own thought may still be available to other agents through outgoing active edges.

### 这一创新点要避免的误解

不要写成：

> The protocol only masks messages.

也不要写成：

> Global propagation allows all agents to share information.

更准确写成：

> The topology-faithful propagation protocol executes the active topology through access, transmission, aggregation, update, and propagation rules, so each agent-specific context and cross-round state flow remain constrained by the active topology.

---

## 创新点三：Feedback-Guided Structural Policy Optimization

### 建议小标题

> **Feedback-Guided Optimization of the Structural Routing Policy**

中文：

> **最终反馈引导的结构路由策略优化**

### 对应解决的问题

解决问题三：

> 通信边激活是离散结构动作，LLM agents 是黑盒推理器，没有 edge-level supervision，因此无法直接用常规反向传播优化通信结构。

### 核心思想

本文优化的不是 LLM 参数，不是 role prompts，也不是候选边空间本身，而是 `SATA` 的结构路由策略：

\[
\pi_\theta(\mathcal{E}_{\mathrm{route}}^{(t)}\mid x,\mathbf{H}^{(t)},\Omega_{\mathrm{r}}).
\]

每轮采样出的 active route set 是一个 discrete structural action。最终答案正确性作为 delayed reward 反过来更新这个结构策略。

### 写作重点

这一节要重点写清楚：

1. edge activation 是离散动作；
2. LLM agent 是黑盒，不能对内部 reasoning 反传；
3. 没有边级标签，只有最终答案反馈；
4. 用 policy-gradient / REINFORCE-style objective 给整组通信 circuit 分配信用；
5. 加入 sparsity regularization，避免退化成 full communication；
6. 加入 balance regularization，避免所有信息都路由到少数 agent。

### 推荐公式

最终任务反馈：

\[
\mathcal{R}(x,y)=\operatorname{Eval}(\hat{y},y).
\]

策略梯度目标：

\[
\mathcal{L}_{\mathrm{pg}}
=
-
\mathbb{E}_{(x,y)\sim\mathcal{D}}
\left[
\mathcal{R}(x,y)
\sum_{t=1}^{T}
\log \pi_\theta(\mathcal{E}_{\mathrm{route}}^{(t)}\mid x,\mathbf{H}^{(t)})
\right].
\]

稀疏正则：

\[
\mathcal{L}_{\mathrm{sparse}}
=
\sum_{e\in\Omega_{\mathrm{r}}}
 p_\theta(e\mid x,\mathbf{H}^{(t)})^2.
\]

平衡正则：

\[
\mathcal{L}_{\mathrm{balance}}
=
\operatorname{Var}_{a_i\in\mathcal{A}}(d_i^{(t)}).
\]

整体目标：

\[
\mathcal{L}
=
\mathcal{L}_{\mathrm{pg}}
+
\alpha_1\mathcal{L}_{\mathrm{sparse}}
+
\alpha_2\mathcal{L}_{\mathrm{balance}}.
\]

### 这一创新点要避免的误解

不要写成：

> feedback optimizes the graph.

更准确写成：

> feedback optimizes the structural routing policy that selects sparse active communication circuits.

---

## 4. 三个创新点之间的关系

三个创新点不是并列堆叠，而是一个闭环。

| 创新点 | 输入 | 输出 | 解决的问题 |
|---|---|---|---|
| State-Aware Sparse Topology Activation | query、agent roles、thought states、candidate edges | sparse active topology | 当前状态下谁应该和谁通信 |
| Topology-Faithful Propagation Protocol | active topology、agent thoughts | agent-specific aggregated contexts and propagated states | 选出来的拓扑如何通过访问、传递、聚合、更新和跨轮传播规则被真实执行 |
| Feedback-Guided Structural Policy Optimization | final-answer reward、sampled route sets | improved structural routing policy | 如何从最终反馈中学习更好的通信结构 |

三者关系可以概括为：

```text
SATA selects access channels.
Topology-faithful propagation protocol executes access, transmission, aggregation, update, and cross-round propagation.
Feedback-guided optimization improves access selection.
```

中文：

```text
SATA 选择信息访问通道；
拓扑忠实传播协议执行访问、传递、聚合、更新和跨轮传播；
反馈优化改进下一次访问通道选择。
```

---

## 5. 建议最终贡献表述

### 版本 A：三条贡献，适合 Introduction

1. **Problem Formulation**  
   We formulate LLM-based multi-agent collaboration as a topology-constrained communication problem, where candidate edges define potential information-access channels, active edges define executable communication constraints, and the collaboration protocol enforces admissible information flow.

2. **Method**  
   We propose `SAMAS`, a closed-loop communication framework that combines state-aware sparse topology activation, a topology-faithful propagation protocol, and feedback-guided structural routing optimization.

3. **Evidence and Analysis**  
   We evaluate `SAMAS` across reasoning, knowledge, and code-generation benchmarks and analyze learned communication structures through sparsity, topology evolution, routing confidence, and correct-vs-incorrect comparisons.

### 版本 B：更强调三个技术模块

1. We introduce `SATA`, a state-aware topology activation mechanism that selects sparse round-level communication circuits from a candidate edge space according to query-conditioned agent states.

2. We develop a topology-faithful propagation protocol that executes each active graph through access, transmission, aggregation, update, and cross-round propagation rules, ensuring that graph-level coordination does not collapse into fully connected communication.

3. We optimize the structural routing policy from delayed final-answer feedback with sparsity and load-balancing regularization, enabling communication structures to improve without edge-level supervision or LLM parameter updates.

### 版本 C：更强调 reviewer 能看懂的问题-方法对应

1. To address state-insensitive communication design, we activate sparse communication circuits conditioned on evolving agent thought states.

2. To prevent topology from becoming a post-hoc artifact, we execute active edges as a topology-faithful propagation protocol that controls admissible access, message transmission, aggregation, agent update, and cross-round state propagation.

3. To learn discrete communication structures without edge-level labels, we optimize the structural routing policy using delayed task-level correctness feedback.

---

## 6. 推荐章节小标题重构

### Abstract

不用小标题，但必须包含三件事：

- state-aware sparse topology activation；
- topology-faithful propagation protocol；
- feedback-guided structural routing optimization。

### Introduction

贡献前的叙事可以围绕三个 bottlenecks：

1. `State-insensitive topology design`；
2. `Topology-agnostic message propagation`；
3. `Delayed-feedback structural optimization`。

### Problem Formulation

建议小标题：

```text
3.1 Candidate Communication Space
3.2 Topology-Constrained Collaboration Protocol
3.3 Feedback-Guided Structure Optimization Problem
```

比当前小标题更直接地服务主线。

### Method

建议小标题：

```text
4.1 State-Aware Sparse Topology Activation
4.2 Topology-Faithful Propagation Protocol
4.3 Feedback-Guided Structural Routing Optimization
```

其中 `4.2` 如果想更强调机制，也可以写成：

```text
4.2 Topology-Faithful Propagation Protocol: Access, Transmission, Aggregation, Update, and Propagation
```

这个标题能更直接说明该模块不只是 hard mask，而是完整传播协议。

### Experiments

建议小标题：

```text
5.1 Experimental Setup
5.2 Main Results
5.3 Ablation: Topology Activation, Protocol Fidelity, and Feedback Optimization
5.4 Cost-Effectiveness of Sparse Communication
5.5 Topology Diagnostics and Routing Analysis
5.6 Robustness and Scalability
```

### Appendix

建议小标题：

```text
A.1 Candidate Edge Construction
A.2 GraphTransformer Prompt Contract and In-Neighbor Masks
A.3 Hyperparameters and Agent Roles
A.4 Additional Topology Diagnostics
A.5 Cost Accounting
```

---

## 7. 全文写作时必须统一的表述

### 7.1 不建议使用

- `topology generation`，除非是在描述 prior work；
- `global propagation` 单独出现而不解释；
- `aggregator updates agents`；
- `feedback optimizes the graph`；
- `empty in-neighbor means isolated agent`；
- `communication protocol agreement`；
- `unconstrained global message propagation`。

### 7.2 推荐使用

- `state-aware topology activation`；
- `sparse active communication circuit`；
- `candidate communication edge space`；
- `topology-faithful propagation protocol`；
- `hard in-neighbor whitelist`；
- `agent-specific aggregated context`；
- `input-isolated agent`；
- `structural routing policy`；
- `delayed task-level feedback`。

---

## 8. 最终写作锚点

全文最应该反复回到这句话：

> `SAMAS` learns which communication channels should be opened, executes only those channels as hard information-access constraints, and improves this structural routing policy from final task feedback.

中文：

> `SAMAS` 学习当前应该打开哪些通信通道，只按照这些通道执行硬信息访问约束，并利用最终任务反馈持续优化这个结构路由策略。

这句话可以作为：

- Introduction 最后一段的收束；
- Method 开头的总览；
- Conclusion 的核心总结；
- rebuttal / reviewer response 时解释贡献的标准答案。
