# MAS 拓扑、候选边、稀疏子图与通信协议讨论记录

本文档记录本轮围绕论文核心创新点的连续讨论，重点梳理以下问题：

1. 是否可以将 MAS 协作重新理解为“拓扑结构生成 + 通信协议约定”；
2. `候选通信边` 与 `稀疏通信子图` 的区别；
3. 候选通信边最初如何得到；
4. 本文中 `通信协议` 的真实含义与形式化定义；
5. `Feedback-Guided Structural Policy Optimization` 优化的对象；
6. 当前 active graph 是否会激活所有 agent / agent pair；
7. 没有参与外部交流的 agent 当前轮 state 是否更新；
8. 论文写作中应采用的更准确表述。

---

## 1. 从核心创新点开始：MAS 协作的新范式

最初的问题是：

> 能否把这篇文章的最核心创新点理解为：将 MAS 协作定义为拓扑结构生成和通信协议约定的新范式？

总体判断是：**这个方向是合理的，但需要更精确地表述。**

原因在于，当前方法 `SAMAS` 的确不是简单增加 agent 数量，也不是固定 chain、tree、debate 或 fully-connected communication，而是围绕以下三个问题重新定义 MAS 协作：

1. **谁应该和谁通信？**  
   由 `SATA` / `State-Aware Topology Activation` 根据当前 query、agent role 和 thought states 选择通信边。

2. **选出来的边是否真的约束信息传播？**  
   由 `Topology-Faithful Global Message Propagation` 保证 agent 只能读取 active in-neighbors 的信息。

3. **通信结构如何从任务反馈中改进？**  
   由 `Feedback-Guided Structural Policy Optimization` 使用最终答案正确性来优化结构路由策略。

因此，这篇文章最稳妥的核心命题不是：

> MAS 协作 = 拓扑结构生成 + 通信协议约定。

而是：

> MAS 协作 = 状态感知通信拓扑选择 + 拓扑忠实传播协议执行 + 反馈驱动结构优化。

推荐中文主张：

> 本文将 LLM 多智能体协作建模为“状态感知通信拓扑选择”和“拓扑忠实传播协议执行”的闭环问题：系统在每轮根据 agent 当前推理状态激活稀疏通信子图，并通过硬信息访问边界保证消息传播严格遵守该拓扑，最终用任务正确性反馈优化通信结构。

推荐英文主张：

> We formulate LLM-based multi-agent collaboration as a joint problem of state-aware communication topology activation and topology-faithful protocol execution. Rather than fixing a communication graph before interaction, SAMAS activates sparse communication circuits over a fixed candidate edge space according to agents' evolving thought states, executes message propagation under hard topology constraints, and refines the structural routing policy from downstream correctness feedback.

---

## 2. 为什么不建议直接说“拓扑结构生成”

“拓扑结构生成”这个说法在宏观叙事上可以理解，但作为技术描述会有一点过度。

因为当前 `SAMAS` 并不是从零生成完整 MAS：

- 不生成 agent 数量；
- 不生成 agent 角色；
- 不从零生成完整图结构；
- 不像某些 graph-generation 方法一样直接生成完整拓扑。

当前方法的真实技术对象是：

\[
\mathcal{E}^{(t)} \sim \pi_\theta(\cdot \mid x, \mathbf{H}^{(t)}, \Omega),
\qquad
\mathcal{E}^{(t)} \subseteq \Omega.
\]

也就是说：

- agent 集合 \(\mathcal{A}\) 已经给定；
- 候选边空间 \(\Omega\) 已经构造；
- `SATA` 学习的是在第 \(t\) 轮激活哪些边；
- 输出是一个 round-level sparse active subgraph。

因此更准确的说法是：

- `state-aware topology activation`；
- `round-level sparse topology selection`；
- `sparse communication circuit activation`；
- `active subgraph selection over a candidate edge space`；
- `learnable structural routing policy`。

推荐中文表述：

> `SAMAS` 并不是从零生成完整 MAS，而是在给定 role-specialized agents 和候选通信边空间上，按当前 reasoning states 动态激活稀疏通信子图。

推荐英文表述：

> SAMAS does not generate a complete MAS from scratch. Instead, it performs round-level sparse topology activation over a fixed set of role-specialized agents and candidate communication edges.

---

## 3. 候选通信边与稀疏通信子图的区别

后续讨论中，我们进一步区分了两个容易混淆的概念：

- `候选通信边`；
- `稀疏通信子图`。

一句话区别：

> 候选通信边是“可能被打开的通信通道”；稀疏通信子图是“在某一轮真正被打开并执行的少量通信通道集合”。

| 概念 | 记号 | 含义 | 状态 |
|---|---|---|---|
| 候选通信边 | \(e=(a_j \rightarrow a_i)\in\Omega\) | agent \(a_j\) 到 agent \(a_i\) 的潜在信息访问通道 | 预先定义，可能被激活 |
| 候选边空间 | \(\Omega\subseteq\mathcal{A}\times\mathcal{A}\) | 所有允许考虑的潜在通信边集合 | 方法搜索/选择的空间 |
| 激活边集合 | \(\mathcal{E}^{(t)}\subseteq\Omega\) | 第 \(t\) 轮真正打开的边 | 动态选择 |
| 稀疏通信子图 | \(\mathcal{G}^{(t)}=(\mathcal{A},\mathcal{E}^{(t)})\) | 由所有 agent 和当前激活边组成的执行图 | 当前轮实际通信结构 |

### 3.1 候选通信边是什么

候选通信边表示系统允许考虑的一条潜在信息访问通道。

例如：

\[
a_2 \rightarrow a_5
\]

表示如果这条边被激活，那么 receiver agent \(a_5\) 可以读取 sender agent \(a_2\) 的 thought state。

如果这条边没有被激活，那么 \(a_5\) 不能在当前轮使用 \(a_2\) 的中间推理。

### 3.2 稀疏通信子图是什么

稀疏通信子图不是单条边，而是某一轮被激活的一组边。

例如：

\[
\mathcal{E}^{(t)}=
\{a_2\rightarrow a_5,\ a_3\rightarrow a_1,\ a_4\rightarrow a_d\}.
\]

这些边和 agent 集合一起形成当前轮的 active graph：

\[
\mathcal{G}^{(t)}=(\mathcal{A},\mathcal{E}^{(t)}).
\]

因此：

> 候选通信边是搜索空间中的基本单位；稀疏通信子图是当前轮从这些候选边中选出的可执行拓扑。

推荐英文表述：

> Candidate communication edges define the potential information-access channels among agents, while the sparse communication subgraph denotes the small subset of edges activated at a specific reasoning round. The former specifies the structural search space, whereas the latter is the executable communication topology used for topology-faithful message propagation.

---

## 4. 候选通信边最初是怎么得到的

候选通信边不是由 `SATA` 学出来的，也不是运行中临时生成的。

在当前实现中，它们是在系统初始化阶段根据已选定的 agent 集合枚举得到的。

流程如下：

1. 先确定一组 role-specialized agents：

\[
\mathcal{A}=\{a_1,\ldots,a_N\}.
\]

2. 枚举 agent 之间所有可能的非自环有向通信关系：

\[
\Omega_{\text{agent}}
=
\{a_j\rightarrow a_i \mid a_j,a_i\in\mathcal{A},\ j\neq i\}.
\]

3. 加入 final decision / readout 相关边，使最终决策节点可以读取 agent 输出。

4. 这些边共同构成候选边空间：

\[
\Omega.
\]

5. `SATA` 后续做的是从 \(\Omega\) 中选择少量边：

\[
\mathcal{E}^{(t)}\subseteq\Omega.
\]

代码层面，对应逻辑在 `mpma/system/system.py` 的 `organize()` 中：

```python
potential_connections = []
for agent_in_id in self.agents:
    for agent_out_id in self.agents:
        if agent_out_id == agent_in_id:
            continue
        else:
            potential_connections.append((agent_in_id, agent_out_id))

for agent_id in self.agents:
    potential_connections.append((self.decision_agent.id, agent_id))
```

因此可以理解为：

> 候选通信边来自一个“最大可通信空间”：给定 agent 集合后，系统默认任意两个不同 agent 之间都可能存在信息访问通道，因此先构造一个近似 fully-connected directed candidate edge space；之后 `SATA` 再根据 query、agent role 和当前 thought states 从中激活稀疏子图。

推荐论文表述：

> Given a set of role-specialized agents, we construct a directed candidate edge space by enumerating all non-self agent-to-agent communication channels, together with readout edges to the final decision agent. This candidate space defines the maximum admissible communication structure, from which `SATA` activates a sparse round-level subgraph conditioned on the current reasoning states.

中文表述：

> 在系统初始化阶段，我们根据预定义的角色智能体集合构造候选通信边空间。具体而言，候选边由所有非自环的有向 agent-to-agent 通信通道组成，并额外保留通向最终决策节点的 readout 边。该候选边空间表示系统允许考虑的最大通信范围，而 `SATA` 的作用是在每一轮推理中从该空间中选择少量边形成稀疏可执行通信子图。

### 4.1 需要注意：代码存储方向与论文语义方向

代码里的 `potential_connections` / `edgelist` 存储方向更像是：

> `receiver -> accessible sender`

因为在聚合时，代码逻辑是：

```python
for agent_id, agent in self.agents.items():
    received_messages = []
    for neighbor_id in edgelist[agent_id]:
        received_messages.extend(messages[neighbor_id])
```

也就是说，`edgelist[agent_id]` 中存的是当前 agent 可以读取哪些 neighbor 的消息。

但论文里建议统一采用更直观的信息流方向：

\[
a_j \rightarrow a_i
\]

表示 sender \(a_j\) 的信息可以流向 receiver \(a_i\)。

写论文时可以不暴露代码存储细节，而统一使用：

> An edge \(a_j\rightarrow a_i\) denotes that receiver \(a_i\) may condition on sender \(a_j\)'s thought when the edge is active.

---

## 5. 本文中“通信协议”的含义

接着讨论了“通信协议”到底是什么意思。

这里需要特别强调：

> 本文中的通信协议不是普通意义上的聊天脚本，也不是 agent 之间人为约定的对话顺序。

它不是：

- 谁先发言、谁后发言；
- 固定几轮 debate；
- chain/tree/star 这种手写 workflow；
- 自然语言层面的协作说明。

在本文中，communication protocol 更准确地指：

> 给定当前激活通信拓扑后，系统如何严格按照这张拓扑控制信息访问、消息聚合和状态更新。

换句话说：

- **通信拓扑**回答：当前谁可以向谁传递信息？
- **通信协议**回答：这些被允许的信息如何被读取、聚合，并用于更新 agent 的 thought state？

因此，本文中的协议本质上是：

> active topology 的可执行语义。

或者更简洁地说：

> 通信协议 = active topology 的执行规则。它规定在每一轮中，哪些 thought 是 admissible information，以及这些信息如何被聚合进 receiver agent 的状态更新。

---

## 6. 通信协议的形式化定义

可以将通信协议定义为一个从当前状态和当前 active graph 到下一轮状态的映射：

\[
\Pi: (x,\mathbf{H}^{(t)},\mathcal{G}^{(t)}) \rightarrow \mathbf{H}^{(t+1)}.
\]

其中：

\[
\mathcal{G}^{(t)}=(\mathcal{A},\mathcal{E}^{(t)}),
\]

\[
\mathcal{N}_i^{(t)}=
\{a_j\mid (a_j\rightarrow a_i)\in\mathcal{E}^{(t)}\}.
\]

这里 \(\mathcal{N}_i^{(t)}\) 是 receiver agent \(a_i\) 在第 \(t\) 轮的 active in-neighbors。

每个 agent 的状态更新可以写成：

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

这一定义表达的核心约束是：

> 对于每个 receiver agent \(a_i\)，它下一轮的状态只能依赖任务 \(x\)、自己的当前状态 \(\mathbf{h}_i^{(t)}\)，以及当前激活入邻居 \(\mathcal{N}_i^{(t)}\) 的状态。没有被激活的边，对应的信息不能进入它的更新上下文。

---

## 7. 协议执行的四个规则

可以将本文的通信协议拆成四个可解释规则。

### 7.1 访问规则：Access Rule

只有 active edge 对应的 sender thought 可以被 receiver 读取。

如果：

\[
(a_j\rightarrow a_i)\in\mathcal{E}^{(t)},
\]

那么 \(a_i\) 可以读取 \(a_j\) 的 thought。

如果：

\[
(a_j\rightarrow a_i)\notin\mathcal{E}^{(t)},
\]

那么 \(a_i\) 不能读取 \(a_j\) 的 thought。

这就是所谓的：

> hard information-access boundary。

### 7.2 消息规则：Message Rule

每条 admissible edge 会产生一条从 sender 到 receiver 的消息：

\[
\mathbf{m}_{j\rightarrow i}^{(t)}
=
\operatorname{Msg}_{j\rightarrow i}
\big(x,\mathbf{h}_j^{(t)},\mathbf{h}_i^{(t)}\big),
\qquad
a_j\in\mathcal{N}_i^{(t)}.
\]

### 7.3 聚合规则：Aggregation Rule

receiver \(a_i\) 只能聚合来自 active in-neighbors 的消息：

\[
\mathcal{M}_i^{(t)}
=
\{\mathbf{m}_{j\rightarrow i}^{(t)}\mid a_j\in\mathcal{N}_i^{(t)}\}.
\]

然后得到 topology-constrained collaborative context：

\[
\mathbf{a}_i^{(t)}
=
\operatorname{Agg}
\big(x,\mathbf{h}_i^{(t)},\mathcal{M}_i^{(t)};\mathcal{G}^{(t)}\big).
\]

### 7.4 更新规则：Propagation Rule

最后，agent 用聚合后的上下文更新自己的 reasoning state：

\[
\mathbf{h}_i^{(t+1)}
=
\operatorname{Prop}
\big(x,\mathbf{h}_i^{(t)},\mathbf{a}_i^{(t)}\big).
\]

---

## 8. 通信协议与拓扑之间的关系

二者的关系可以概括为：

> topology specifies access; protocol enforces access.

即：

- topology 定义哪些边存在；
- active topology 定义当前哪些边被打开；
- protocol 定义这些打开的边如何被执行；
- topology-faithful propagation 保证没有打开的边不能偷偷传信息。

因此，本文真正的创新点不是单独“学一个图”，也不是单独“设计一个传播过程”，而是二者的耦合：

> topology selection + topology-faithful protocol execution。

如果只选择拓扑但传播时仍然 dense fusion，那么 topology 只是 visualization，不是真正的通信结构。

如果只设计传播协议但 topology 是固定的，那么系统缺少 state adaptiveness。

`SAMAS` 的价值在于：

1. 每轮根据状态选择 sparse active topology；
2. 执行时严格遵守该 topology；
3. 用最终任务反馈优化拓扑选择策略。

---

## 9. 推荐写法：Problem Formulation

可以在 `Problem Formulation` 中这样组织：

### 9.1 MAS Communication Topology

先定义：

- agent 集合 \(\mathcal{A}\)；
- thought state \(\mathbf{h}_i^{(t)}\)；
- candidate edge space \(\Omega\)；
- edge \(a_j\rightarrow a_i\) 是 information-access channel。

推荐句：

> The potential communication structure is represented by a directed candidate edge space \(\Omega\subseteq\mathcal{A}\times\mathcal{A}\). An edge \(e=(a_j\rightarrow a_i)\in\Omega\) denotes an information-access channel from sender \(a_j\) to receiver \(a_i\): when activated, \(a_i\) may condition on the thought of \(a_j\); when inactive, that thought is excluded from \(a_i\)'s update context.

### 9.2 MAS Collaboration Protocol

然后定义 active graph 和 protocol：

> Given an active edge set \(\mathcal{E}^{(t)}\subseteq\Omega\), the active graph \(\mathcal{G}^{(t)}=(\mathcal{A},\mathcal{E}^{(t)})\) determines each agent's admissible information set. For receiver \(a_i\), its active predecessors are \(\mathcal{N}_i^{(t)}=\{a_j:(a_j\rightarrow a_i)\in\mathcal{E}^{(t)}\}\). The collaboration protocol updates \(a_i\)'s state only from its own state and the thoughts of \(\mathcal{N}_i^{(t)}\), making inactive edges real information barriers rather than visualization artifacts.

### 9.3 MAS Structure Optimization

最后写结构优化目标：

\[
\mathcal{E}^{(t)} \sim \pi_\theta(\cdot \mid x,\mathbf{H}^{(t)},\Omega),
\qquad
\mathcal{E}^{(t)}\subseteq\Omega.
\]

并强调：

> The remaining problem is to learn which sparse active subgraph should be executed at each reasoning round under a communication budget and delayed final-answer feedback.

---

## 10. 推荐写法：Method Section

方法部分可以围绕三个模块写。

### 10.1 State-Aware Topology Activation

强调：

- 输入：query、agent role、current thought states、candidate edge space；
- 输出：round-level sparse communication circuit；
- 不是完整图生成器，而是 active edge selector。

推荐句：

> SATA turns a dense candidate communication space into a round-level sparse communication circuit.

### 10.2 Topology-Faithful Global Message Propagation

强调：

- global 不等于 fully connected；
- global 表示图级协调处理；
- faithful 表示每个 agent 更新只能使用 active in-neighbors；
- 这是让 topology 从“图”变成“协议”的关键。

推荐句：

> Global propagation provides graph-level coordination, while topology-faithful masking ensures that each state update remains constrained by the selected active in-neighbors.

### 10.3 Feedback-Guided Structural Policy Optimization

强调：

- edge activation 是离散结构动作；
- LLM agent 是黑盒，不能普通反传；
- 最终答案正确性是 delayed feedback；
- 用 policy-gradient / regularized objective 优化 router。

---

## 11. 推荐 contribution 表述

### 版本 A：三条贡献

1. **Formulation**  
   We formulate LLM-based multi-agent collaboration as a topology-constrained communication problem, where active edges define executable information-access channels and collaboration protocols determine how admissible information propagates across rounds.

2. **Method**  
   We propose `SAMAS`, a state-aware communication framework that activates sparse round-level communication circuits via `SATA` and executes them through topology-faithful global message propagation.

3. **Optimization and Evidence**  
   We optimize the discrete structural routing policy from downstream correctness feedback with sparsity and load-balancing regularization, and provide empirical and topology-analysis evidence across reasoning, knowledge, and code-generation benchmarks.

### 版本 B：四条贡献

1. We identify state-insensitive topology design and topology-agnostic propagation as two coupled bottlenecks in LLM-based MAS collaboration.
2. We formulate MAS collaboration as the joint problem of state-aware topology activation and topology-faithful protocol execution.
3. We propose `SAMAS`, which combines `SATA`, topology-faithful global propagation, and feedback-guided structural policy optimization into a closed loop.
4. We evaluate `SAMAS` across heterogeneous benchmarks and analyze learned communication structures through topology evolution, edge heatmaps, centrality, and expert-pool diagnostics, while clearly scoping current evidence and remaining ablation needs.

---

## 12. 术语建议

建议统一使用：

- `communication topology`：通信拓扑；
- `candidate edge space`：候选边空间；
- `candidate communication edge`：候选通信边；
- `active edge set`：激活边集合；
- `active graph` / `active topology`：当前轮激活图 / 激活拓扑；
- `sparse communication subgraph`：稀疏通信子图；
- `sparse communication circuit`：稀疏通信 circuit；
- `active in-neighbor`：激活入邻居；
- `admissible information`：可被协议允许访问信息；
- `hard information-access boundary`：硬信息访问边界；
- `topology-faithful global message propagation`：拓扑忠实全局消息传播；
- `executable communication protocol`：可执行通信协议。

建议避免混用：

- 用 `topology generation` 描述当前方法的具体技术动作；
- 用 `communication protocol agreement` 作为最终术语；
- 把 `global propagation` 写成全连接传播；
- 把 learned topology 写成仅用于可视化的图。

---

## 13. 补充讨论：`Feedback-Guided Structural Policy Optimization` 优化的是什么

本轮进一步讨论了：

> `Feedback-Guided Structural Policy Optimization` 优化的是什么？

最简洁的回答是：

> 它优化的是 `SATA` 的结构路由策略 \(\pi_\theta\)，也就是“在当前 query 和 agent thought states 下，哪些候选通信边应该被激活”的策略。

它**不是**优化：

- LLM 本身参数；
- agent role prompt；
- 候选边空间 \(\Omega\) 本身；
- 某一条边的人工标签；
- final decision agent 的回答规则。

它优化的是：

\[
\pi_\theta(\mathcal{E}_{\mathrm{route}}^{(t)}\mid x,\mathbf{H}^{(t)}),
\]

即从候选通信边空间中采样或选择稀疏激活边集合的概率策略。

### 13.1 优化哪些边更应该被激活

每条候选边 \(e\in\Omega_r\) 都有一个激活概率：

\[
p_\theta(e\mid x,\mathbf{H}^{(t)}).
\]

如果某一轮激活出来的 communication circuit 最后让系统答对了，那么这些被采样的结构决策会获得正反馈；如果某些 routes 经常导致错误，它们的激活概率会被压低。

因此，它学习的是：

> 在什么 query、什么 agent 状态下，哪条候选通信边更有用。

### 13.2 优化整个稀疏通信子图，而不是单条边标签

训练时没有“这条边是好边/坏边”的 edge-level supervision。

系统只有最终任务反馈：

\[
\mathcal{R}(x,y)=\operatorname{Eval}(\hat{y},y),
\]

例如 exact-match 正确为 1，错误为 0。

所以优化信号是 delayed task-level feedback：

> 最终答案正确性反过来给整组 sampled route set 分配信用。

对应的策略梯度目标可以写成：

\[
\mathcal{L}_{\mathrm{pg}}
= -\mathbb{E}_{(x,y)\sim\mathcal{D}}
\left[
\mathcal{R}(x,y)
\sum_{t=1}^{T}
\log \pi_\theta(\mathcal{E}_{\mathrm{route}}^{(t)}\mid x,\mathbf{H}^{(t)})
\right].
\]

直观含义是：

> 能产生正确答案的通信 circuit 被鼓励；反复产生错误结果的 route pattern 被抑制。

### 13.3 同时优化稀疏性和平衡性

除了让答案正确，该优化还希望通信结构高效稳定，避免退化成：

- 所有边都打开；
- 通信成本过高；
- 所有信息都路由到少数 agent；
- 某些 agent 长期不被使用。

因此加入两个正则项：

\[
\mathcal{L}_{\mathrm{sparse}}
=\sum_{e\in\Omega_r}p_\theta(e\mid x,\mathbf{H}^{(t)})^2,
\]

用于鼓励稀疏通信；以及：

\[
\mathcal{L}_{\mathrm{balance}}
=\operatorname{Var}_{a_i\in\mathcal{A}}(d_i^{(t)}),
\]

用于避免 incoming load 过度集中。

整体目标是：

\[
\mathcal{L}
=
\mathcal{L}_{\mathrm{pg}}
+
\alpha_1\mathcal{L}_{\mathrm{sparse}}
+
\alpha_2\mathcal{L}_{\mathrm{balance}}.
\]

### 13.4 推荐论文表述

推荐中文表述：

> `Feedback-Guided Structural Policy Optimization` 优化的是 `SATA` 的结构路由策略，而不是 LLM 参数或候选边空间本身。该策略为候选通信边分配状态条件化的激活概率，并采样稀疏通信 circuit。由于没有边级监督，系统使用最终答案正确性作为 delayed task-level feedback，通过 policy-gradient 更新路由策略，同时加入 sparsity 和 load-balancing regularization，以获得高效、稳定且避免坍缩的通信结构。

推荐英文表述：

> Feedback-Guided Structural Policy Optimization optimizes the structural routing policy of `SATA`, which assigns state-conditioned activation probabilities to candidate communication edges and samples sparse communication circuits. Since no edge-level supervision is available, the policy is updated from delayed task-level correctness feedback, with sparsity and load-balancing regularization to encourage efficient and stable communication structures.

---

## 14. 补充讨论：active graph 是否会激活所有 agent

后续进一步讨论了一个细节：

> 当前 active graph 可能不会激活所有的 agent，对吗？

更准确的回答是：

> 当前 active graph 通常保留所有 agent 作为节点，但只激活其中一小部分通信边。因此，它不会激活所有 agent pair 之间的通信关系；某些 agent 在某一轮可能没有 active in-neighbors 或 active out-neighbors。

形式上：

\[
\mathcal{G}^{(t)}=(\mathcal{A},\mathcal{E}^{(t)}),
\qquad
\mathcal{E}^{(t)}\subseteq\Omega.
\]

其中：

- \(\mathcal{A}\)：完整 agent 集合，通常所有 agent 都仍然作为节点存在；
- \(\mathcal{E}^{(t)}\)：当前轮真正激活的边集合，是候选边空间 \(\Omega\) 的稀疏子集；
- 因为 \(\mathcal{E}^{(t)}\) 是稀疏的，所以不是所有 agent pair 都会发生信息交换。

因此，应该区分两个概念：

1. **agent 是否仍在系统中**  
   通常所有 agent 仍然属于当前 active graph 的节点集合。

2. **agent 是否参与当前轮外部通信**  
   如果某个 agent 没有 active incoming / outgoing edges，它在当前轮就没有实际的跨 agent 信息交换。

推荐论文表述：

> At each round, the active graph retains the full set of agents as nodes but activates only a sparse subset of candidate communication edges. Consequently, not every pair of agents communicates, and some agents may receive no external messages in a particular round.

中文表述：

> 每一轮 active graph 保留完整 agent 集合作为节点，但只激活候选通信边中的稀疏子集。因此，并非所有 agent pair 都会发生通信，部分 agent 在某一轮可能没有接收来自其他 agent 的外部消息。

---

## 15. 补充讨论：没有参与外部交流的 agent 是否更新 state

接着讨论了另一个关键细节：

> 如果某个 agent 当前轮没有参与实际的信息交换，它自己的 state 会更新吗？

答案是：**会更新，但只能基于任务和自身状态更新；不能使用其他 agent 的信息。**

如果某个 agent 当前轮没有 active in-neighbor：

\[
\mathcal{N}_i^{(t)}=\emptyset,
\]

那么它的状态更新可以写成：

\[
\mathbf{h}_i^{(t+1)}
=
\Phi_i
\left(
    x,
    \mathbf{h}_i^{(t)},
    \emptyset
\right).
\]

这表示：

- 该 agent 没有接收任何其他 agent 的 thought；
- inactive edges 对它来说是真实的信息屏蔽；
- 但它仍然可以根据任务 \(x\) 和自己的已有推理状态 \(\mathbf{h}_i^{(t)}\) 进行 self-update / self-refinement；
- 它不是被系统删除，也不是完全停止运行。

所以更准确的说法是：

> 当前轮没有 active in-neighbor 的 agent 不参与外部信息交换，但它仍然可以进行自我状态更新；它的更新是 self-conditioned，而不是 neighbor-conditioned。

推荐论文表述：

> Agents without active in-neighbors are not removed from the system. They remain in the active graph as nodes and may update their states using the task query and their own previous thoughts, but they receive no external messages from other agents in that round.

中文表述：

> 没有激活入邻居的 agent 并不会从系统中删除。它仍然作为节点保留在当前 active graph 中，并可以基于任务和自身已有推理状态进行更新；但在该轮中，它不会接收任何来自其他 agent 的外部消息。

### 15.1 与更严格定义的区别

还有一种更严格的协议定义是：

\[
\mathcal{N}_i^{(t)}=\emptyset
\Rightarrow
\mathbf{h}_i^{(t+1)}=\mathbf{h}_i^{(t)}.
\]

这表示如果没有外部邻居，agent state 完全保持不变。

但这与当前代码和论文主叙事不完全一致。当前更自然、更贴近实现的设定是：

> 无外部通信，但允许自我推理更新。

---

## 16. 补充讨论：`Topology-Faithful Global Message Propagation` 如何执行

本轮进一步讨论了：

> 我的 `Topology-Faithful Global Message Propagation` 是怎么做的？是如何基于当前拓扑聚合信息的？

最简洁的回答是：

> 它不是把当前拓扑当成可视化结果，而是把当前拓扑转化为每个 agent 的硬信息访问边界；`global` 表示一次图级协调聚合，`topology-faithful` 表示每个 agent 的更新只能使用当前 active topology 允许它读取的 active in-neighbors。

### 16.1 当前轮拓扑先由 `SATA` 产生

在每一轮 reasoning round 中，系统先让所有 agent 生成当前 thought states，然后根据 query 和这些 agent states 产生当前轮的 active edge set：

\[
\mathcal{E}^{(t)} \sim \pi_\theta(\cdot \mid x, \mathbf{H}^{(t)}, \Omega).
\]

实现上，如果使用 state-adaptive `SATA`，`System.arun()` 会在每轮调用 `connection_dist.realize(...)` 或 `connection_dist.realize_deterministic(...)`，得到 `round_edgelist`，随后把这个 `round_edgelist` 传给 `aggregate(...)`。

因此，message propagation 不是基于静态全连接图，而是基于当前轮动态激活的 sparse topology。

### 16.2 `GraphTransformer` 用一次全局聚合调用处理整张图

当 `aggregation_strategy == "GraphTransformer"` 时，系统不会像旧版 `Concat` / `EdgeSelection` / `AttentionPooling` 那样对每个 agent 单独做一次局部聚合，而是调用一次 `execute_graph_transformer(...)`。

这一步的输入包括：

- 原始任务 `raw_inputs`；
- 所有 agent 的当前 thought；
- 当前轮 active topology，即 `round_edgelist`；
- 可选的 `edge_prompts`。

所以这里的 `global` 含义是：

> aggregator 在一次调用中获得图级视角，统一为多个 agent 生成更新后的中间 thought。

但它不意味着 full communication 或 fully-connected aggregation。

### 16.3 当前拓扑被转化为每个 agent 的 in-neighbor whitelist

在 `execute_graph_transformer(...)` 中，代码会为每个 agent 构造一个短 ID，例如 `A0`, `A1`, `A2`，并构造：

- `agents_view`：所有 agent 的 role、id 和当前 thought；
- `in_neighbors_by_short`：每个 agent 当前轮允许读取的入邻居白名单；
- `transparent_ids`：例如 `Critic` 或 EOF agent，它们不参与 aggregator 更新，而是直接保留自身 message。

关键语义是：

\[
\texttt{edgelist}[i] = \mathcal{N}_i^{(t)},
\]

其中：

\[
\mathcal{N}_i^{(t)} = \{a_j \mid (a_j \rightarrow a_i) \in \mathcal{E}^{(t)}\}.
\]

也就是说，在论文表述里，`edgelist[agent_i]` 应该被解释为 receiver agent \(a_i\) 当前轮的 active in-neighbor set，而不是全局广播列表。

### 16.4 hard mask 通过 prompt contract 执行

构造给 aggregator 的 prompt 时，系统会显式给出：

1. problem；
2. all current thoughts；
3. 每个 agent 的 in-neighbor whitelist；
4. 严格输出格式。

prompt 约束的核心是：

> You may read the whole graph, but when updating agent X you are ONLY allowed to use information from the agents listed in X's in-neighbor whitelist and from X's own current thought.

因此，对于每个 agent \(a_i\)，聚合阶段可以形式化为：

\[
\tilde{\mathbf{h}}_i^{(t)}
=
\mathrm{Agg}_{\phi}
\left(
    x,
    \mathbf{h}_i^{(t)},
    \{\mathbf{h}_j^{(t)}: a_j \in \mathcal{N}_i^{(t)}\}
\right).
\]

其中 \(\tilde{\mathbf{h}}_i^{(t)}\) 是 topology-faithful global aggregation 后得到的中间聚合信息。

### 16.5 与 fully connected propagation 的区别

需要特别强调：

- `global` 是执行方式：一次 graph-level aggregator call；
- `faithful` 是信息约束：每个 agent 只能使用自己的 active in-neighbors；
- inactive edges 是真实的信息屏蔽，而不是仅用于画图的边；
- 如果 \(a_j\notin\mathcal{N}_i^{(t)}\)，那么 \(a_i\) 的更新不能引用 \(a_j\) 的 thought。

因此它不是：

\[
\tilde{\mathbf{h}}_i^{(t)} = \mathrm{Agg}(\mathbf{h}_1^{(t)},\ldots,\mathbf{h}_n^{(t)}),
\]

而是：

\[
\tilde{\mathbf{h}}_i^{(t)} = \mathrm{Agg}(\mathbf{h}_i^{(t)}, \{\mathbf{h}_j^{(t)}: a_j\in\mathcal{N}_i^{(t)}\}).
\]

### 16.6 空入邻居 agent 的处理

如果某个 agent 当前轮没有 active in-neighbor：

\[
\mathcal{N}_i^{(t)}=\emptyset,
\]

那么在 aggregation prompt 中，它不能读取任何外部 agent 的 thought；聚合阶段应保持它的 thought 不引入外部信息。

更贴近当前系统整体流程的说法是：

> empty whitelist 阻止外部信息注入，但该 agent 后续仍可能基于任务和自身状态进行 self-conditioned update。

这与前面第 15 节的结论一致：无 active in-neighbor 不等于 agent 被删除，而是无外部通信。

### 16.7 结果回写与后续更新

aggregator 输出每个 agent 一行：

```text
Agent A0: <updated thought of A0>
Agent A1: <updated thought of A1>
...
```

系统解析这些输出，并为每个 participating agent 构造新的 `Message`，写回该 agent 的 `message_aggregation_operation.globalmemory`。如果某个 agent 的输出无法解析，则 fallback 到自己的原始 self-message。

随后 `System.update(...)` 会把这些 topology-faithful aggregated messages 作为输入，再让每个 agent 执行下一步状态更新 / answer refinement。

### 16.8 推荐论文表述

英文表述：

> At each reasoning round, SATA first activates a sparse topology conditioned on the query and current agent states. The resulting active graph is then executed by a topology-faithful global propagation module. Although the aggregator processes the graph in a single global call, each agent is assigned a hard in-neighbor whitelist derived from the active topology, and its updated thought may only condition on its own state and the thoughts of those active predecessors. Thus, global propagation provides graph-level coordination without collapsing the selected sparse topology into fully connected communication.

中文表述：

> 每一轮中，`SATA` 先根据 query 和当前 agent thought states 激活一个稀疏通信拓扑。随后，`Topology-Faithful Global Message Propagation` 以一次图级 aggregator 调用处理整张 active graph，但会为每个 agent 构造由当前拓扑决定的 hard in-neighbor whitelist。每个 agent 的聚合更新只能使用自身状态以及该白名单中 active predecessors 的 thought。因此，该模块既具备全局协调能力，又不会把稀疏拓扑退化为全连接通信。

一句话总结：

> `Topology-Faithful Global Message Propagation` 的本质是：用一次全局调用执行当前 active graph，但用 per-agent hard in-neighbor mask 保证每个状态更新严格服从当前拓扑。

---

## 17. 最终总结

经过这几轮讨论，可以把当前论文的核心逻辑凝练为：

> `SAMAS` 将 LLM 多智能体协作从固定工作流转化为可学习的拓扑约束通信过程。系统首先在给定 agent 集合上构造候选通信边空间，然后 `SATA` 根据 query、agent role 和当前 thought states 动态激活稀疏通信子图；通信协议则将该 active topology 执行为硬信息访问边界，确保每个 agent 只能读取 active in-neighbors 的中间推理；最终，系统使用任务正确性反馈优化结构路由策略。

最核心的英文一句话：

> SAMAS formulates LLM-based multi-agent collaboration as state-aware sparse topology activation over a candidate communication space, coupled with topology-faithful protocol execution that turns activated edges into executable information-access constraints.

最核心的中文一句话：

> `SAMAS` 的核心不是从零生成 MAS，而是在候选通信空间中动态选择稀疏可执行拓扑，并通过拓扑忠实通信协议把这些边真正转化为 agent 状态更新中的信息访问边界。


现有 LLM-MAS 的问题不只是拓扑固定，而是 拓扑选择、拓扑执行和拓扑优化彼此脱节。SAMAS 的总体创新是将 LLM 多智能体协作从静态人工通信拓扑转化为一个闭环的可执行通信结构学习过程：每轮根据推理状态选择稀疏通信边，严格按照激活拓扑执行消息传播，并利用最终任务反馈优化结构路由策略。


这里的 global 指执行层面的全图视角，而不是全连接的信息访问。aggregator 在一次调用中看到当前 active graph 的全局状态，包括所有 agent 的 thought 和每个 agent 的入邻居白名单；但在生成某个目标 agent 的更新时，只能使用该 agent 白名单中的 active in-neighbors。若某个 agent 的入邻居为空，则它当前轮不接收任何外部信息；这表示它是 input-isolated，而不一定是图中完全孤立，因为它仍可能通过出边被其他 agent 读取。

全局 aggregator 并不替代 agent 自身推理，而是负责执行通信协议：在 hard in-neighbor mask 约束下，为每个 agent 生成一个拓扑忠实的聚合上下文。随后，每个 agent 再基于该上下文继续自己的推理更新。


层次	问题	对应规则
权限	谁可以读谁？	Access Rule
传递	读到的信息如何形成 message？	Transmission Rule
聚合	多个 message 如何整合？	Aggregation Rule
更新	聚合结果如何进入下一轮推理？	Update Rule