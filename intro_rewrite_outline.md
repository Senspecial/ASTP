# Introduction 重写计划大纲

可以，`Introduction` 建议按 **“背景动机 → 拓扑重要性 → 现有方法不足 → 我们的方法 → 实验证据 → 贡献总结”** 来组织。下面是一个可继续细化的计划大纲。

---

## Intro 结构大纲

## 第 1 段：从 LLM 多智能体协作切入

### 目标

先说明为什么需要多智能体系统。

### 逻辑

1. LLM 已经具备强大的推理、规划、代码生成、问答能力。
2. 但单个 LLM agent 在复杂任务中容易受限于：
   - 单一视角；
   - 推理错误难以自我纠正；
   - 长链任务分解能力有限；
   - 难以同时承担 solver、critic、planner、verifier 等不同角色。
3. 因此，LLM-based multi-agent systems 通过多个角色协作来提升复杂问题求解能力。

### 可以表达成

> Recent advances in LLM-based agents have enabled strong capabilities in reasoning, planning, and problem solving. However, complex tasks often require multiple complementary perspectives rather than isolated single-agent inference. Multi-agent systems address this limitation by assigning specialized roles to different agents, enabling task decomposition, cross-verification, and collaborative evidence integration.

---

## 第 2 段：引出通信拓扑是多智能体协作效果的关键

### 目标

说明多智能体不是“agent 越多越好”，真正影响协作质量的是 **communication topology**。

### 逻辑

1. 多智能体系统的性能不仅取决于 agent 数量和能力。
2. 更关键的是：
   - 谁和谁通信；
   - 信息按什么路径传播；
   - 哪些中间 reasoning 会被其他 agent 接收；
   - 冗余或错误信息是否会扩散。
3. 通信拓扑决定了协作质量、token 成本、鲁棒性和信息整合效率。
4. 可以参考 `MPAS` 的视角：拓扑不只是结构展示，而是消息传播机制本身。

### 可以表达成

> The effectiveness of multi-agent collaboration is not solely determined by the number of agents or the strength of the underlying LLMs. Instead, the communication topology plays a central role by specifying which agents exchange information and how intermediate reasoning propagates through the system. A well-designed topology can promote complementary reasoning and efficient evidence aggregation, whereas an inappropriate topology may introduce redundant communication, noisy context, or fragmented reasoning.

---

## 第 3 段：介绍已有相关研究的主要方向

### 目标

系统性分类已有方法，为后面指出问题做铺垫。

可以分成三类。

### 3.1 固定通信协议

例如：

- Chain
- Star
- Tree
- Fully connected graph
- Debate-style protocols

特点：

> 结构简单，容易实现，但通常由人工指定，不能根据任务动态调整。

### 3.2 模板修改或拓扑优化方法

例如：

- GPTSwarm
- AgentPrune
- G-Designer
- 其他 edge reweighting / pruning 方法

特点：

> 在预定义 agent 集合或模板图上学习边权、剪枝或优化连接。

问题：

> 仍然依赖 predefined topology/template，适应性有限。

### 3.3 图生成或条件拓扑设计方法

可以参考：

- `ARG-DESIGNER`：从零自回归生成 agent composition 和通信图；
- `CARD`：根据环境条件生成条件化拓扑；
- `MPAS`：关注任意拓扑下的个体认知消息传播，强调消息传播机制。

这部分可以写成：

> Recent studies have moved beyond manually designed protocols by learning or generating communication graphs. Template-based methods optimize edges within a predefined structure, while autoregressive or conditional graph generation methods attempt to construct task-specific topologies from scratch. These advances demonstrate that communication structure is a learnable and influential factor in LLM-based multi-agent systems.

---

## 第 4 段：指出现有方法的核心不足

这一段是 intro 的关键，需要把 gap 写清楚。建议不要只说“他们不好”，而是明确说：**现有方法还没有同时解决三个问题**。

### 问题 1：拓扑通常在交互前确定，不能随推理状态变化

很多方法生成的是 task-level static topology：

- 根据 query 生成一张图；
- 或在预定义模板里剪枝；
- 但图一旦确定，后续多轮推理中通常不随 agent 当前 thought 改变。

你的方法现在的优势是：

> 每轮 agent 先产生 private thought，然后 SATA 根据当前 thought states 重新路由。

可以表述为：

> Most existing topology design methods determine the communication graph before interaction begins. As a result, they cannot adapt communication channels to the evolving reasoning states of agents during multi-round collaboration.

### 问题 2：拓扑与消息传播机制脱节

一些方法关注“生成什么图”，但没有充分强调：

- 生成的边是否真的约束消息流；
- agent 是否只能看到拓扑允许的信息；
- 全局消息传播是否遵守 active graph。

你的方法可以突出：

> circuit-aware propagation makes topology executable.

即：

> 拓扑不是可视化结构，而是真正控制谁能读谁的信息。

### 问题 3：过密通信与局部聚合之间存在矛盾

现有方法可能出现两种极端：

- Fully connected / dense communication：token 成本高、噪声多；
- Local aggregation：信息碎片化，缺少全局协调。

你的方法主张：

> 稀疏激活 + 图约束全局传播。

### 问题 4：离散通信结构难以直接从最终任务结果学习

因为：

- edge selection 是离散的；
- LLM agent 是黑盒；
- 最终答案无法普通反向传播到每条边。

所以需要你的 `Structural Policy Optimization`。

可以表述为：

> Since communication edges are discrete structural decisions and LLM agents are typically treated as black-box reasoners, it remains challenging to optimize communication graphs directly from downstream task outcomes.

---

## 第 5 段：介绍你的方法 SAGF/SATA 如何解决这些问题

这一段建议采用 **问题—对应改进** 的写法。

你的方法可以概括为：

> We propose SAGF, a state-aware and round-adaptive sparse communication framework for LLM-based multi-agent systems.

然后展开三个模块。

### 模块 1：SATA，状态感知的稀疏拓扑激活

作用：

- 每轮先让 agent 生成当前 thought；
- router 根据 query、agent role、当前 thought state 对候选边打分；
- 用 Top-\(K\) Gumbel sampling 激活稀疏通信 circuit。

对应解决：

- 固定拓扑问题；
- 交互前静态图问题；
- 缺少 round-adaptive routing 的问题。

可以写：

> SATA activates a sparse communication circuit at each reasoning round by conditioning edge selection on the task query, role embeddings, and current agent thought states.

### 模块 2：Circuit-aware Global Message Propagation

作用：

- 只允许消息沿 active edges 传播；
- 每个 agent 只能读取 active in-neighbors 的信息；
- 避免 fully connected fusion；
- 同时保留图级别的信息整合能力。

对应解决：

- 拓扑和传播脱节问题；
- dense communication 噪声问题；
- local aggregation 碎片化问题。

可以写：

> Instead of allowing unrestricted all-to-all message fusion, SAGF performs circuit-aware propagation over the activated graph, ensuring that communication topology faithfully constrains evidence flow.

### 模块 3：Structural Policy Optimization

作用：

- 把通信图选择看成 structural action；
- 用最终 correctness reward 优化路由策略；
- 加入 sparsity 和 balance regularization；
- 强化有效通信路径，抑制冗余或塌缩结构。

对应解决：

- 离散拓扑难以训练；
- 黑盒 LLM 无法端到端反传；
- 拓扑需要从任务结果中学习。

可以写：

> To optimize discrete communication structures under black-box LLM agents, we formulate routing as a structural policy and update it using task-level correctness feedback, regularized by sparsity and load-balancing objectives.

---

## 第 6 段：说明实验验证

### 目标

最后证明方法有效。

建议不要只说“多个 benchmark 有效”，而是明确从几个角度验证。

### Accuracy

- 在 `GSM8K`、`MATH`、`MMLU` 等 benchmark 上提升性能。

### Efficiency

- 稀疏通信降低 token 消耗；
- 避免 fully connected multi-agent communication。

### Ablation

- 验证 SATA 是否有效；
- 验证 circuit-aware propagation 是否有效；
- 验证 structural policy optimization 是否有效；
- 验证 state-aware routing 是否比 query-only routing 更好。

### Interpretability

- 学到的通信图可以解释不同 agent 的协作模式；
- 不同任务会激活不同 communication circuits。

可以写：

> Experiments across multiple reasoning and knowledge benchmarks demonstrate that SAGF improves task performance while maintaining sparse and interpretable communication. Ablation studies further verify the contribution of state-aware routing, topology-constrained propagation, and structural policy optimization.

---

## 第 7 段：贡献总结

最后列 3 个 contribution，建议不要太散，突出你的三个模块。

可以这样组织：

### Problem / Perspective Contribution

> We identify state-insensitive topology and topology-agnostic message propagation as key bottlenecks in LLM-based multi-agent collaboration.

### Method Contribution

> We propose SAGF, a state-aware sparse communication framework that dynamically activates round-level communication circuits through SATA.

### Optimization / Propagation Contribution

> We introduce circuit-aware global message propagation and structural policy optimization, enabling executable topology-constrained collaboration and outcome-driven graph learning.

### Empirical Contribution

> We validate SAGF on multiple benchmarks, showing improved performance, communication efficiency, and interpretable collaboration patterns.

---

## 推荐整体段落安排

最终 intro 可以写成 **6 段 + contributions**：

| 段落 | 主题 | 核心目的 |
|---|---|---|
| 第 1 段 | LLM 多智能体协作背景 | 说明为什么 MAS 重要 |
| 第 2 段 | 通信拓扑的重要性 | 说明协作效果来自信息流结构 |
| 第 3 段 | 现有研究分类 | 固定拓扑、模板优化、图生成、条件设计 |
| 第 4 段 | 现有方法不足 | 静态、非状态感知、传播脱节、训练困难 |
| 第 5 段 | 你的 SAGF 方法 | SATA + propagation + policy optimization |
| 第 6 段 | 实验验证 | 多 benchmark、效率、消融、可解释性 |
| 最后 | Contributions | 3--4 条贡献总结 |

---

## 你这篇 intro 的核心主线建议

可以用这一条主线贯穿全文：

> 多智能体协作的关键不只是增加 agent，而是设计有效的信息流。已有方法已经认识到通信拓扑的重要性，但大多仍然生成静态图、依赖模板结构，或者没有让拓扑真正约束多轮消息传播。为此，本文提出 SAGF，使通信拓扑在每轮根据 agent 当前 reasoning states 动态激活，并通过图约束消息传播和任务反馈优化实现高效、可学习、可解释的多智能体协作。

英文核心表述可以是：

> The central hypothesis of this work is that effective multi-agent collaboration requires not only specialized agents, but also state-aware and executable communication structures that evolve with the reasoning process. To this end, we propose SAGF, a sparse adaptive graph framework that dynamically activates communication circuits based on task context and current agent thought states, propagates messages faithfully over the selected topology, and optimizes routing decisions from downstream task feedback.

---

## 和参考论文的借鉴关系

你可以这样吸收三篇参考论文的写法：

| 参考论文 | 可借鉴点 | 你的区别 |
|---|---|---|
| `MPAS` | 强调 topology 对 message propagation 的影响 | 你不仅传播，还学习 sparse routing |
| `ARG-DESIGNER` | 强调自动拓扑设计优于模板修改 | 你不是交互前一次性生成，而是 round-level state-aware routing |
| `CARD` | 强调 conditional topology design | 你条件不是外部环境信号，而是 query + role + 当前 agent thought states |

最关键的差异可以在 intro 里写清楚：

> Unlike prior graph-generation methods that construct a topology before interaction, SAGF recomputes sparse communication circuits after agents produce their current-round thoughts, allowing the topology to adapt to the evolving reasoning process.
