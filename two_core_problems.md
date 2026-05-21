# 本文两个核心问题的论述草稿

本文当前建议只保留两个最核心的问题：

1. **状态无关的固定通信拓扑问题**；
2. **预设通信协议导致的刚性推理依赖问题**。

这两个问题分别对应 LLM-based multi-agent systems 中通信机制的两个层面：第一个问题关注 **which agents are connected**，即哪些 agent 之间允许通信；第二个问题关注 **how messages are propagated**，即消息沿什么顺序、以什么依赖关系进入后续 agent 的推理过程。二者相关但不相同：前者是通信结构选择问题，后者是通信执行与推理依赖问题。

---

## 1. 问题一：状态无关的固定通信拓扑

### 1.1 问题定义

现有 LLM 多智能体系统通常依赖人工设计或预先确定的通信拓扑，例如 chain、star、tree、fully connected graph、debate graph 等。部分方法虽然进一步学习或优化拓扑，但仍常常是在一个预定义模板图中调整边权、剪枝连接，或在任务开始前生成完整通信结构。

这类方法的共同限制在于：**通信拓扑往往在 agent 实际交互之前就已经确定，难以根据当前任务实例、当前推理轮次以及各 agent 已生成的中间思考状态动态调整。**

换言之，现有系统经常默认某些 agent 之间应当通信，而不是根据当前 reasoning state 判断某条通信边是否真的有用。

### 1.2 为什么这是核心问题

多智能体协作的效果并不只取决于 agent 数量或角色设计，还取决于信息能否在合适的 agent 之间流动。固定或状态无关的拓扑可能带来三类问题：

- **冗余通信**：不相关 agent 之间持续交换信息，导致上下文膨胀和噪声累积；
- **错误扩散**：错误的中间推理沿固定边传播，影响后续 agent 判断；
- **有用信息隔离**：某些 agent 虽然产生了有价值的中间结果，但由于不在预设路径中，其信息无法及时到达需要它的 agent。

因此，关键问题不是简单地问“应该使用哪种固定 topology”，而是：

> Given the current query and evolving agent states, which communication channels should be opened at the current reasoning round?

对应中文表述为：

> 在给定当前任务和各 agent 动态推理状态的情况下，系统应当如何自适应地选择当前轮次需要打开的通信通道？

### 1.3 与本文方法的关系

本文通过 **State-Aware Topology Activation** 解决这一问题。其核心思想不是从零生成一个完整 MAS 图，也不是固定使用某个模板拓扑，而是在一个固定候选通信空间中，根据当前 query、agent roles 和 agent thought states，动态激活一组稀疏通信边。

这种表述可以避免过度声称“生成最优图”，而强调本文真正的贡献：

> SAMAS does not generate a complete multi-agent topology from scratch. Instead, it activates a sparse communication circuit over a fixed candidate edge space according to the current query and evolving agent states.

推荐中文概括：

> SAMAS 并不从零生成完整的多智能体拓扑，而是在固定候选边空间中，根据当前任务和 agent 的动态思考状态激活稀疏通信回路。

---

## 2. 问题二：预设通信协议导致的刚性推理依赖

### 2.1 问题定义

除拓扑是否固定之外，现有 LLM 多智能体系统还常常依赖预先设计好的通信协议来规定消息传播过程。例如，在 chain 或 tree 结构中，下游 agent 默认读取上游 agent 在上一轮或前一阶段生成的推理；在 round-robin 或 debate 式协议中，agent 的发言顺序、可见上下文和依赖对象通常由人工规则提前设定。

这种机制的问题不在于 agent 参考其他 agent 的推理本身。多智能体协作本来就需要利用其他 agent 的中间结果。真正的问题在于：**谁应该依赖谁、何时依赖、依赖哪些中间思考，往往由预设协议决定，而不是由当前任务状态和 agent 的实际信息需求决定。**

因此，第二个核心问题可以定义为：

> Existing LLM-based multi-agent systems often propagate messages according to pre-designed communication protocols, where each agent's reasoning is conditioned on predetermined upstream agents from previous rounds. Such protocol-level dependencies impose rigid information-flow paths and make message propagation insensitive to evolving reasoning states.

对应中文表述为：

> 现有 LLM 多智能体系统通常按照预先设计的通信协议进行消息传递，agent 的推理往往依赖固定上游 agent 在前一轮生成的中间结果。这种协议级依赖将信息流路径提前固化，使系统难以根据当前推理状态和 agent 的实际信息需求动态调整消息传播。

### 2.2 与第一个问题的区别

这个问题需要和“固定通信拓扑”明确区分。

第一个问题关注的是：

> 哪些 agent 之间存在可用通信边？

第二个问题关注的是：

> 在通信发生时，消息如何进入 receiver agent 的推理上下文？receiver agent 是否被迫依赖某些预设上游 agent 的输出？

也就是说，即使某个系统允许拓扑变化，如果它的消息传递仍然按照固定顺序或固定上下游依赖执行，那么它仍然存在协议刚性问题。反过来，即使一个系统拥有固定候选边空间，只要每一轮实际激活和执行的信息流可以根据状态变化，它也可以缓解预设协议导致的僵化依赖。

### 2.3 为什么这是核心问题

预设协议导致的刚性推理依赖会带来以下风险：

- **固定上游偏置**：某些 agent 的输出总是优先进入后续推理，即使其当前推理质量较低；
- **错误路径锁定**：一旦上游 agent 产生错误，中下游 agent 可能沿固定依赖链继续放大错误；
- **信息需求错配**：receiver agent 当前真正需要的信息，未必来自协议规定的上游 agent；
- **传播粒度过粗**：协议通常规定整体顺序或角色关系，却没有明确哪些中间 thought 可以被哪些 agent 访问；
- **难以表达动态协作**：不同任务、不同轮次、不同 agent 状态下，合理的信息流路径可能不同，但预设协议难以反映这种变化。

因此，第二个问题可以进一步概括为：

> How can a multi-agent system execute message propagation without forcing agents to follow rigid, pre-designed upstream dependencies?

中文为：

> 多智能体系统如何在消息传播过程中避免让 agent 被迫遵循预先设定的刚性上游依赖？

### 2.4 与本文方法的关系

本文通过 **Access-Constrained Propagation Protocol** 回应这一问题。其关键不是简单改变发言顺序，也不是让所有 agent 共享所有上下文，而是将当前轮次激活的通信边执行为明确的信息访问约束。

具体来说，active topology 决定每个 receiver agent 的 active in-neighbor set。只有来自这些 active in-neighbors 的中间 thought 才能进入该 receiver agent 的上下文。这样，消息传播不再完全由人工预设的协议顺序决定，而是由当前状态下激活的通信结构约束。

推荐英文表述：

> The access-constrained propagation protocol executes the activated topology as hard information-access constraints. For each receiver agent, only the thoughts from its active in-neighbors are admissible, so message propagation is governed by the state-conditioned active topology rather than by a fixed upstream dependency chain.

推荐中文概括：

> 访问受限传播协议将动态激活的拓扑执行为硬性信息访问约束。对于每个 receiver agent，只有来自其 active in-neighbors 的 thought 可以进入当前推理上下文，因此消息传播由状态条件下的 active topology 控制，而不是由固定上游依赖链决定。

---

## 3. 两个问题的统一叙事

这两个问题可以在论文中形成一个递进关系：

1. **通信拓扑层面**：现有系统经常使用固定或状态无关的通信结构，无法根据当前 reasoning state 决定哪些通信边应当打开；
2. **消息传播层面**：现有系统经常按照预设协议传递消息，使 agent 的推理依赖固定上游输出，无法根据当前信息需求调整传播路径。

两者共同指向一个更大的问题：现有 LLM 多智能体系统中的通信机制往往是 **predefined and state-insensitive** 的。它们既不能充分根据 agent 当前状态选择通信边，也不能将消息传播过程动态约束到真正需要的信息来源。

本文的核心立场可以表述为：

> Effective LLM-based multi-agent collaboration requires not only selecting which agents should communicate, but also executing communication as state-conditioned information access. SAMAS addresses these two requirements by activating sparse communication channels from evolving agent states and enforcing the activated topology through access-constrained propagation.

中文版本：

> 有效的 LLM 多智能体协作不仅需要决定哪些 agent 应当通信，还需要将通信过程执行为状态条件下的信息访问机制。SAMAS 通过根据动态 agent states 激活稀疏通信通道，并利用访问受限传播协议执行该 active topology，从而同时缓解固定拓扑和刚性传播依赖两个问题。

---

## 4. 可用于 Introduction 的问题段落草稿

下面是一段可直接改写进 Introduction 的英文草稿：

```text
Despite recent progress, existing LLM-based multi-agent systems still face two communication-level limitations. First, many systems rely on fixed or template-based communication topologies, where the available links among agents are determined before interaction begins. Such state-insensitive structures cannot decide which communication channels should be opened according to the current query and the evolving thought states of individual agents. As a result, they may introduce redundant communication, propagate noisy intermediate reasoning, or isolate useful partial solutions from agents that need them.

Second, message propagation is often governed by pre-designed communication protocols. In chain-, tree-, round-robin-, or debate-style workflows, an agent's reasoning is typically conditioned on messages from predetermined upstream agents in previous rounds. These protocol-level dependencies impose rigid information-flow paths: whether an agent should access another agent's thought is decided by the workflow rather than by the receiver's current information need. Consequently, communication may become a fixed dependency chain instead of a state-conditioned information-access process.
```

对应中文解释：

```text
尽管已有研究取得了进展，现有 LLM 多智能体系统仍然面临两个通信层面的限制。第一，许多系统依赖固定或模板化通信拓扑，agent 之间的可用连接在交互开始前就已经确定。这类状态无关结构无法根据当前任务和各 agent 动态变化的 thought states 判断哪些通信通道应该被打开，因此可能引入冗余通信、传播噪声推理，或使有用的局部解无法到达需要它的 agent。

第二，消息传播过程通常由预先设计的通信协议控制。在 chain、tree、round-robin 或 debate 式 workflow 中，agent 的推理往往依赖前一轮中预先指定的上游 agent 消息。这种协议级依赖施加了刚性的信息流路径：一个 agent 是否应该访问另一个 agent 的 thought，是由 workflow 决定的，而不是由 receiver 当前的信息需求决定的。因此，通信容易退化为固定依赖链，而不是状态条件下的信息访问过程。
```

---

## 5. 推荐的问题命名

为了和方法模块形成清晰对应，建议在论文中使用如下命名：

| 核心问题 | 推荐英文名 | 对应方法 |
|---|---|---|
| 状态无关的固定通信拓扑 | State-insensitive communication topology | State-Aware Topology Activation |
| 预设协议导致的刚性推理依赖 | Protocol-imposed rigid reasoning dependency | Access-Constrained Propagation Protocol |

如果希望更学术、更简洁，也可以写成：

1. **State-insensitive topology selection**；
2. **Protocol-imposed propagation dependency**。

推荐最终采用：

```text
state-insensitive topology selection
protocol-imposed propagation dependency
```

这两个短语分别强调“拓扑选择”和“传播依赖”，边界清晰，适合在 Abstract、Introduction 和 Related Work 中反复使用。
