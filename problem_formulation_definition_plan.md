# Problem Formulation 优化思考：应该定义哪些问题

本文档用于指导 `paper/sections/3_problem.tex` 的后续优化。目标不是直接扩写方法细节，而是参考 `CARD`、`ARG-Designer` 与 `Message Passing MAS` 等相关论文的 `Problem Formulation` 写法，明确 `\section{Problem Formulation}` 应该承担的论文功能：**把 Introduction 中的 gap 转化为可形式化的问题定义，并为 Method 中的三个模块提供必要的符号、约束和目标函数基础**。

---

## 1. 本节在论文中的定位

`Problem Formulation` 应该回答一个核心问题：

> 给定一组 role-specialized LLM agents，如何在多轮推理过程中学习一个状态感知、稀疏、可执行的通信拓扑，使最终答案质量最大化，同时避免无约束的全连接通信？

它需要连接前后两节：

- **承接 Introduction**：把以下 gap 形式化：
  1. topology 在交互前固定，不能适应 evolving reasoning states；
  2. topology 与 message propagation 脱节，图不一定真正约束信息流；
  3. dense communication 有噪声和 token 成本，local aggregation 又容易碎片化；
  4. discrete communication edges 与 black-box LLM reasoning 难以从最终结果端到端优化。
- **引出 Method**：让读者自然理解为什么需要：
  1. `SATA`：解决 state-aware sparse edge activation；
  2. `Topology-Faithful Global Message Propagation`：解决 executable topology / hard information-access constraint；
  3. `Feedback-Guided Structural Policy Optimization`：解决 final correctness feedback 下的离散拓扑优化。

因此，本节应该偏向**抽象建模**，不应过早展开 `Top-K Gumbel`、具体边打分函数、`REINFORCE` loss、负载平衡更新等实现细节。这些应留在 `Method`。

---

## 2. 当前 `3_problem.tex` 已经定义了什么

当前版本已经有比较完整的骨架：

1. **总体问题**：将 LLM 多智能体协作定义为 `task-conditioned sparse communication problem`。
2. **Agent 与状态**：定义 `\cA={a_1,\ldots,a_N}`、round-dependent thought state `\vh_i^{(t)}`、decision agent `a_d`。
3. **候选边与激活图**：定义 candidate directed communication space `\Omega`、active edge set `\cE^{(t)}`、active graph `\cG^{(t)}`。
4. **拓扑约束传播**：定义 active in-neighbor `\cN_i^{(t)}` 与状态更新 `\phi(...)`。
5. **反馈与目标**：定义 task-level utility `\cR(x)=\mathbb{1}[\hat{y}=y]`，目标是在 accuracy utility 与 communication cost 之间权衡。
6. **设计需求**：总结 sparse activation、topology-faithful propagation、structural optimization。

这个方向是对的，但还可以进一步强化“问题定义”的层次感：先定义对象，再定义三个子问题，最后给出统一目标与挑战。

---

## 2.5 参考论文的 Problem Formulation 写作启发

这里重点参考三篇相关论文的写作格式，而不是直接照搬其问题设定。它们的共同写法是：**先定义 MAS 的图结构，再定义通信/执行协议，最后把 topology design 写成一个优化或生成问题**。

### 2.5.1 `CARD` 的启发：先定义条件化图结构，再定义协议目标

`CARD` 的 `Problem Formulation` 写法具有清晰的三层结构：

1. **Topological structure**：先把 LLM-based MAS 表示为有向图 `G=(V,E)`，其中 node 是 agent，directed edge 是 communication path。
2. **Condition variables**：进一步给 agent 定义 profile attributes `P_i` 与 runtime condition attributes `C_i`，并把 condition 写成组合特征空间 `C=F_1\times\cdots\times F_k`。
3. **Protocol objective**：定义 AMACP 要同时满足 effectiveness、cost-efficiency、adaptiveness，并写成统一目标：最大化 conditioned utility，同时惩罚 conditioned communication cost。

对本文的启发：

- 我们也应该先定义图结构与边语义，再定义通信过程，而不是一开始就进入方法模块。
- `CARD` 的 condition 是外部环境条件 `C`；本文更应该把 condition 定义为 **task + evolving reasoning states**，即 `(x,\mathbf{H}^{(t)})`。
- `CARD` 的三目标可以迁移为本文的三目标：
  1. **effectiveness**：提高 final task utility；
  2. **cost-efficiency**：限制 active communication cost；
  3. **state adaptiveness**：拓扑随推理轮次和 agent states 变化。

因此，本文的核心目标可写成 `utility - cost` 的形式，但需要突出 condition 不是静态环境，而是动态 reasoning state。

---

### 2.5.2 `ARG-Designer` 的启发：先定义 collaboration graph 与 protocol，再定义 topology design task

`ARG-Designer` 的 `Problem Formulation` 写法也很适合借鉴：

1. **MAS as a collaboration graph**：定义 `G=(V,E)`，node 是带有 role `r_i` 与 internal state `s_i` 的 LLM agent，edge `(v_j,v_i)` 表示 `v_i` 接收来自 `v_j` 的信息。
2. **In-neighbor notation**：显式定义 `N_{in}(v_i)=\{v_j\mid (v_j,v_i)\in E\}`，用于约束 agent prompt 中可使用的信息。
3. **Collaboration protocol**：定义多轮通信中 agent response 由 role、state、query 和 predecessors' outputs 共同构造。
4. **Topology design as graph generation**：将 topology construction 从 template modification 转为 conditional graph generation，例如学习 `P(G\mid Q,R)` 并寻找最可能的 `G^*`。

对本文的启发：

- 必须定义 `role`、`state`、`in-neighbor` 和 `prompt/context admissible information`，否则后续 topology-faithful propagation 缺少形式化基础。
- 本文不应该照搬 `DAG + topological sort`，因为我们的通信是多轮同步传播，active graph 可以是一般有向图。
- 本文也不是从空图生成 variable-size MAS，而是在候选边空间 `\Omega` 上进行 **round-level active subgraph selection**：

\[
\cE^{(t)} \sim \pi_\theta(\cdot\mid x,\mathbf{H}^{(t)},\Omega),
\qquad \cE^{(t)}\subseteq\Omega.
\]

因此，应把 topology design 从 `P(G\mid Q,R)` 改写为 `\pi_\theta(\cE^{(t)}\mid x,\mathbf{H}^{(t)},\Omega)`。

---

### 2.5.3 `MPAS` 的启发：把通信过程拆成 message generation / aggregation / update / readout

`MPAS` 论文的定义方式更贴近本文：

1. 从 MPNN 的 message propagation 出发，定义三类操作：message generation、node aggregation、state/update。
2. 把 LLM-driven MAS 表示成图元组 `G=(N,E,F,P,o)`：`N` 是 agents，`E` 是 directed inter-agent links，`F` 是 agent routines，`P` 是 prompts，`o` 是 final output operation。
3. 在第 `t` 轮，agent 接收 raw input、previous self-message、in-neighbor messages 与 prompt，输出自然语言 response。
4. 最终决策可以被看作 readout / virtual node，对所有最终 node states 进行汇总。
5. 拓扑优化可写成在潜在 topology distribution 上采样，并用 task utility 优化。

对本文的启发：

- 本文应保留 `message generation -> topology-constrained aggregation -> state update -> final readout` 的抽象过程，但不要把具体 prompt 细节前移到 `Problem Formulation`。
- `MPAS` 中的 topology 多是静态优化后的 `E`；本文的关键增量是 **每轮动态激活 `\cE^{(t)}`**。
- readout 可以借鉴 `virtual node` 的表述：decision agent `a_d` 是最终读出操作，但 stochastic routing 的重点仍是 inter-agent communication edges。

---

### 2.5.4 参考论文共同模板：本文可采用的写作顺序

综合三篇参考文献，本文 `Problem Formulation` 最适合采用以下顺序：

1. **Opening**：一句话说明本文形式化的是 `state-aware sparse communication topology learning problem`。
2. **MAS graph abstraction**：定义 agents、roles、states、directed candidate edges。
3. **Communication protocol**：定义多轮 message/state evolution，特别是 active in-neighbor 的信息访问边界。
4. **Topology selection problem**：定义 `\pi_\theta` 如何从 `(x,\mathbf{H}^{(t)},\Omega)` 选择稀疏 `\cE^{(t)}`。
5. **Readout and utility**：定义 decision agent、final prediction 与 reward。
6. **Optimization problem**：写成 maximize expected utility under communication cost / budget。
7. **Learning challenge**：说明 black-box LLM、discrete topology、delayed final feedback 带来的优化困难。

---

## 2.6 `Problem Formulation` 下的小标题应该怎么写

按照你的定义，`Problem Formulation` 采用 **3 个小标题**。这比 4 个小标题更紧凑，也更贴近参考论文的写法：先定义 topology，再定义 collaboration protocol，最后定义 structure optimization objective。

### 推荐最终小标题方案

```latex
\section{Problem Formulation}
\subsection{MAS Communication Topology}
\subsection{MAS Collaboration Protocol}
\subsection{MAS Structure Optimization}
```

如果不想使用 `\subsection`，也可以写成段首加粗：

```latex
\textbf{MAS Communication Topology.}
\textbf{MAS Collaboration Protocol.}
\textbf{MAS Structure Optimization.}
```

---

### 小标题 1：MAS Communication Topology

这个小标题负责回答：**MAS 的通信拓扑是什么？节点和边分别表示什么？**

建议定义：

- 数据与任务：`(x,y)\sim\cD`，其中 `x` 是 query，`y` 是 gold answer；
- agent 集合：`\cA=\{a_1,\ldots,a_N\}`；
- 每个 agent 的 role / prompt：`a_i` 是 role-specialized LLM reasoning operator；
- thought state：第 `t` 轮 agent state 为 `\vh_i^{(t)}\in\mathcal{H}`；
- state collection：`\mathbf{H}^{(t)}=\{\vh_i^{(t)}\}_{i=1}^N`；
- candidate communication space：`\Omega\subseteq\cA\times\cA`；
- edge semantics：`a_j\rightarrow a_i` 表示 receiver `a_i` 可以读取 sender `a_j` 的 thought。

这一小节对应参考论文中的 `Topological Structure of LLM-based MAS` / `MAS as a Collaboration Graph`。重点是先建立图模型，不要在这里展开优化算法。

---

### 小标题 2：MAS Collaboration Protocol

这个小标题负责回答：**给定一个 active topology，agents 如何进行多轮协作？拓扑如何真实约束信息流？**

建议定义：

- active edge set：`\cE^{(t)}\subseteq\Omega`；
- active graph：`\cG^{(t)}=(\cA,\cE^{(t)})`；
- active in-neighbor：

\[
\cN_i^{(t)}=\{a_j:(a_j\rightarrow a_i)\in\cE^{(t)}\}.
\]

- hard information-access rule：agent `a_i` 在第 `t` 轮只能读取 `\cN_i^{(t)}` 中 agents 的 states；
- topology-constrained state update：

\[
\vh_i^{(t+1)}=
\Phi_i\left(x,\vh_i^{(t)},\{\vh_j^{(t)}:a_j\in\cN_i^{(t)}\}\right).
\]

- final decision / readout：

\[
\hat{y}=a_d\left(x,\{\vh_i^{(T)}\}_{i=1}^{N}\right).
\]

这一小节可以借鉴 `MPAS` 论文中 message generation / node aggregation / response update / readout 的结构，但本文不需要把 prompt 细节展开。重点是说明：**active topology 不是装饰性图结构，而是 agent context 的硬访问边界**。

---

### 小标题 3：MAS Structure Optimization

这个小标题负责回答：**MAS 的通信结构如何被选择与优化？优化目标是什么？为什么需要从最终反馈学习？**

建议定义：

- state-conditioned routing policy：

\[
\cE^{(t)}\sim\pi_\theta(\cdot\mid x,\mathbf{H}^{(t)},\Omega),
\qquad \cE^{(t)}\subseteq\Omega.
\]

- sparse communication budget：

\[
|\cE^{(t)}|\le B
\quad \text{or} \quad
C(\cE^{(t)}).
\]

- task-level reward：

\[
\cR(x,y)=\operatorname{Eval}(\hat{y},y),
\]

数学/选择题任务中可写成 `\mathbb{1}[\hat{y}=y]`；

- optimization objective：

\[
\max_\theta
\mathbb{E}_{(x,y)\sim\cD,\{\cE^{(t)}\}\sim\pi_\theta}
\left[
\cR(x,y)-\lambda\sum_{t=1}^{T}C(\cE^{(t)})
\right].
\]

这一小节应强调本文的核心问题：没有 edge-level labels，也没有 intermediate thought supervision；LLM reasoning 是 black-box，edge activation 是 discrete decision，因此 MAS structure policy 只能从 sampled communication trajectories 和 delayed final feedback 中学习。

---

### 为什么第三个小标题使用 `MAS Structure Optimization`

`MAS Structure Optimization` 比 `Feedback-Guided Topology Optimization` 更适合作为 Problem Formulation 的小标题，因为它和前两个标题在命名风格上保持一致，都以 `MAS` 开头，并且更像一个问题定义标题，而不是方法模块名。

这个标题包含三层含义：

1. **Structure**：优化对象是 MAS 的 active communication structure；
2. **Optimization**：自然引出期望 reward、通信成本和稀疏约束；
3. **Feedback-driven learning challenge**：在正文中再说明优化信号来自 final correctness/reward，而不是把 `Feedback-Guided` 写进标题。

---

## 3. Problem Formulation 应该定义的核心对象

建议本节至少定义以下对象。它们构成后续方法公式的公共语言。

### 3.1 任务、数据与输出

需要定义：

- 输入 query：`x`；
- gold answer / label：`y`；
- 数据集：`\cD = \{(x,y)\}`；
- 系统最终预测：`\hat{y}`；
- 任务级评价：`\operatorname{Eval}(\hat{y},y)` 或 `\cR(x,y)`。

建议表达重点：

> 我们不是优化每个 agent 的局部输出，而是优化整个 multi-agent communication process 产生的 final prediction。

可保留抽象定义：

\[
(x,y) \sim \cD, \qquad \hat{y}=F(x;\cA,\{\cE^{(t)}\}_{t=1}^{\T}).
\]

这里 `F` 可以表示由 agent reasoning、message propagation 和 decision 共同组成的黑盒系统。这样可以避免在 Problem Formulation 中过早展开具体算法。

---

### 3.2 Agent 集合与角色化推理算子

需要定义：

- agent 集合：`\cA=\{a_1,\ldots,a_N\}`；
- 每个 agent 有 role prompt / role identity；
- agent 是 black-box reasoning operator；
- 第 `t` 轮 thought state：`\vh_i^{(t)}`；
- 初始 thought state 来自独立生成，后续 thought state 来自通信后的更新。

建议强调：

> Agent 不是可微神经网络模块，而是由 LLM、角色 prompt 和上下文共同决定的黑盒推理算子。

可写成：

\[
\vh_i^{(t)} \in \mathcal{H}
\]

其中 `\mathcal{H}` 表示自然语言 reasoning trace / intermediate thought 的状态空间。这样可以说明 `\vh_i^{(t)}` 不一定是普通连续向量，而是可被路由器编码、可被其他 agent 读取的中间推理状态。

---

### 3.3 候选通信空间

需要定义：

- 候选有向边集合：`\Omega \subseteq \cA \times \cA`；
- 边的方向：`e=(a_j\rightarrow a_i)` 表示 sender `a_j` 的 thought 可以被 receiver `a_i` 读取；
- 边的语义：expertise-transfer channel / information-access channel；
- 是否排除 self-loop：若不使用自环，可说明 `j\neq i`；若 self state 默认可访问，则无需把 self-loop 放入 `\Omega`。

建议明确：

> Edge 不是装饰性关系，而是信息访问权限。激活边表示接收方可以读取发送方当前 thought；未激活边表示真实的信息屏蔽。

这一点是区别于“图只是可视化结构”的关键。

---

### 3.4 激活拓扑与状态感知路由策略

需要定义：

- 第 `t` 轮 active edge set：`\cE^{(t)} \subseteq \Omega`；
- 第 `t` 轮 active graph：`\cG^{(t)}=(\cA,\cE^{(t)})`；
- routing policy：`\pi_\theta`；
- policy 的条件输入：query `x` 与当前 agent thought states `\mathbf{H}^{(t)}`。

推荐统一记号：

\[
\mathbf{H}^{(t)}=\{\vh_i^{(t)}\}_{i=1}^{N}.
\]

\[
\cE^{(t)} \sim \pi_\theta(\cdot \mid x,\mathbf{H}^{(t)}),
\qquad \cE^{(t)} \subseteq \Omega.
\]

这里要突出两个关键词：

1. **task-conditioned**：不同任务 `x` 应该对应不同通信需求；
2. **state-aware / round-adaptive**：同一任务在不同推理轮次也可能需要不同边，因为 agents 的 thought states 在变化。

---

### 3.5 通信预算与稀疏约束

需要定义：

- 每轮激活边数有限；
- 或整体通信成本有限；
- 稀疏性不是纯工程优化，而是减少噪声、降低 token 成本、避免错误扩散的建模要求。

可选写法：

\[
|\cE^{(t)}| \le B, \qquad t=1,\ldots,\T.
\]

或者在目标函数中保留通信惩罚：

\[
\sum_{t=1}^{\T} |\cE^{(t)}|.
\]

建议：如果 Method 里会用 `Top-K`，Problem Formulation 中最好只写 `B` 或 communication budget，不要提前写 `Top-K Gumbel`。

---

### 3.6 拓扑约束的消息访问边界

需要定义：

- active in-neighbor：

\[
\cN_i^{(t)} = \{a_j \mid (a_j\rightarrow a_i)\in\cE^{(t)}\}.
\]

- agent `a_i` 在第 `t` 轮只能读取 `\cN_i^{(t)}` 中 agents 的 thought；
- 不在 `\cN_i^{(t)}` 中的 agents 不能进入 `a_i` 的上下文。

建议强调：

> 这是 topology-faithful propagation 的形式化基础。Problem Formulation 不需要定义具体 aggregator prompt，但必须定义 hard mask。

这一部分应该把“图”变成“可执行的信息访问约束”。

---

### 3.7 状态更新与多轮协作过程

需要定义：

- 每轮 agent 根据自己的 thought 和允许访问的 neighbor thoughts 更新状态；
- 更新算子可以抽象为 `\Phi` 或 `\phi`；
- 保持抽象，不要展开具体 prompt、aggregation strategy 或 GraphTransformer 实现。

建议公式：

\[
\vh_i^{(t+1)}
=
\Phi_i\left(
    x,
    \vh_i^{(t)},
    \{\vh_j^{(t)}:a_j\in\cN_i^{(t)}\}
\right).
\]

如果想更贴近 Method 的 `Agg` / `Prop` 分解，也可以写为：

\[
\mathbf{c}_i^{(t)}=\operatorname{Agg}\left(x,\vh_i^{(t)},\{\vh_j^{(t)}:a_j\in\cN_i^{(t)}\}\right),
\]

\[
\vh_i^{(t+1)}=\operatorname{Prop}\left(x,\vh_i^{(t)},\mathbf{c}_i^{(t)}\right).
\]

但建议在 Problem Formulation 里使用单个抽象更新算子即可，避免与 Method 的传播模块重复。

---

### 3.8 Decision agent 与最终预测

需要定义：

- decision agent：`a_d`；
- 它在 `\T` 轮后整合 routed evidence；
- 输出最终答案：`\hat{y}`。

可写成：

\[
\hat{y}=a_d\left(x,\mathbf{H}^{(\T)},\cG^{(\T)}\right)
\]

或更简单：

\[
\hat{y}=a_d\left(x,\{\vh_i^{(\T)}\}_{i=1}^{N}\right).
\]

需要思考是否显式定义 `readout edges`：

- 如果 Method 中有 `\cE_{\mathrm{readout}}`，Problem Formulation 可加一句：decision access can be modeled either as deterministic readout edges or as a separate final aggregation step。
- 建议不要在 Problem Formulation 里展开 readout edge 的实现，但可以提示 `a_d` 与普通 communication routing 的区别。

---

### 3.9 反馈信号与结构优化目标

需要定义：

- 系统只有最终任务级反馈；
- 没有 edge-level labels；
- 没有 intermediate reasoning supervision；
- LLM agent 和离散边选择不可微。

推荐 utility：

\[
\cR(x,y)=\operatorname{Eval}(\hat{y},y),
\]

分类/数学题中可简化为：

\[
\cR(x,y)=\mathbb{1}[\hat{y}=y].
\]

推荐总目标：

\[
\max_\theta
\mathbb{E}_{(x,y)\sim\cD,\{\cE^{(t)}\}\sim\pi_\theta}
\left[
\cR(x,y)-\lambda\sum_{t=1}^{\T}C(\cE^{(t)})
\right],
\]

其中 `C(\cE^{(t)})` 可以先抽象表示通信成本，最简单设为 `|\cE^{(t)}|`。

这样比直接固定为边数惩罚更灵活，也便于后文 Method 再具体化为 sparsity / balance regularization。

---

## 4. 本节应该形式化的三个核心子问题

建议把 Problem Formulation 的叙事聚焦成三个子问题。它们分别对应 Method 的三个模块。

### 4.1 子问题一：状态感知拓扑选择

问题表述：

> 在给定任务 `x`、agent 集合 `\cA`、候选边集合 `\Omega` 和当前 thought states `\mathbf{H}^{(t)}` 时，如何选择一个稀疏 active edge set `\cE^{(t)}`？

形式化对象：

\[
\pi_\theta: (x,\mathbf{H}^{(t)},\Omega) \mapsto \cE^{(t)}.
\]

需要强调的难点：

- 拓扑不能只依赖任务初始输入；
- 需要随 round 和 thought state 更新；
- 边选择是离散结构决策；
- 稀疏性需要保证通信效率和抗噪声能力。

对应方法模块：`SATA`。

---

### 4.2 子问题二：拓扑忠实消息传播

问题表述：

> 给定 active topology，如何保证 agent 的上下文只来自 active in-neighbors，而不是隐式退化为全连接聚合？

形式化对象：

\[
\cN_i^{(t)} = \{a_j:(a_j\rightarrow a_i)\in\cE^{(t)}\}.
\]

\[
\vh_i^{(t+1)}=
\Phi_i\left(x,\vh_i^{(t)},\{\vh_j^{(t)}:a_j\in\cN_i^{(t)}\}\right).
\]

需要强调的难点：

- 如果 aggregation 仍读取所有 agents，则 learned graph 没有实际作用；
- 如果只做碎片化局部拼接，可能缺少全局协调；
- 因此，需要让 active topology 成为 hard information-access boundary。

对应方法模块：`Topology-Faithful Global Message Propagation`。

---

### 4.3 子问题三：最终反馈下的结构优化

问题表述：

> 在只有 final answer correctness 的情况下，如何优化离散通信拓扑策略？

形式化对象：

\[
\max_\theta \; \mathbb{E}[\cR(x,y)]
\quad \text{s.t.} \quad
\text{communication budget / sparsity constraint}.
\]

需要强调的难点：

- 没有逐边监督；
- 没有中间 thought 的 gold label；
- LLM agent 通常不可微；
- edge activation 是离散采样；
- 因此只能从 sampled communication trajectories 和 delayed final feedback 学习。

对应方法模块：`Feedback-Guided Structural Policy Optimization`。

---

## 5. 推荐章节结构

建议 `Problem Formulation` 按以下顺序组织。

### 5.1 Opening paragraph：一句话定义研究问题

功能：迅速告诉读者本文要形式化什么。

建议内容：

> We formulate LLM-based multi-agent collaboration as a state-aware sparse communication topology learning problem. Given role-specialized agents and a task query, the goal is to select, at each reasoning round, a sparse set of executable communication edges that controls how intermediate thoughts propagate and maximizes final task utility under a communication budget.

重点：

- `state-aware sparse communication topology learning problem`；
- `at each reasoning round`；
- `executable communication edges`；
- `final task utility under a communication budget`。

---

### 5.2 Agents and task-level objective

定义：

- `\cD`、`x`、`y`、`\hat{y}`；
- `\cA`、`a_i`、role-specialized agent；
- `\vh_i^{(t)}`；
- `a_d`。

写作目标：

> 把多智能体推理抽象成黑盒状态演化过程，而不是具体 prompt 流程。

---

### 5.3 Candidate communication space

定义：

- `\Omega`；
- directed edge `a_j\rightarrow a_i`；
- edge as information-access / expertise-transfer channel。

写作目标：

> 让读者理解拓扑中的边有语义：打开边意味着允许信息流动，关闭边意味着阻断信息流动。

---

### 5.4 State-aware sparse topology selection

定义：

- `\mathbf{H}^{(t)}`；
- `\pi_\theta`；
- `\cE^{(t)}`；
- `\cG^{(t)}`；
- communication budget。

写作目标：

> 从 fixed topology 转向 round-adaptive topology。

---

### 5.5 Topology-constrained propagation

定义：

- `\cN_i^{(t)}`；
- hard message-access mask；
- state update。

写作目标：

> 把 learned / selected graph 与实际 message propagation 绑定起来。

---

### 5.6 Decision, reward, and learning challenge

定义：

- final decision：`\hat{y}`；
- reward：`\cR(x,y)`；
- objective：maximize expected reward minus communication cost；
- non-differentiability challenge。

写作目标：

> 说明为什么需要 feedback-guided structural optimization，而不是普通端到端训练。

---

### 5.7 Design requirements summary

最后用简短列表总结三条需求：

1. **State-aware sparse activation**：拓扑随任务和 thought states 动态变化；
2. **Topology-faithful propagation**：active graph 必须真实约束消息访问；
3. **Feedback-guided structural learning**：拓扑策略必须能从最终任务反馈中优化。

建议把当前第三条 `Structural optimization` 改成更完整的 `Feedback-guided structural learning/optimization`，与方法节术语一致。

---

## 6. 当前版本可以重点优化的地方

### 6.1 强化 “state-aware” 的问题定义

当前公式：

\[
\cE^{(t)} \sim \pi_\theta(\cdot \mid x, \{\vh_i^{(t)}\}_{i=1}^{N}).
\]

已经很好，但正文可以更明确地区分：

- task-level static topology：只依赖 `x`；
- state-aware topology：依赖 `x` 和 `\mathbf{H}^{(t)}`。

建议加一句：

> A task-level topology conditioned only on `x` cannot react to agents' evolving intermediate thoughts; therefore, we condition routing on the round-level state collection `\mathbf{H}^{(t)}`.

---

### 6.2 把通信预算写成更一般的 cost

当前目标使用：

\[
\lambda\sum_t |\cE^{(t)}|.
\]

这是可行的，但如果 Method 中还包含 sparsity regularization 与 balance regularization，Problem Formulation 可以写得更抽象：

\[
C(\cE^{(t)})
\]

然后说明最简单情况下 `C(\cE^{(t)})=|\cE^{(t)}|`。

这样可以避免 Problem Formulation 与 Method 的具体 loss 不完全一致。

---

### 6.3 明确 `\phi` 是抽象更新算子，不是具体算法

当前写法：

\[
\vh_i^{(t+1)}=\phi(x,\vh_i^{(t)},\{\vh_j^{(t)}:a_j\in\cN_i^{(t)}\}).
\]

建议正文补充：

> Here `\phi` abstracts over prompt-based aggregation and LLM-based state update; the key constraint is not its implementation but its admissible information set.

这能避免读者误以为本文贡献是定义了一个新的连续可微 `\phi`。

---

### 6.4 区分普通 agent 通信边与 decision readout

Method 中定义了 `\cE_{\mathrm{readout}}`，Problem Formulation 现在没有提。可以选择两种处理方式：

- **简洁方案**：Problem Formulation 不定义 readout edges，只说 decision agent 在最后读取最终 states。
- **一致方案**：加一句说明 readout can be represented as deterministic access from agents to `a_d`，而 stochastic routing focuses on inter-agent communication edges。

推荐简洁方案，避免本节过早进入实现细节。

---

### 6.5 避免把 Method 细节前移

Problem Formulation 中不建议提前写：

- `u_\theta^{(t)}(e;x)` 的具体打分形式；
- `\Gamma_\theta`；
- `\beta_e`、`\rho_i`、role affinity；
- `Top-K Gumbel`；
- `REINFORCE-style objective`；
- `\cL_{\mathrm{sparse}}` 和 `\cL_{\mathrm{balance}}`。

这些都应该放在 `Method`。Problem Formulation 只需说明“需要学习 `\pi_\theta`，但它面对 black-box + discrete structure + delayed feedback 的挑战”。

---

## 7. 建议保留的公式清单

如果希望 `Problem Formulation` 保持紧凑，建议只保留以下公式。

### 公式 1：agent states

\[
\mathbf{H}^{(t)}=\{\vh_i^{(t)}\}_{i=1}^{N}.
\]

### 公式 2：状态感知拓扑策略

\[
\cE^{(t)} \sim \pi_\theta(\cdot \mid x,\mathbf{H}^{(t)}),
\qquad \cE^{(t)}\subseteq\Omega.
\]

### 公式 3：active graph

\[
\cG^{(t)}=(\cA,\cE^{(t)}).
\]

### 公式 4：active in-neighbor

\[
\cN_i^{(t)}=\{a_j:(a_j\rightarrow a_i)\in\cE^{(t)}\}.
\]

### 公式 5：topology-constrained state update

\[
\vh_i^{(t+1)}=
\Phi_i\left(x,\vh_i^{(t)},\{\vh_j^{(t)}:a_j\in\cN_i^{(t)}\}\right).
\]

### 公式 6：final decision

\[
\hat{y}=a_d\left(x,\{\vh_i^{(\T)}\}_{i=1}^{N}\right).
\]

### 公式 7：reward

\[
\cR(x,y)=\operatorname{Eval}(\hat{y},y).
\]

### 公式 8：优化目标

\[
\max_\theta
\mathbb{E}_{(x,y)\sim\cD,\{\cE^{(t)}\}\sim\pi_\theta}
\left[
\cR(x,y)-\lambda\sum_{t=1}^{\T}C(\cE^{(t)})
\right].
\]

---

## 8. 可直接转成 LaTeX 的段落骨架

下面是后续改写 `3_problem.tex` 时可以采用的段落安排。

```text
Opening:
We formulate LLM-based multi-agent collaboration as a state-aware sparse communication topology learning problem...

Agents and states:
Let D be a dataset of query-answer pairs. Let A={a_1,...,a_N} be role-specialized LLM agents. Each agent maintains a round-dependent thought state h_i^(t)...

Communication space:
Define a candidate directed edge space Omega. An edge a_j -> a_i is an information-access channel allowing receiver a_i to condition on sender a_j's thought...

State-aware routing:
At each round, a routing policy pi_theta selects a sparse active edge set E^(t) conditioned on x and H^(t), inducing G^(t)...

Topology-faithful propagation:
Given E^(t), agent a_i may only access active in-neighbors N_i^(t). Its next state is updated from its own state and admissible neighbor states...

Decision and feedback:
After T rounds, decision agent a_d produces y_hat. The system receives task-level utility R(x,y), without edge-level labels or intermediate supervision...

Objective and challenge:
The objective is to maximize expected utility under communication cost. Since LLM reasoning and edge selection are non-differentiable, the routing policy must be learned from sampled trajectories and final feedback...

Design requirements:
This formulation induces three requirements: state-aware sparse activation, topology-faithful propagation, and feedback-guided structural optimization.
```

---

## 9. 最终检查清单

后续真正改写 `paper/sections/3_problem.tex` 时，可按下面清单检查：

- [ ] 是否先定义了 `x,y,\cD,\hat{y}`？
- [ ] 是否明确 `\cA` 中 agents 是 role-specialized black-box reasoning operators？
- [ ] 是否定义了 `\vh_i^{(t)}` 和 `\mathbf{H}^{(t)}`？
- [ ] 是否把 edge `a_j\rightarrow a_i` 解释为 information-access / expertise-transfer channel？
- [ ] 是否说明 `\cE^{(t)}` 依赖 `x` 和当前 thought states，而不是固定拓扑？
- [ ] 是否定义了 `\cN_i^{(t)}` 作为 hard information-access boundary？
- [ ] 是否避免让 inactive edges 仍然进入 aggregation context？
- [ ] 是否用抽象 `\Phi` / `\phi` 表示状态更新，而不是提前展开 Method？
- [ ] 是否定义了 final reward 且说明只有 task-level feedback？
- [ ] 是否给出了 accuracy/utility 与 communication cost 的统一目标？
- [ ] 是否说明 black-box LLM + discrete topology 导致不能普通端到端反传？
- [ ] 是否自然引出 `SATA`、`Topology-Faithful Global Message Propagation`、`Feedback-Guided Structural Policy Optimization`？

---

## 10. 一句话总结

`Problem Formulation` 最好采用参考论文中“图结构定义 → 通信协议定义 → topology design/optimization objective”的写法，而不是写成方法预告。本文最终应被表述为一个清晰的抽象问题：**在只有最终任务反馈的黑盒 LLM 多智能体系统中，学习一个随推理状态变化的稀疏通信拓扑，并让该拓扑真实约束消息传播，从而在通信成本受限的条件下提升最终答案质量。**
