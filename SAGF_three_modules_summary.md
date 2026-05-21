# SAMAS 三个核心模块总结

本文档总结论文当前框架 `SAMAS`（**State-Aware Multi-Agent Communication Topology via Global Message Propagation**）的三个核心模块。`SAMAS` 的总体目标是：在 LLM-based multi-agent collaboration 中，根据当前推理状态动态构建稀疏通信拓扑，并通过全局消息传播让该拓扑真实约束信息流，最后利用下游正确性反馈优化拓扑选择策略。

三个核心模块为：

1. `SATA`：State-Aware Topology Activation
2. `Topology-Faithful Global Message Propagation`：拓扑忠实的全局消息传播
3. `Feedback-Guided Structural Policy Optimization`：反馈引导的结构策略优化

它们分别回答三个问题：

| 模块 | 核心问题 | 作用 |
|---|---|---|
| `SATA` | 当前推理状态下，信息应该从哪里流向哪里？ | 为每一轮推理激活少量有价值的通信边 |
| `Topology-Faithful Global Message Propagation` | 选出的边如何真正约束消息传播？ | 在全局传播中严格遵守激活拓扑，保证消息访问与图结构一致 |
| `Feedback-Guided Structural Policy Optimization` | 通信拓扑如何从最终结果中学习？ | 将最终正确性转化为结构策略信号，优化离散边选择 |

整体上，`SAMAS` 不是预设固定拓扑，也不是把图仅作为可视化结构，而是把多智能体协作建模为一个**状态感知、稀疏、可执行、可优化**的通信拓扑学习系统。

---

## 1. 总体框架：SAMAS 的基本思想

LLM 多智能体系统通常由多个角色智能体组成，例如：

- `MathSolver`
- `Inspector`
- `MathematicalAnalyst`
- `ProgrammingExpert`
- `Critic`
- `Doctor`
- `Lawyer`
- `KnowledgeableExpert`

传统多智能体通信方式常见问题包括：

1. **固定拓扑不够灵活**  
   如 `chain`、`tree`、`star`、`full graph`，通信模式在推理前就确定，不能随推理过程变化。

2. **全连接通信成本高**  
   每个 agent 都读取所有其他 agent 的输出，会造成 token 浪费、信息噪声和冗余推理。

3. **局部聚合容易碎片化**  
   如果只做一跳局部消息聚合，agent 之间缺乏全局协调，难以形成一致的推理轨迹。

4. **拓扑缺少结果反馈驱动**  
   很多通信图是人工设定或一次性生成，不能根据“答对/答错”的下游表现持续优化。

`SAMAS` 的核心思路是：

> 对每一轮推理，根据 query、角色信息和当前 agent thought states 动态激活少量通信边；然后通过 global message propagation 严格按照这些边传播信息；最后用最终正确性反馈优化通信拓扑策略。

一个典型推理流程如下：

```text
Input query x
   ↓
每个 agent 生成当前轮 private thought h_i^(t)
   ↓
SATA 根据 query、角色、当前 reasoning states 计算边分数
   ↓
Top-K Gumbel / deterministic Top-K 激活稀疏通信图 E^(t)
   ↓
Topology-Faithful Global Message Propagation 按 E^(t) 聚合消息
   ↓
每个 agent 更新自己的 thought / answer
   ↓
多轮重复
   ↓
Decision agent 输出最终答案
   ↓
Feedback-Guided Structural Policy Optimization 根据正确性更新路由策略
```

因此，`SAMAS` 的关键不是“生成一张图”，而是让通信拓扑在推理过程中成为可执行的信息流控制机制。

---

## 2. 模块一：State-Aware Topology Activation (`SATA`)

### 2.1 模块定位

`SATA` 在 `SAMAS` 中更适合被表述为 **State-Aware Topology Activation**，即“状态感知拓扑激活”。

这个名字的重点不在于重新设计一个新的算法流程，而在于更准确地概括该模块在整体框架中的作用：

> 给定一组已有 agent，`SATA` 根据当前 query、角色关系和当前 reasoning states，从候选通信边中激活一小部分最有价值的边，从而形成当前轮可执行的 sparse communication topology。

因此，`SATA` 的侧重点应从“一个抽象的 graph architecture”转向“一个 state-aware edge activation mechanism”。具体计算方式仍然和原来一致：先对候选边打分，再转成激活概率，最后通过 Top-K Gumbel / Top-K 选择得到硬稀疏通信图。

---

### 2.2 模块目标

`SATA` 的目标是学习一个**状态感知的拓扑激活器**。

它回答的问题是：

> 在当前 query、当前推理轮次和当前 agent thought states 下，哪些 agent-to-agent communication edges 应该被激活？

也就是说，`SATA` 不只是根据输入问题静态选边，还根据每个 agent 在当前轮已经生成的中间思考动态调整拓扑。这样，同一道题在不同推理阶段可以激活不同通信边。

这种命名方式更贴合 `SAMAS` 的主线：

- `State-Aware`：边选择依赖当前 reasoning states；
- `Topology`：模块输出的是 agent 间通信拓扑；
- `Activation`：模块不是生成所有可能边，而是从候选边中激活少量有效边。

---

### 2.3 输入与输出

#### 输入

`SATA` 的输入包括：

1. 输入 query：

\[
x
\]

2. agent 集合：

\[
\mathcal A = \{a_1, a_2, \ldots, a_N\}
\]

3. 每个 agent 的角色嵌入：

\[
z_i
\]

4. 候选通信边集合：

\[
\Omega \subseteq \mathcal A \times \mathcal A
\]

5. 当前轮 agent thought states：

\[
h_i^{(t)}
\]

其中 \(h_i^{(t)}\) 表示 agent \(a_i\) 在第 \(t\) 轮生成的 private thought。

#### 输出

`SATA` 输出当前轮激活的稀疏通信边集合：

\[
\mathcal E^{(t)} \subseteq \Omega
\]

并形成当前轮通信图：

\[
\mathcal G^{(t)} = (\mathcal A, \mathcal E^{(t)})
\]

---

### 2.4 边打分函数

对于候选边：

\[
e = (a_j \rightarrow a_i)
\]

`SATA` 计算其结构效用分数：

\[
u_\theta^{(t)}(e;x)
=
\Gamma_\theta(q_x, z_j, z_i, s_j^{(t)}, s_i^{(t)})
+
\beta_e
+
\lambda_s \phi(e)
+
\rho_i
\]

其中：

| 符号 | 含义 |
|---|---|
| \(q_x\) | query embedding |
| \(z_j\) | sender agent 的角色嵌入 |
| \(z_i\) | receiver agent 的角色嵌入 |
| \(s_j^{(t)}\) | sender 当前 thought state 的嵌入 |
| \(s_i^{(t)}\) | receiver 当前 thought state 的嵌入 |
| \(\beta_e\) | 边级长期偏置，记录边的历史有效性 |
| \(\phi(e)\) | 角色亲和度或互补性先验 |
| \(\rho_i\) | 接收端负载调节项，用于防止所有边都指向少数 agent |

这里最关键的是：

> `SATA` 的边分数不是静态的，而是依赖当前轮 agent 的实际 reasoning states。

因此，通信拓扑会随推理进程变化，而不是固定在推理开始前。

---

### 2.5 从边分数到激活概率

边分数通过 sigmoid 转换成激活概率：

\[
p_\theta(e \mid x, h^{(t)}) = \sigma(u_\theta^{(t)}(e;x))
\]

这个概率表示：

> 在当前 query 和当前 agent states 下，边 \(e\) 应该被激活的倾向。

实际传播时不使用 dense probability weighting，而是生成 hard sparse graph，使信息访问受到明确拓扑约束。

---

### 2.6 Top-K Gumbel 稀疏激活

训练阶段，为了探索不同拓扑，使用 Gumbel 噪声做 Top-K 采样：

\[
\mathcal E_{route}^{(t)}
=
\operatorname{TopK}_{e \in \Omega_r}
\left(u_\theta^{(t)}(e;x)+g_e; K\right),
\quad
 g_e \sim \operatorname{Gumbel}(0,\tau)
\]

然后加上稳定 readout 边：

\[
\mathcal E^{(t)} = \mathcal E_{readout} \cup \mathcal E_{route}^{(t)}
\]

这里：

- `Top-K` 保证通信稀疏；
- `Gumbel` 噪声提供结构探索；
- `temperature` 控制探索强度；
- `readout edges` 保证最终 decision agent 能够获得必要信息。

---

### 2.7 SATA 的核心贡献

`SATA` 的贡献可以概括为四点：

1. **状态感知拓扑激活**  
   当前轮 agent thought states 会影响边选择，使拓扑随推理过程演化。

2. **稀疏边选择**  
   只激活 Top-K 边，避免全连接通信的 token 浪费和信息噪声。

3. **角色—状态联合建模**  
   路由器同时考虑 sender / receiver 的角色嵌入和当前 reasoning states。

4. **MoE-style edge routing**  
   借鉴 Mixture-of-Experts 的 gating 思想，把 agent 看作专家，把边选择看作专家间通信路由。

---

## 3. 模块二：Topology-Faithful Global Message Propagation

### 3.1 模块定位

`Topology-Faithful Global Message Propagation` 可以理解为“拓扑忠实的全局消息传播”。

这个名字的重点不在于改变原来的传播计算方式，而在于更准确地强调该模块在 `SAMAS` 中的作用：

> `SATA` 负责激活通信拓扑，`Topology-Faithful Global Message Propagation` 负责让这个拓扑在消息传播中被严格执行。

因此，模块二的侧重点应从一般性的 “circuit-aware” 转向更明确的 “topology-faithful”：

- `Topology-Faithful`：消息访问必须忠实于当前激活图，不能越过未激活边；
- `Global`：传播过程在整张激活图上统一协调，而不是每个 agent 孤立拼接局部上下文；
- `Message Propagation`：该模块真正改变 agent 的下一轮 reasoning state。

---

### 3.2 模块目标

`Topology-Faithful Global Message Propagation` 的目标是：

> 让 `SATA` 选出来的通信图真正约束信息流，而不是只作为可视化或后处理结构。

如果 `SATA` 选择了一条边：

\[
a_j \rightarrow a_i
\]

那么 agent \(a_i\) 才能读取 agent \(a_j\) 的 thought。

如果这条边没有被激活，那么 \(a_i\) 不能访问 \(a_j\) 的信息。

这使得通信拓扑具有实际因果作用：图中每一条边都对应真实的信息访问权限，每一条未激活边都对应真实的信息屏蔽。

---

### 3.3 为什么需要这个模块

如果只有 `SATA`，但消息聚合仍然是全连接或无约束的，那么问题是：

> 模型虽然学了一张图，但所有 agent 实际上仍能看到所有消息。

这样拓扑就只是“表面结构”，不会真正影响推理过程。

`Topology-Faithful Global Message Propagation` 解决这个问题：

- `SATA` 负责决定哪些边被激活；
- propagation 模块负责严格按照这些边传播消息；
- global processing 负责在整张激活图上协调信息流；
- topology-faithful mask 保证未激活边不会泄露信息。

---

### 3.4 激活邻居集合

对于每个 agent \(a_i\)，当前轮可读取的 in-neighbors 定义为：

\[
\mathcal N_i^{(t)}
=
\{a_j \mid (a_j \rightarrow a_i) \in \mathcal E^{(t)}\}
\]

这表示：

> agent \(a_i\) 在第 \(t\) 轮只能读取来自 \(\mathcal N_i^{(t)}\) 的消息。

这里的 \(\mathcal N_i^{(t)}\) 就是 topology-faithful propagation 的访问边界：不在这个集合中的 agent，即使存在输出 thought，也不会进入 \(a_i\) 的上下文。

---

### 3.5 消息构造

对于每条激活边：

\[
a_j \rightarrow a_i
\]

构造一条有向消息：

\[
m_{j \rightarrow i}^{(t)}
=
\operatorname{Msg}_{j \rightarrow i}(x, h_j^{(t)}, h_i^{(t)})
\]

其中：

- \(h_j^{(t)}\)：发送者当前 thought；
- \(h_i^{(t)}\)：接收者当前 thought；
- \(x\)：原始 query。

agent \(a_i\) 可访问的消息集合是：

\[
\mathcal M_i^{(t)}
=
\{m_{j \rightarrow i}^{(t)} \mid a_j \in \mathcal N_i^{(t)}\}
\]

也就是说，消息不是从所有 agent 中统一拼接，而是只从激活入邻居中构造。

---

### 3.6 拓扑忠实聚合

接着，系统对允许进入 \(a_i\) 的消息做聚合：

\[
\mathbf a_i^{(t)}
=
\operatorname{Agg}(x, h_i^{(t)}, \mathcal M_i^{(t)}; \mathcal G^{(t)})
\]

这里的关键是：

> 聚合函数不仅看消息内容，还知道当前激活图 \(\mathcal G^{(t)}\)，因此是 topology-constrained aggregation。

普通全连接聚合中：

\[
\mathcal M_i^{(t)} = \{h_j^{(t)} \mid j \neq i\}
\]

每个 agent 几乎看到所有其他 agent 的信息。

而在 `SAMAS` 中：

\[
\mathcal M_i^{(t)} = \{h_j^{(t)} \mid (a_j \rightarrow a_i) \in \mathcal E^{(t)}\}
\]

消息访问受到 hard topology constraint。

---

### 3.7 状态更新

聚合后，agent 用当前 thought 和聚合信息更新状态：

\[
h_i^{(t+1)}
=
\operatorname{Prop}(x, h_i^{(t)}, \mathbf a_i^{(t)})
\]

这一步相当于：

> agent 基于自己的原始思考和被允许读取的邻居消息，形成下一轮更强的推理状态。

也就是说，拓扑不仅决定“谁能看谁”，还进一步影响下一轮 reasoning state 的演化。

---

### 3.8 Global Message Propagation 的含义

这里的 `global` 不表示全连接，而表示：

> 系统在图级别统一处理所有 agent 的消息传播，而不是每个 agent 孤立做局部拼接。

它有两个优点：

1. **全局协调**  
   聚合器可以看到整张激活图的结构，知道哪些 agent 能读哪些信息。

2. **拓扑忠实传播**  
   即使在图级别统一处理，也不会突破 `SATA` 选出的 in-neighbor mask。

因此，global message propagation 既避免了全连接噪声，又避免了纯局部聚合的信息碎片化。

---

### 3.9 该模块的核心贡献

`Topology-Faithful Global Message Propagation` 的贡献是：

1. **让拓扑可执行**  
   被选中的边决定实际信息流。

2. **避免伪拓扑**  
   图不是展示用，而是直接控制谁能读取谁的 thought。

3. **保证拓扑忠实性**  
   聚合和状态更新严格遵守激活边，不让未激活边参与上下文构造。

4. **提升图级证据协调**  
   聚合过程考虑整张通信 topology，使多 agent 推理更有结构。

---

## 4. 模块三：Feedback-Guided Structural Policy Optimization

### 4.1 模块定位

`Feedback-Guided Structural Policy Optimization` 可以理解为“反馈引导的结构策略优化”。

这个名字的重点不在于改变原来的训练方式，而在于更准确地强调该模块在 `SAMAS` 中的作用：

> `SATA` 负责激活拓扑，`Topology-Faithful Global Message Propagation` 负责执行拓扑，而 `Feedback-Guided Structural Policy Optimization` 负责根据最终答案结果反过来优化拓扑选择策略。

因此，模块三的侧重点应从一般性的 “communication graph optimization” 转向更明确的 “feedback-guided structural policy learning”：

- `Feedback-Guided`：优化信号来自最终正确性反馈，而不是人工标注的最优边；
- `Structural Policy`：每一轮被激活的通信边集合被看作离散结构动作；
- `Optimization`：通过策略梯度、稀疏正则和负载均衡正则更新路由器。

---

### 4.2 模块目标

`Feedback-Guided Structural Policy Optimization` 的目标是训练 `SATA`。

它回答的问题是：

> 通信拓扑中的边选择是离散的，且 LLM agent 通常是黑盒，如何根据最终结果优化这些边？

由于边选择是离散动作，无法直接对最终答案做常规反向传播。因此，`SAMAS` 把通信拓扑选择看作一个结构策略：

\[
\pi_\theta(\mathcal E^{(t)} \mid x, h^{(t)})
\]

每一轮被激活的边集合就是一次结构动作。

---

### 4.3 结果级 reward

系统执行完整多轮推理后，得到最终答案：

\[
\hat y
\]

然后 evaluator 返回结果级 reward：

\[
\mathcal R(x,y)=\mathbb 1[\hat y = y]
\]

也就是说：

- 答对：reward = 1；
- 答错：reward = 0。

这个 reward 不评价每条边，也不评价每个中间 thought，而是评价整个通信结构最终是否帮助系统答对。

这正是 `Feedback-Guided` 的含义：通信拓扑不是由人工边标签监督，而是由最终任务表现提供延迟反馈。

---

### 4.4 REINFORCE-style 策略梯度

由于拓扑选择是离散的，使用 REINFORCE-style objective：

\[
\mathcal L_{pg}
=
-
\mathbb E_{(x,y)\sim \mathcal D}
\left[
\mathcal R(x,y)
\sum_{t=1}^{T}
\log \pi_\theta(\mathcal E_{route}^{(t)} \mid x, h^{(t)})
\right]
\]

这个公式的直观含义是：

- 如果某次 communication circuit 最终答对，则提高这些边组合未来被采样的概率；
- 如果最终答错，则这些边不会被强化；
- 多轮推理中，每一轮的路由选择都会被最终结果赋予 credit。

因此，该模块实现了：

> 从最终正确性到通信拓扑的延迟反馈学习。

---

### 4.5 稀疏正则

只用 reward 训练可能导致一个问题：

> 模型为了提高正确率，倾向于打开越来越多的边，最后退化成近似全连接。

因此加入稀疏正则：

\[
\mathcal L_{sparse}
=
\sum_{e \in \Omega_r}p_\theta(e \mid x,h^{(t)})^2
\]

作用是：

- 惩罚整体边激活概率过高；
- 鼓励只打开少量必要边；
- 降低 token 成本；
- 减少无关信息干扰。

---

### 4.6 负载均衡正则

另一个问题是 routing collapse：

> 大量边都指向少数几个 agent，导致部分 agent 被过度使用，其他 agent 被忽略。

因此加入负载均衡项：

\[
\mathcal L_{balance}
=
\operatorname{Var}_{a_i \in \mathcal A}(d_i^{(t)})
\]

其中：

\[
d_i^{(t)}
=
\sum_{(a_j \rightarrow a_i) \in \mathcal E^{(t)}}
p_\theta(a_j \rightarrow a_i \mid x,h^{(t)})
\]

它惩罚各 agent 的 incoming load 方差过大。

作用是：

- 防止所有信息都流向同一个 agent；
- 鼓励更多专家参与；
- 提高协作稳定性；
- 保持多智能体系统的角色多样性。

---

### 4.7 总体优化目标

最终训练目标为：

\[
\mathcal L
=
\mathcal L_{pg}
+
\alpha_1\mathcal L_{sparse}
+
\alpha_2\mathcal L_{balance}
\]

其中：

| 项 | 作用 |
|---|---|
| \(\mathcal L_{pg}\) | 强化能产生正确答案的 communication circuit |
| \(\mathcal L_{sparse}\) | 控制边数量，降低冗余通信 |
| \(\mathcal L_{balance}\) | 防止路由集中到少数 agent |
| \(\alpha_1\) | 稀疏性权重 |
| \(\alpha_2\) | 负载均衡权重 |

---

### 4.8 该模块的核心贡献

`Feedback-Guided Structural Policy Optimization` 的贡献是：

1. **让拓扑从最终结果中学习**  
   不需要人工标注最优通信图。

2. **适合黑盒 LLM agent**  
   不要求对 LLM 内部反向传播。

3. **支持离散结构动作**  
   每轮通信边集合是 hard structural action，而不是软权重。

4. **兼顾准确率与通信效率**  
   reward 追求正确性，sparse regularization 控制成本。

5. **提升协作稳定性**  
   balance regularization 防止少数 agent 过载。

---

## 5. 三个模块如何协同工作

三个模块不是独立堆叠，而是形成闭环：

```text
SATA 选择通信边
   ↓
Topology-Faithful Global Message Propagation 按边传播消息
   ↓
Decision agent 产生最终答案
   ↓
Evaluator 给出正确性 reward
   ↓
Feedback-Guided Structural Policy Optimization 更新 SATA
   ↓
下一批样本中生成更好的通信边
```

更形式化地说：

1. 第 \(t\) 轮 agent 生成当前 thought：

\[
h_i^{(t)} = a_i(x, h_i^{(t-1)})
\]

2. `SATA` 根据 query、角色和 thought states 采样通信图：

\[
\mathcal E^{(t)} \sim \pi_\theta(\cdot \mid x, \{h_i^{(t)}\}_{i=1}^{N})
\]

3. propagation 按照激活图聚合消息：

\[
\mathbf a_i^{(t)}
=
\operatorname{Agg}(x,h_i^{(t)},\{h_j^{(t)}:(a_j\rightarrow a_i)\in\mathcal E^{(t)}\})
\]

4. agent 更新状态：

\[
h_i^{(t+1)} = \operatorname{Prop}(x,h_i^{(t)},\mathbf a_i^{(t)})
\]

5. 最终输出：

\[
\hat y = a_d(x,\{h_i^{(T)}\})
\]

6. 用 reward 更新结构策略：

\[
\theta \leftarrow \theta - \eta \nabla_\theta \mathcal L
\]

---

## 6. 与其他拓扑方法的区别

### 6.1 与固定拓扑方法的区别

固定拓扑方法如：

- `Chain`
- `Tree`
- `Star`
- `Full Graph`

这些方法的通信结构在推理前就确定，不能根据当前 reasoning state 变化。

`SAMAS` 的区别是：

- 每个 query 可以有不同拓扑；
- 每一轮可以重新路由；
- 当前 agent thought states 会影响边选择；
- 被激活的拓扑会真实约束消息访问。

---

### 6.2 与模板剪枝方法的区别

模板剪枝方法通常从一个大图开始，学习删掉部分边或 agent。

`SAMAS` 虽然也有候选边集合 \(\Omega\)，但重点不是剪枝已有模板，而是：

> 在推理过程中根据当前状态激活 communication circuit。

因此它更像 routing policy，而不是一次性 pruning。

---

### 6.3 与 ARG-DESIGNER 的区别

`ARG-DESIGNER` 主要解决：

> 根据输入问题从角色池中生成 agent 节点和通信边。

它关注的是：

- 需要几个 agent；
- 每个 agent 是什么角色；
- 生成一张完整协作图。

`SAMAS` 主要解决：

> 给定一组 agent，推理过程中哪些通信边应该被激活，以及这些边如何约束消息传播。

因此可以总结为：

| 方法 | 重点 |
|---|---|
| `ARG-DESIGNER` | 自动组队和生成协作图 |
| `SAMAS` | 多轮推理中按当前状态动态路由通信边 |

二者可以互补：

1. 用 `ARG-DESIGNER` 选择 agent 集合；
2. 用 `SAMAS` 在这些 agent 之间做 state-aware round-level routing。

---

## 7. 可以在论文中强调的创新点

三个模块组合起来，可以强调以下 novelty：

### 7.1 State-aware round-level topology adaptation

不是只在推理前生成一张静态图，而是在每一轮根据 agent 当前 thought states 重新路由：

\[
\mathcal E^{(t)} = f_\theta(x, \{h_i^{(t)}\})
\]

这使拓扑随推理过程演化。

---

### 7.2 Topology-faithful global message propagation

拓扑不是后处理分析工具，而是实际约束消息访问：

\[
a_i \text{ can read } a_j \iff (a_j\rightarrow a_i)\in\mathcal E^{(t)}
\]

这保证了 learned topology 的因果作用。

---

### 7.3 Feedback-guided communication learning

不需要人工标注最优拓扑，而是通过最终 correctness 训练通信策略：

\[
\mathcal R(x,y)=\mathbb 1[\hat y=y]
\]

这使通信结构可以从真实表现中优化。

---

### 7.4 Sparse and balanced communication

通过 `Top-K`、稀疏正则和负载均衡项，系统避免：

- 全连接冗余；
- token 成本过高；
- routing collapse；
- 少数 agent 过载。

---

## 8. 推荐论文表述

可以在方法总览中这样写：

> We propose SAMAS, a state-aware multi-agent communication topology approach via global message propagation for LLM-based multi-agent reasoning. SAMAS consists of three tightly coupled components. First, SATA scores candidate agent-to-agent channels using query, role, and current reasoning-state embeddings, and activates sparse communication circuits through Top-K Gumbel routing. Second, topology-faithful global message propagation enforces the activated topology as a hard information-flow constraint, ensuring that agents only aggregate messages from admissible in-neighbors. Third, feedback-guided structural policy optimization treats the selected communication circuits as discrete structural actions and optimizes the router from downstream correctness with sparsity and load-balancing regularization. Together, these modules enable communication topology to evolve across reasoning rounds while remaining sparse, executable, and outcome-driven.

中文解释：

> SAMAS 由三个紧密关联的模块组成。首先，SATA 根据 query、角色和当前 reasoning state 对候选 agent-to-agent 通道打分，并通过 Top-K Gumbel 路由激活稀疏 communication circuit。其次，拓扑忠实全局消息传播把激活拓扑作为硬信息流约束，保证 agent 只能聚合来自允许入邻居的消息。最后，反馈引导的结构策略优化把 communication circuit 看作离散结构动作，并通过下游正确性、稀疏正则和负载均衡正则训练路由器。三者共同实现了跨推理轮次演化、稀疏、可执行、结果驱动的多智能体通信拓扑。

---

## 9. 最简总结

`SAMAS` 的三个模块可以压缩成一句话：

> `SATA` 决定每轮谁和谁通信，`Topology-Faithful Global Message Propagation` 保证这些通信边真实控制信息流，`Feedback-Guided Structural Policy Optimization` 则根据最终正确性反过来训练通信边选择策略。

更学术一点：

> SAMAS learns state-aware sparse communication circuits for LLM-based multi-agent systems, executes them through topology-faithful global message propagation, and optimizes them with feedback-guided structural policy gradients.
