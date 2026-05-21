# 摘要重写逻辑结构

本文档用于指导 `paper/sections/0_abstract.tex` 的摘要重写。目标不是简单压缩现有摘要，而是把摘要组织成更清晰的论文叙事：先说明多智能体通信拓扑为什么重要，再指出现有方法的关键缺口，随后突出 `\samas{}` 的核心机制与可验证证据。

## 1. 参考论文摘要的共同写法

四篇参考论文的摘要基本遵循同一条主线：

1. **背景定位**：LLM-based multi-agent systems 已成为解决复杂任务的重要范式。
2. **关键变量**：系统效果高度依赖 communication topology / collaboration graph。
3. **现有缺口**：已有方法存在固定拓扑、模板依赖、静态学习、顺序约束、环境不适应或联合优化困难等问题。
4. **方法转折**：用 “To address these limitations / To overcome ... / Based on these insights, we propose ...” 引出方法。
5. **机制压缩**：用 1-2 句解释方法如何工作，而不是展开所有公式。
6. **实验支撑**：用具体 benchmark 和主要发现证明方法有效。
7. **影响收束**：强调方法带来的设计能力、效率、鲁棒性、可解释性或适应性。

可借鉴的摘要节奏：

- **MPAS**：背景 → 顺序 DAG 约束 → node-wise message passing → 聚合器/连接优化 → 具体效率与鲁棒性结果。
- **ARG-Designer**：MAS 拓扑重要 → 模板图修改受限 → 重构为自回归图生成 → 同时决定 agent 数量、角色和边 → 性能/效率/扩展性。
- **CARD**：拓扑影响有效性与鲁棒性 → 静态拓扑忽略环境变化 → 条件图生成与环境信号 → 多 benchmark 鲁棒性。
- **Mass**：prompt 与 topology 都重要 → 设计空间复杂 → 分阶段优化 → 实验优越与设计原则。

## 2. 当前摘要需要强化的点

现有摘要已经覆盖了 `\samas{}`、`\sata{}`、Top-$K$ Gumbel sampling、topology-faithful propagation 和 feedback-guided optimization，但存在三个可改进方向：

1. **问题焦点可以更尖锐**
   - 现在同时说了 static topology、template topology、over-connected propagation、local fragmentation。
   - 建议聚焦为一句主矛盾：现有拓扑常在交互前固定，且生成的拓扑没有被严格执行为消息访问约束。

2. **方法叙事可以更像一个闭环**
   - 推荐使用：`generate -- activate -- propagate -- decide`。
   - 这样比罗列模块更容易让读者理解 `\samas{}` 的工作流程。

3. **实验表述需要更审慎**
   - 当前实验能支持：二值正确性反馈可以训练离散路由；学到的拓扑有结构性和可解释性；GSM8K/MATH 上损失显著下降。
   - 暂不宜强说：全面超过所有 fixed topology / SOTA baseline，因为论文目前明确缺少 matched ablation。

## 3. 推荐摘要主线

建议采用 7 句左右的结构，每一句承担一个固定功能。

### Sentence 1: 背景与研究对象

功能：把论文放入 LLM-based MAS 与 topology design 的语境。

可写内容：

> LLM-based multi-agent systems improve complex reasoning by distributing problem solving across role-specialized agents, but their effectiveness depends critically on how agents communicate.

重点：
- 提到 `role-specialized agents`。
- 提到 `communication topology` 是关键变量。

### Sentence 2: 现有方法的核心问题

功能：给出明确 gap，而不是泛泛说 “existing methods are limited”。

可写内容：

> Existing topology designs are often fixed before interaction or learned as template modifications, making information flow insensitive to agents' evolving reasoning states.

可加第二层 gap：

> Moreover, generated or weighted edges are not always enforced as hard constraints on message access, weakening the connection between topology design and actual propagation.

重点：
- `state-insensitive topology`
- `topology-agnostic propagation`
- `dense/noisy vs. local/fragmented` 可放在下一句或合并。

### Sentence 3: 方法总述

功能：一句话提出 `\samas{}`，并说明它解决什么。

可写内容：

> We propose `\samas{}`, a state-aware multi-agent communication framework that learns sparse, executable communication circuits and performs topology-faithful global message propagation.

重点：
- `state-aware`
- `sparse executable communication circuits`
- `topology-faithful global message propagation`

### Sentence 4: 机制 1：动态激活拓扑

功能：解释 `\sata{}`，但不要堆太多公式术语。

可写内容：

> At each reasoning round, `\sata{}` scores candidate agent-to-agent channels from query, role, and current thought-state representations, and activates a sparse graph through Top-$K$ Gumbel sampling.

重点：
- `round-level`
- `role--state embeddings`
- `Top-$K$ Gumbel sampling`
- 不必展开 `MoE-style router` 的全部细节，可用 `MoE-style` 修饰。

### Sentence 5: 机制 2：拓扑忠实传播与优化

功能：说明拓扑不是装饰，而是执行约束；再说明如何训练。

可写内容：

> The activated graph is then used as a hard information-access boundary: each agent aggregates only admissible messages from active in-neighbors, while task-level correctness feedback updates the structural routing policy with sparsity and load-balancing regularization.

重点：
- `hard information-access boundary`
- `active in-neighbors`
- `task-level correctness feedback`
- `sparsity and load balancing`

### Sentence 6: 实验结果

功能：用保守但有力的证据支撑。

可写内容：

> On GSM8K and MATH, `\samas{}` achieves 96.66% and 95.50% accuracy with more than 45x training-loss reduction, showing that final-answer feedback can provide an effective signal for discrete topology learning.

可补充 MMLU：

> On MMLU, it scales to a 9-agent heterogeneous setting and reveals structured cross-domain communication patterns despite a noisier optimization landscape.

重点：
- 强调 “feedback can train routing”。
- MMLU 不要写成 “显著提升”，而写成 “scales / reveals structured patterns”。

### Sentence 7: 贡献收束

功能：用一条影响性总结结尾。

可写内容：

> These results suggest that state-aware, topology-constrained propagation offers a practical path toward adaptive and interpretable LLM-based multi-agent collaboration.

重点：
- `adaptive`
- `interpretable`
- `topology-constrained collaboration`

## 4. 推荐摘要骨架

可以按下面的段落逻辑写成一个连续英文摘要：

```text
[Background] LLM-based multi-agent systems ... communication topology ...
[Gap] However, existing topology designs ... fixed/template/static ... evolving reasoning states ... topology not enforced during propagation ...
[Method] We propose \samas{}, ... state-aware ... sparse executable communication circuits ...
[Mechanism A] At each round, \sata{} ... role--state embeddings ... Top-K Gumbel ...
[Mechanism B] The activated graph ... hard information-access boundary ... active in-neighbors ... feedback-guided policy optimization ...
[Evidence] On GSM8K and MATH ... 96.66%, 95.50%, >45x loss reduction ... MMLU ... structured 9-agent topology ...
[Takeaway] These findings ... adaptive, interpretable, topology-faithful MAS communication ...
```

建议长度：
- NeurIPS/ICLR 风格：150-220 words。
- AAAI 风格：180-250 words。
- 如果摘要字数有限，优先保留：gap、`\samas{}`、`\sata{}`、topology-faithful propagation、GSM8K/MATH 结果。

## 5. 三种可选组织方案

### 方案 A：问题缺口优先型

适合当前论文，因为方法动机依赖“静态拓扑 + 拓扑不执行”这个 gap。

结构：

1. MAS 依赖通信拓扑。
2. 现有拓扑固定或模板化，不能适应 agent state。
3. 拓扑与传播脱节，导致 dense noise 或 fragmented evidence。
4. 提出 `\samas{}`。
5. 解释 `\sata{}` + topology-faithful propagation + feedback optimization。
6. 报告结果与拓扑发现。
7. 总结 adaptive/interpretable collaboration。

优点：审稿人容易看到 gap 与方法之间的对应关系。

### 方案 B：方法机制优先型

适合想突出技术新颖性。

结构：

1. 开头直接说：我们研究 state-aware topology learning for LLM-based MAS。
2. 指出现有方法缺少 executable topology。
3. 用 `generate--activate--propagate--decide` 串联方法。
4. 重点写 `\sata{}` 如何激活 sparse circuit。
5. 重点写 propagation 如何严格遵守 active graph。
6. 结果说明该机制可训练且可解释。

优点：方法辨识度高；缺点是背景铺垫稍弱。

### 方案 C：结果证据优先型

适合在实验数字很强时使用，但当前要谨慎。

结构：

1. 从 “final-answer feedback can train discrete communication topology” 切入。
2. 报告 GSM8K/MATH 的 loss reduction 和 accuracy。
3. 回退解释为什么需要这种能力：拓扑固定/传播不忠实。
4. 提出 `\samas{}` 的机制。
5. 用 MMLU 拓扑分析强调可解释性。

优点：摘要有冲击力；缺点是当前缺少 matched ablation，容易被认为 overclaim。除非摘要最后明确写 “demonstrate trainability/interpretable routing” 而不是 “outperform”。

## 6. 当前论文内容映射表

| 摘要位置 | 应放内容 | 当前论文素材 |
|---|---|---|
| 背景 | LLM-based MAS 通过角色专门化解决复杂推理 | Introduction 第 1 段 |
| 关键变量 | communication topology 决定信息流和证据整合 | Introduction 第 2 段 |
| Gap 1 | 固定/模板拓扑不适应 agent evolving states | Introduction 第 3 段 |
| Gap 2 | 生成拓扑与消息传播不严格绑定 | Introduction 第 3 段 |
| Gap 3 | 全连接噪声高，本地聚合证据碎片化 | Introduction 第 3 段 |
| 方法 | `\samas{}`，state-aware topology via global message propagation | Abstract / Method |
| 模块 1 | `\sata{}`，MoE-style role--state router，Top-$K$ Gumbel | Method 4.1 |
| 模块 2 | topology-faithful global message propagation，active in-neighbors | Method 4.2 |
| 模块 3 | feedback-guided structural policy optimization | Method 4.3 |
| 结果 | GSM8K 96.66%，MATH 95.50%，>45x loss reduction | Experiments 5.2 |
| 分析 | MMLU 9-agent structured communication patterns | Experiments 5.3 |
| 边界 | 缺少 fixed topology matched ablation，不能强称全面 SOTA | Experiments 5.2 / Conclusion |

## 7. 可强表述与需保守表述

### 可以相对强表述

- `\samas{}` learns state-aware sparse communication topology.
- `\sata{}` activates round-level communication circuits conditioned on role and thought states.
- The activated topology is enforced as a hard constraint during message propagation.
- Final-answer correctness can serve as a useful feedback signal for discrete topology learning on GSM8K and MATH.
- Learned topologies reveal interpretable role-level communication patterns.

### 需要保守表述

- 不要写 “outperforms all existing methods” 或 “state-of-the-art”，除非补充 matched baseline。
- 不要写 “universally robust” 或 “generalizes across all tasks”。
- MMLU 不要只写 accuracy，最好同时承认 “noisier optimization landscape”。
- 不要暗示 `\samas{}` 已证明 token cost 优于 full connectivity，因为当前文中直接比较留作未来工作。

推荐保守动词：

- `demonstrates`
- `suggests`
- `indicates`
- `provides evidence that`
- `reveals structured patterns`
- `offers a practical path toward`

避免高风险动词：

- `proves`
- `guarantees`
- `consistently outperforms`
- `solves`
- `fully addresses`

## 8. 可直接使用的英文句子槽位

下面不是最终摘要，只是可替换模板。

```text
Large language model (LLM)-based multi-agent systems have become a promising paradigm for complex reasoning by distributing problem solving across role-specialized agents. However, their effectiveness critically depends on the communication topology that determines how intermediate evidence is exchanged and integrated.
```

```text
Existing topology designs are often fixed, template-based, or determined before interaction begins, making information flow insensitive to agents' evolving reasoning states. Moreover, learned or generated edges are not always enforced as executable constraints during message propagation, which can lead to noisy all-to-all fusion or fragmented local aggregation.
```

```text
To address these limitations, we propose \samas{}, a state-aware multi-agent communication approach that learns sparse executable communication circuits and performs topology-faithful global message propagation.
```

```text
At each reasoning round, \sata{} scores candidate agent-to-agent channels using query, role, and current thought-state representations, and activates a sparse topology through Top-$K$ Gumbel sampling.
```

```text
The activated graph then serves as a hard information-access boundary: each agent aggregates only messages from active in-neighbors, while task-level correctness feedback optimizes the structural routing policy with sparsity and load-balancing regularization.
```

```text
Experiments on GSM8K and MATH achieve 96.66% and 95.50% accuracy with more than 45x training-loss reduction, indicating that final-answer feedback can effectively guide discrete topology learning in mathematical reasoning tasks.
```

```text
On MMLU, \samas{} scales to a 9-agent heterogeneous setting and reveals structured cross-domain communication patterns, although optimization becomes noisier in the larger edge space.
```

```text
These findings suggest that state-aware, topology-constrained propagation can make LLM-based multi-agent collaboration more adaptive, interpretable, and faithful to learned communication structure.
```

## 9. 推荐最终写作顺序

如果下一步要正式改写 `0_abstract.tex`，建议按以下顺序操作：

1. 先确定摘要长度目标：150、200 或 250 words。
2. 选用方案 A：问题缺口优先型。
3. 只保留两个 gap：state-insensitive topology 与 topology-agnostic propagation。
4. 用一句话写 `\samas{}`，一句话写 `\sata{}`，一句话写 propagation + optimization。
5. 结果只写最稳的 GSM8K/MATH 数字，MMLU 作为拓扑可解释性补充。
6. 结尾强调 adaptive/interpretable/topology-faithful，而不是 SOTA。

## 10. 建议的一版摘要逻辑压缩版

```text
Background: LLM-based MAS need communication topology for coordinated reasoning.
Gap: Current topologies are fixed/template/static and often not enforced as propagation constraints.
Method: \samas{} learns state-aware sparse executable circuits.
Mechanism: \sata{} activates edges from role--state context; propagation only follows active in-neighbors; correctness feedback optimizes routing.
Evidence: GSM8K/MATH high accuracy and >45x loss reduction; MMLU reveals structured 9-agent communication.
Takeaway: Adaptive and interpretable topology-constrained collaboration.
```
