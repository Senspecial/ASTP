# 第三节（Problem Formulation）怎么写：思考与重构方案

> 目标读者：本文作者本人。本文档只讨论"第三节该承载什么、边界在哪、怎么组织"，不直接改 tex。
> 关联章节：Intro（提出两大痛点）、Sec 4 Method（SATA / 协议 / 优化三模块）。

---

## 0. 一句话结论

第三节当前**内容基本正确、骨架合理**，但存在一个核心问题：**它和第四节（Method）的边界模糊**——把"怎么做"（policy 参数化、REINFORCE、可微正则）的细节提前泄漏到了"问题是什么"里。

第三节应当只回答三件事：
1. **给定什么**（agents、固定候选边空间、黑盒推理算子）；
2. **要决策什么**（每轮的激活边集 \(\cE^{(t)}\)）；
3. **优化什么**（仅靠 task-level 标量反馈学一个稀疏、均衡的路由策略）。

把"用什么网络打分""Gumbel Top-K""可微正则项的具体形式""REINFORCE surrogate"等**全部留给第四节**。

---

## 1. 第三节的定位（它存在的意义）

Problem Formulation 在本文里有三个不可替代的作用：

1. **建立符号系统**：为 Sec 4 所有公式提供 \(\cA, a_i, \vh_i^{(t)}, a_d, \Omega_{\mathrm{agent}}, \cE^{(t)}, \cN_i^{(t)}, \pi_\theta, \cR\) 等记号。
2. **把"多智能体协作"抽象成一个干净的数学问题**：本文的差异化身份 = **在固定候选拓扑上做稀疏路由**（routing on a fixed candidate topology），而不是 from-scratch 生成图。这一框架本身就是贡献的一部分，必须在这里立住。
3. **承接 Intro 的两大痛点、为 Method 的三模块埋好接口**：Intro 说"静态拓扑 + 预设传播"不好 → Sec 3 形式化出"每轮按状态激活 + 沿激活边传播"的问题 → Sec 4 给出具体机制。三者要一一对齐。

**反过来，第三节不应该做的事**：不给策略的网络结构、不写采样算法、不写损失函数的具体项、不下结论说实验好。

---

## 2. 当前版本诊断

### 2.1 优点（保留）
- 开篇把问题拆成 (i) 激活稀疏子图 (ii) 沿激活边传播 (iii) 仅靠下游反馈优化策略——**与 Sec 4 三模块完美对齐**，这是很好的脊柱，务必保留。
- \(\Omega_{\mathrm{agent}}\) 候选边空间 + "edge = information-access channel" 的语义定义清晰、有力。
- 末尾的 **Definition (Sparse Topology Routing)** 显式问题定义很专业，应作为本节高潮。
- Remark（synchronous propagation）与 G-Designer 的对比，点出了本文 formulation 的独特性。

### 2.2 主要问题

**问题 A：Method 细节泄漏（最该改）**
- 3.3 写了 "naturally framing the problem as reinforcement learning"——可以保留（这是在界定问题类别）。
- 但 "We realize the latter two as differentiable regularizers and optimize \(\pi_\theta\) by REINFORCE-style updates" 属于 **how**，是 Sec 4.3 的内容。第三节应只保留一个 forward pointer，不展开。

**问题 B：与 Sec 4 重复**
- 3.2 的 `eq:llm_update`（\(\vh_i^{(t+1)}=a_i(x,\vh_i^{(t)},\{\vh_j^{(t)}\})\)）和 Sec 4.2 的 message-gen / aggregation / update 是同一件事的两个粒度。
- 解决思路：**第三节只给"抽象黑盒算子"层级**（一个 \(a_i(\cdot)\) 把 query+自身+邻居融合成下一步），**第四节才拆成 Msg/Agg/Update 三个具体算子 + GraphTransformer**。要在文字上明确这是"抽象 vs 实例化"的关系（3.2 已有一句 "Sec 4 instantiates them as separate operators"，很好，要强化这种分层意识，避免读者觉得在重复）。

**问题 C：符号衔接**
- 第三节用 \(\Omega_{\mathrm{agent}}\)，第四节用 \(\Omega_{\mathrm{r}}\subseteq\Omega_{\mathrm{agent}}\)（已在 4.1 补定义）。建议第三节在定义候选空间时**预告一句**：候选边里有一部分是 agent↔agent 的可路由边、另有指向决策算子 \(a_d\) 的 readout 边，从而 \(\Omega_{\mathrm{r}}\) 和 \(\cE_{\mathrm{readout}}\) 在 Sec 4 出现时不突兀。
- \(\vh_i^{(t)}\) 被称为 "textual thought state"（是文本/字符串），但 Sec 4 的 \(\Gamma_\theta(\dots,\vh_j,\vh_i)\) 把它当向量用。第三节应点明：**状态本体是文本，策略在其编码（embedding）上打分**，否则 reviewer 会觉得记号矛盾。

**问题 D：Remark 的措辞**
- "synchronous propagation" 是本文 formulation 的**设定/性质**，不是某个 trick。措辞要让它读起来像"我们的问题设定假设逐轮同步传播"，而非"我们的方法做了同步"。

---

## 3. 推荐结构（逐小节）

保持三小节骨架，但重新划定每节的"职责边界"。

### 开篇段（不变，微调）
- 一句话框定：把 MAS 协作建模为**固定候选拓扑上的稀疏路由问题**。
- 保留 (i)(ii)(iii) 三任务列表（对齐 Sec 4 三模块）。
- 可加半句强调"决策变量是每轮的 \(\cE^{(t)}\)，监督信号只有最终答案对错"。

### 3.1 Multi-Agent System and Candidate Topology
**职责：定义静态对象。**
- \(\cD\)、\(\cA=\{a_1..a_N\}\)、黑盒推理算子。
- 明确 \(\vh_i^{(t)}\) 是 **textual** 状态；策略在其 encoding 上运算（补一句）。
- 决策算子 \(a_d\notin\cA\) 与系统答案 \(\hat y\)。
- 候选边空间 \(\Omega_{\mathrm{agent}}\) + edge 语义（保留现有定义，很好）。
- **新增预告**：候选通道分为可路由 agent↔agent 边与指向 \(a_d\) 的 readout 边（为 Sec 4 的 \(\Omega_{\mathrm{r}}/\cE_{\mathrm{readout}}\) 埋接口）。
- 删除这里残留的任何 "from scratch" 重复（全文已说多次）。

### 3.2 Topology-Constrained Communication
**职责：定义"给定一个激活拓扑，信息如何流动"——只到抽象算子层级。**
- 每轮激活边集 \(\cE^{(t)}\)、子图 \(\cG^{(t)}\)、active in-neighbors \(\cN_i^{(t)}\)（保留）。
- 抽象更新 `eq:llm_update`：保留，但**明确标注这是黑盒级抽象**，Sec 4.2 才实例化为 Msg/Agg/Update。
- 最终决策 `eq:final_decision`（保留）。
- Remark（synchronous propagation）：保留，但改成"formulation 设定"口吻。
- **不要**在这里出现任何聚合器/GraphTransformer 字样。

### 3.3 Learning Objective
**职责：定义优化目标——只到"目标函数 + 期望要满足的性质"，不到算法。**
- 高层定义路由策略 \(\pi_\theta\)：一个**条件于 \((x,\mathbf H^{(t)})\) 的、在 \(\Omega_{\mathrm{agent}}\) 上的稀疏子图分布**。——**不写**它怎么参数化。
- 反馈：trajectory-level 标量 reward；指出无 edge-level 监督 → 属于 RL/带延迟反馈的序贯决策问题（保留这层"问题归类"，合理）。
- 目标函数 \(\mathcal J(\theta)\)（保留 `eq:objective`）。
- 三个 desiderata：accuracy / sparsity / balance —— 作为**问题层面的要求**陈述。
- **Definition (Sparse Topology Routing)** 作为收尾高潮（保留）。
- 把 "differentiable regularizers / REINFORCE-style updates" 压成一句 forward pointer：*"We instantiate \(\pi_\theta\) and its outcome-guided optimizer in \Cref{sec:method}."*

---

## 4. 写作原则 / checklist

1. **WHAT 不写 HOW**：出现"网络、采样、Gumbel、损失项形式、EMA"等 = 越界，移到 Sec 4。
2. **抽象 vs 实例化的分层要写明**：每处与 Sec 4 重叠的地方，用一句话点出"此处是抽象定义，Sec X 给出实例"。
3. **记号一次定义、全文复用**：\(\Omega_{\mathrm{agent}}\to\Omega_{\mathrm{r}}\)、\(\cE_{\mathrm{readout}}\)、textual state 的 encoding 都要在第三节埋点。
4. **对齐 Intro 两痛点**：静态拓扑↔"每轮按状态重激活"；预设传播↔"沿激活边、仅取 active in-neighbors"。读者应能把 Intro→Sec3→Sec4 串成一条线。
5. **篇幅**：Problem section 控制在 ~0.75–1 栏，避免与 Method 抢篇幅。

---

## 5. 需要你拍板的取舍点

1. **3.2 要不要保留抽象更新公式 `eq:llm_update`？**
   - 方案 A（推荐）：保留，但明确标注"黑盒抽象"，与 4.2 形成"抽象→实例"层次。
   - 方案 B：第三节彻底不写更新公式，只定义 \(\cN_i^{(t)}\) 和 \(\hat y\)，把所有 update 公式集中到 4.2，第三节最短。

2. **3.3 的 RL 归类要保留到什么程度？**
   - 方案 A（推荐）：保留"无 edge 监督 → trajectory-level reward → RL 问题"的归类 + 目标函数 + Definition；REINFORCE/正则只留 forward pointer。
   - 方案 B：第三节只给目标函数 \(\mathcal J(\theta)\) 与 desiderata，连"RL"字样都移到 Sec 4。

3. **Remark（synchronous propagation）放第三节还是挪到 4.2？**
   - 方案 A（推荐）：留第三节，作为 formulation 的定义性质（与 G-Designer 的偏序对比）。
   - 方案 B：挪到 4.2 协议处，第三节更纯粹。

4. **要不要加一个紧凑的 Notation 小表？**（AAAI 篇幅紧，可选）

---

**确认以上取舍后，我可以直接据此重写 `sections/3_problem.tex` 并重新编译。**
