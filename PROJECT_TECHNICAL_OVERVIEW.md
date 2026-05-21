# MPAS / SAMAS 项目技术细节梳理

> 生成时间：2026-05-09  
> 适用范围：`/data/MPAS` 当前工作区。本文档从代码实现角度梳理项目结构、核心算法、实验流水线、数据与分析产物。  
> 安全说明：项目根目录存在 `.env`，其中包含 API 相关配置。本文只描述配置项名称，不记录任何密钥值。

---

## 1. 项目定位

本项目是一个面向 **LLM 多智能体协作拓扑优化** 的研究与实验代码库。论文当前主命名为 `SAMAS: Adaptive Multi-Agent Collaboration via State-Aware Topology Activation`，核心思想是：

1. 给定一组角色化 LLM agents，先构造候选通信边空间；
2. 在每轮推理中，根据输入 query 与 agent 当前 thought states 激活稀疏拓扑；
3. 通过拓扑约束的消息聚合协议，让每个 receiver 只接收 active in-neighbors 的信息；
4. 用最终答案正确性作为 delayed reward，通过 REINFORCE 风格目标优化离散路由策略；
5. 输出实验日志、拓扑分析图、embedding/pool 诊断与 token/cost 统计。

历史文档中有时使用 `SAGF` 名称；当前论文与实验文档更倾向使用 `SAMAS`。核心路由模块为 `SATA`，聚合模块为 `GraphTransformer`。

---

## 2. 顶层目录职责

| 路径 | 职责 |
|---|---|
| `mpma/` | 核心 Python 包：多智能体系统抽象、agent/operation、SATA/EdgeWise 拓扑分布、LLM 后端、prompt、分析工具。 |
| `experiment/` | 各 benchmark 的运行入口、Evaluator、Dataset 适配器。主要入口为 `run_*.py`。 |
| `dataset/` | 本地数据集与下载脚本，包括 `GSM8K`、`AQUA`、`SVAMP`、`MultiArith`、`HUMANEVAL`、`MBPP`、`MMLU`。 |
| `scripts/` | shell 批量实验脚本与论文绘图脚本。 |
| `analysis/` | 实验后结构化分析产物，包括 `analysis_summary.json`、`training_history.json`、`cost_records.json` 与拓扑图。 |
| `run/` | 每次实验的文本摘要日志，记录参数、训练过程、最终准确率、运行耗时。 |
| `logs/` | shell 脚本运行时日志目录。当前脚本会写入 `logs/*.log`。 |
| `paper/` | NeurIPS 风格论文 LaTeX 工程、图、参考文献与已编译 PDF。 |
| `mas/` | 多智能体拓扑/协作文献 PDF 库。 |
| `review-stage/` | 自动审稿/状态文件。 |
| `Auto-claude-code-research-in-sleep/` | 研究自动化辅助工具、skills、MCP server、模板等，不属于 MPAS runtime 核心。 |

---

## 3. 核心包 `mpma/` 架构

### 3.1 模块划分

| 模块 | 关键文件 | 技术职责 |
|---|---|---|
| `mpma/system/` | `system.py`、`agent.py`、`operation.py`、`message.py`、`memory.py` | 多智能体系统运行时、agent 内部 DAG、operation 执行、消息结构与 memory。 |
| `mpma/environment/agents/` | `agent_registry.py` 与各任务 agent | 注册并定义任务角色：数学、MMLU、HumanEval、SystemDecision、Adversarial。 |
| `mpma/environment/operations/` | `direct_answer.py`、`math_analyze.py`、`code_writing.py`、`final_decision.py`、`message_aggregation.py` | agent 内部操作：答题、数学分析、代码生成、最终决策、消息聚合。 |
| `mpma/environment/prompt/` | `*_prompt_set.py`、`common.py` | 各任务 prompt set，包括角色 prompt、答案约束、GraphTransformer mask contract。 |
| `mpma/optimizer/edge_optimizer/` | `parameterization.py` | `EdgeWiseDistribution` 与 `SATADistribution`，负责拓扑采样、固定拓扑、SATA 路由与正则。 |
| `mpma/llm/` | `llm_registry.py`、`gpt_chat.py`、`deepseek_chat.py`、`tz_deepseek_chat.py` | LLM 后端统一注册与调用。 |
| `mpma/analysis/` | `topology_analyzer.py`、`cost_tracker.py` | 拓扑演化、routing、embedding、token/cost 分析。 |
| `mpma/utils/` | `const.py`、`log.py`、`globals.py`、`str2bool.py` | 根目录定位、日志输出、全局 token/cost 计数、CLI bool 解析。 |

### 3.2 运行主控：`System`

`System` 位于 `mpma/system/system.py`，是整个多智能体运行时的核心类。构造参数包括：

- `agent_names`：参与系统的 agent 名称；
- `domain`：任务域，如 `gsm8k`、`aqua`、`mmlu`；
- `model_name`：LLM 后端名称；
- `aggregation_strategy`：`Concat`、`EdgeSelection`、`AttentionPooling`、`EdgeAttentionPooling`、`GraphTransformer`；
- `rounds`：通信轮数；
- `topology_mode`：`edge_wise` 或 `sata`；
- `sata_config`：SATA 参数；
- `round_adaptive`：是否启用跨轮温度递减。

核心方法：

| 方法 | 作用 |
|---|---|
| `organize()` | 通过 `AgentRegistry` 实例化 agents，添加 `SystemDecision`，枚举候选边，初始化 `EdgeWiseDistribution` 或 `SATADistribution`。 |
| `add_agent()` | 给 agent 分配唯一 ID，并附加 `MessageAggregation` operation。 |
| `message_generation()` | 每轮所有 agent 并行生成当前 thought。 |
| `aggregate()` | 根据拓扑聚合邻居消息；`GraphTransformer` 模式下走一次全局聚合调用。 |
| `update()` | 每个 agent 基于自身消息与聚合上下文更新 thought/answer。 |
| `system_answer()` | final decision agent 汇总被连入的 agent 输出并给最终答案。 |
| `arun()` | 单个样本完整执行入口：生成消息、激活/读取拓扑、聚合、更新、多轮循环、最终决策。 |

典型调用链：

```text
experiment/run_*.py
  -> System(...)
      -> organize()
          -> AgentRegistry.get(...)
          -> OperationRegistry.get("MessageAggregation", ...)
          -> EdgeWiseDistribution / SATADistribution
  -> Evaluator.optimize_system()
      -> System.arun(..., sample_routing=True)
  -> Evaluator.evaluate_system()
      -> System.arun(..., sample_routing=False / fixed edgelist)
```

### 3.3 重要实现约定：代码中的边方向

论文通常写 `sender -> receiver`，即 `a_j -> a_i` 表示 receiver `a_i` 可以读取 sender `a_j` 的信息。

但当前代码中 `edgelist` 是 **receiver-centric** 存储：

```python
edgelist[receiver_id] = [allowed_in_neighbor_sender_id, ...]
```

也就是说，`parameterization.py` 中很多变量名写作 `src, dst`，但在系统执行语义上：

- `edgelist[agent_id]` 的 key 是 receiver；
- value 列表是该 receiver 当前可读取的 in-neighbors；
- `System.aggregate()` 会遍历 `edgelist[agent_id]` 并取这些 neighbor 的 messages；
- `System.system_answer()` 会读取 `edgelist[decision_agent.id]`，即 final decision agent 可以汇总哪些普通 agent 的最终输出。

因此技术阅读时建议将代码元组理解为：

```text
(candidate_key, candidate_value) ≈ (receiver, sender)
```

而论文表达通常映射为：

```text
sender -> receiver
```

这是理解 `SATA`、`GraphTransformer` whitelist 和 final decision readout 的关键。

---

## 4. Agent、Operation、Message 运行机制

### 4.1 `Agent`

`Agent` 位于 `mpma/system/agent.py`。每个 agent 是一个由若干 `Operation` 组成的异步 DAG：

- `operations`：普通 operation 集合；
- `input_operations`：入口 operation；
- `output_operations`：输出 operation；
- `message_aggregation_operation`：由 `System.add_agent()` 注入，用于聚合邻居消息；
- `globalmemory`：按 `task_id` 存储 raw input、messages、self messages、outputs。

`Agent.run()` 的流程是：

1. 将 raw input、外部 messages、自身 messages 写入 agent memory；
2. 从 `input_operations` 开始并行执行 operation；
3. 按 operation DAG 的依赖关系推进；
4. 收集 `output_operations` 的非 EOF 输出；
5. 将答案写回 agent memory。

多数当前 agent 只有一个 operation，因此 DAG 较简单，但框架本身支持多 operation 扩展。

### 4.2 `Operation`

`Operation` 位于 `mpma/system/operation.py`，负责统一处理输入与异步执行：

- `process_inputs()`：清理 EOF 消息、补充默认空消息、写入 operation memory；
- `execute()`：根据 `combine_messages_as_one` 决定一次处理全部消息或逐消息处理；
- `_execute()`：由子类实现具体 LLM 调用逻辑。

当前 operation 类型包括：

| Operation | 文件 | 职责 |
|---|---|---|
| `DirectAnswer` | `direct_answer.py` | 一般问答/MMLU agent 的直接推理。 |
| `MathAnalyze` | `math_analyze.py` | 数学类 agent 推理；`MathProgrammingExpert` 会尝试执行代码并附加结果。 |
| `CodeWriting` | `code_writing.py` | HumanEval 代码生成与推理。 |
| `MessageAggregation` | `message_aggregation.py` | 消息聚合，支持 legacy 聚合与 `GraphTransformer`。 |
| `FinalDecision` | `final_decision.py` | 根据各 agent 最终输出产生系统最终答案。 |
| `AdversarialAnswer` | `adversarial_answer.py` | 对抗/误导 agent 输出，用于鲁棒性实验。 |

### 4.3 `Message`

`Message` 位于 `mpma/system/message.py`，是系统内部的通用数据包，主要字段为：

- `EOF`：是否为空/无效消息；
- `task`：原始任务描述；
- `agent_id` / `agent_role`：消息来源；
- `id`：operation ID；
- `textual_output`：LLM 输出文本；
- `confidence`：置信度，默认 `0.5`，可从输出文本解析。

`message2text()` 会把消息格式化为 prompt 中的 `<message id, expert id, role, confidence, thoughts>` 结构。

---

## 5. Agent 与 Prompt 注册机制

### 5.1 Agent 注册

`AgentRegistry` 使用 `class_registry` 管理名称到类的映射。所有 agent 在 `mpma/environment/agents/__init__.py` 中导入，从而触发 `@AgentRegistry.register(...)`。

当前主要 agent 角色：

| 任务族 | Agent 角色 |
|---|---|
| 数学类：`gsm8k`、`aqua`、`svamp`、`multiarith`、`math` | `Inspector`、`MathSolver`、`MathematicalAnalyst`、`MathProgrammingExpert` |
| MMLU | `Critic`、`Doctor`、`Economist`、`Historian`、`Lawyer`、`Mathematician`、`Programmer`、`Psychologist`、`KnowledgeableExpert` |
| HumanEval | `AlgorithmDesigner`、`BugFixer`、`ProgrammingExpert`、`ProjectManager`、`TestAnalyst` |
| 系统/鲁棒性 | `SystemDecision`、`Adversarial` |

示例映射：

- `MathSolver`、`Inspector` 等数学 agents 使用 `MathAnalyze`；
- MMLU 领域 agents 多数使用 `DirectAnswer`；
- HumanEval agents 使用 `CodeWriting`；
- `SystemDecision` 使用 `FinalDecision`；
- `Adversarial` 使用 `AdversarialAnswer`。

### 5.2 PromptSet 注册

各任务域在 `mpma/environment/prompt/*_prompt_set.py` 中注册：

| Domain | PromptSet 文件 |
|---|---|
| `gsm8k` | `gsm8k_prompt_set.py` |
| `aqua` | `aqua_prompt_set.py` |
| `svamp` | `svamp_prompt_set.py` |
| `multiarith` | `multiarith_prompt_set.py` |
| `mmlu` | `mmlu_prompt_set.py` |
| `humaneval` | `humaneval_prompt_set.py` |
| `math` | `math_prompt_set.py` |

PromptSet 通常提供：

- `get_role_prompt()`：角色 prompt；
- `get_role()`：对外显示的角色名；
- `get_thought_constraint()`：中间推理输出约束；
- `get_answer_constraint()`：最终答案格式约束；
- `get_message_prompt()`：将 task/self/neighbor messages 拼接成 user prompt；
- `get_graph_transformer_constraint()`：GraphTransformer 的系统约束；
- `get_graph_transformer_prompt()`：GraphTransformer 的用户 prompt。

---

## 6. 拓扑参数化与优化

### 6.1 `EdgeWiseDistribution`

`EdgeWiseDistribution` 位于 `mpma/optimizer/edge_optimizer/parameterization.py`，是较早的 edge-wise learnable topology 实现。

核心机制：

1. 为每条候选边维护一个可学习 `edge_logits`；
2. `realize()` 对每条边做 Bernoulli 采样；
3. 返回 `edgelist`、`log_prob`、`sparse`、`balance`；
4. 支持固定拓扑构造：`full`、`star`、`chain`、`tree`、`cycle`、`bicycle`、`random`、`mask`。

训练目标中使用：

```text
loss = - log_prob * utility + alpha1 * sparse + alpha2 * balance
```

其中 `utility` 来自最终答案是否正确。

### 6.2 `SATADistribution`

`SATADistribution` 是 SAMAS 的核心路由器，实现于同一文件。代码注释中称为 `Sparse Activation Topology Architecture`，论文语义上更推荐理解为 `State-Aware Topology Activation`。

核心设计：

| 机制 | 说明 |
|---|---|
| agent embeddings | 每个 agent 有可学习角色 embedding。 |
| query embedding | 默认可学习 query embedding；可选 `sentence-transformers` 文本 embedding。 |
| state-aware embedding | 将当前 agent messages 编码为 state embeddings，参与边打分。 |
| pool bonus | 基于任务域 expert pools，对同池 agent 间边加分。 |
| edge bias | 每条候选边的可学习偏置。 |
| routing bias | receiver 侧动态负载均衡 bias。 |
| Gumbel Top-K | 训练期用 noisy top-k 激活稀疏边。 |
| deterministic Top-K | 评估期不加 Gumbel 噪声，选 top-k 路由。 |
| backup routes | 在 `top_k` 外保留额外备份路径，提高鲁棒性。 |
| predictive routing | 可选 slow EMA 参数用于采样，fast 参数用于梯度，稳定小 batch REINFORCE。 |

边打分大致为：

```text
routing_scores, gating_scores = f(query, source_role, receiver_role, source_state, receiver_state)
gating_scores += edge_bias + pool_bonus
routing_scores = gating_scores + routing_bias[receiver]
```

训练期 `realize()` 流程：

1. 编码 query 与当前 agent messages；
2. 用 slow 参数计算 selection scores；
3. 对非 decision edges 进行 Gumbel Top-K；
4. 始终激活 final decision readout edges；
5. 用 fast 参数计算 `edge_probs`；
6. 根据已选边构造 REINFORCE surrogate `log_prob`；
7. 计算 `sparse` 与 `balance`；
8. 更新 `agent_load_ema` 与 `routing_bias`。

评估期 `realize_deterministic()` 不加 Gumbel 噪声，直接根据 routing scores 选 top-k。

### 6.3 候选边构造

`System.organize()` 枚举所有非自环 agent-agent 候选边，并额外加入 final decision readout 边：

```text
普通候选边：每个 receiver 与其他 agent sender 之间的潜在信息访问通道
readout 边：decision_agent <- each agent
```

注意：代码存储形式是 `(receiver_id, sender_id)`，不是论文图中常见的 `(sender_id, receiver_id)`。

---

## 7. GraphTransformer 聚合协议

`GraphTransformer` 位于 `mpma/environment/operations/message_aggregation.py`，它替代 legacy 的 per-agent 一跳聚合，改为每轮一次图级聚合 LLM 调用。

### 7.1 Legacy 聚合

当 `aggregation_strategy` 为：

- `Concat`
- `EdgeSelection`
- `AttentionPooling`
- `EdgeAttentionPooling`

系统会对每个 agent 分别聚合 `edgelist[receiver]` 中的 neighbor messages。

### 7.2 GraphTransformer 全局聚合

当 `aggregation_strategy == "GraphTransformer"` 时，`System.aggregate()` 会：

1. 选择任意 agent 的 `MessageAggregation` operation；
2. 调用 `execute_graph_transformer()`；
3. 将聚合结果写回每个 agent 的 `message_aggregation_operation.globalmemory`；
4. 后续 `System.update()` 不需要区分 legacy/GraphTransformer。

GraphTransformer 的 prompt 包含：

```text
(1) Problem
(2) Agents: all current thoughts
(3) In-neighbor whitelist: hard mask
(4) Output format: Agent A<k>: <updated thought>
```

其核心 contract 是：

- aggregator 可以看到全图，以便做图级协调；
- 但为某个 agent 生成 updated thought 时，只能使用该 agent 自身 thought 与 whitelist 中的 in-neighbors；
- whitelist 为空则保持自身 thought；
- `Critic` 或 EOF agent 会 short-circuit；
- 解析失败时 fallback 到 self-message；
- 输出必须是一行一个 agent，格式为 `Agent A<k>: <thought>`。

这使 `GraphTransformer` 不是 dense all-to-all fusion，而是“全局可见、局部受限”的拓扑忠实传播。

---

## 8. LLM 后端

LLM 统一通过 `mpma/llm/llm_registry.py` 路由：

| `model_name` | 实际后端 |
|---|---|
| `None` | `gpt-4-1106-preview` |
| `mock` | `MockLLM` |
| `deepseek` | `DeepSeekChat('deepseek-chat')` |
| `tz-ds-v4` | `TZDeepSeekChat('tz-ds-v4')` |
| 其他字符串 | `GPTChat(model_name)` |

相关文件：

- `gpt_chat.py`：OpenAI/兼容 OpenAI API；
- `deepseek_chat.py`：DeepSeek API，读取 `OPENAI_API_KEY*` 与 `BASE_URL`；
- `tz_deepseek_chat.py`：自托管 DeepSeek-V4-Flash 风格后端；
- `price.py`：token/cost 统计；
- `utils/globals.py`：全局 `Cost`、`PromptTokens`、`CompletionTokens` 单例。

安全注意：`.env` 中的 API 密钥不应写入论文、日志或公开文档；若需要分享项目，应先清理密钥。

---

## 9. 实验入口与运行模式

### 9.1 Python 入口

| 文件 | 任务 | 主要角色 |
|---|---|---|
| `experiment/run_gsm8k.py` | GSM8K 数学推理 | 4 个数学 agent |
| `experiment/run_aqua.py` | AQUA 多选数学 | 4 个数学 agent |
| `experiment/run_multiarith.py` | MultiArith | 4 个数学 agent |
| `experiment/run_svamp.py` | SVAMP | 4 个数学 agent |
| `experiment/run_math.py` | MATH | 4 个数学 agent |
| `experiment/run_mmlu.py` | MMLU 多领域知识 | 9 个领域 agent |
| `experiment/run_humaneval.py` | HumanEval 代码生成 | 5 个编程 agent |
| `experiment/run_transfer.py` | 跨任务拓扑迁移 | 数学任务间共享 agent role |
| `experiment/run_robust.py` | 对抗/鲁棒性 | truthful + adversarial agents |

### 9.2 通用 `mode`

大多数 `run_*.py` 支持：

| Mode | 含义 |
|---|---|
| `DirectAnswer` | 单 agent 直接答题 baseline。 |
| `FullConnectedSystem` | 固定全连接拓扑。 |
| `StarConnectedSystem` | 固定星型拓扑。 |
| `ChainConnectedSystem` | 固定链式拓扑。 |
| `TreeConnectedSystem` | 固定树型拓扑。 |
| `CycleConnectedSystem` | 固定环形拓扑。 |
| `BicycleConnectedSystem` | 双向环拓扑。 |
| `RandomSystem` | 每个样本随机采样拓扑。 |
| `OptimizedSystem` | `EdgeWiseDistribution` 学习边概率，再以阈值 mask 评估。 |
| `SATASystem` | 使用 `SATADistribution` 做状态感知动态拓扑激活。 |

### 9.3 `run_*.py` 标准流程

以 `run_gsm8k.py` 为代表：

```text
parse_args()
  -> 设置随机种子和 timestamp
  -> 根据 mode 创建 System 或 DirectAnswer 单 agent
  -> 加载数据集并切分 train/val
  -> 创建 TopologyAnalyzer 与 CostTracker
  -> 创建 Evaluator
  -> 根据 mode 执行 direct / fixed topology / optimized / SATA
  -> 生成 analysis report 与 cost records
  -> 写入 run/<experiment>/<timestamp>.txt
```

`SATASystem` 模式下训练和评估分别为：

```text
训练：Evaluator.optimize_system()
  -> System.arun(..., edgelist=None, sample_routing=True, return_routing_stats=True)
  -> SATA Gumbel Top-K 动态采样
  -> reward/utility 计算
  -> REINFORCE-style loss
  -> optimizer.step()
  -> 可选 EMA slow params 同步

评估：Evaluator.evaluate_system(mode='sata_system')
  -> System.arun(..., edgelist=None, sample_routing=False)
  -> SATA deterministic Top-K
  -> 答案后处理与 accuracy/pass@1
```

---

## 10. Evaluator 与训练目标

Evaluator 负责训练、评估与指标统计。通用版本在 `experiment/evaluator/evaluator.py`，数学/代码任务也有专门 evaluator：

- `gsm8k_evaluator.py`
- `aqua_evaluator.py`
- `svamp_evaluator.py`
- `multiarith_evaluator.py`
- `math_evaluator.py`
- `humaneval_evaluator.py`

### 10.1 训练目标

训练入口是 `optimize_system()`：

1. 创建 `torch.optim.Adam(self._system.connection_dist.parameters(), lr=...)`；
2. 从训练集无限采样 batch；
3. 对 batch 中每个样本异步调用 `System.arun()`；
4. 从最终答案计算 utility；
5. 构造单样本 loss：

```text
single_loss = - log_prob * utility + alpha1 * sparse + alpha2 * balance
```

6. batch loss 做均值后 `backward()` 与 `optimizer.step()`；
7. SATA 时可同步 slow EMA 参数；
8. 记录训练日志、topology snapshot 与 cost。

`utility` 的口径：

- 通用/MMLU/AQUA：字符串精确匹配；
- GSM8K/SVAMP/MultiArith：抽取数字后 `math_update()`；
- MATH：使用 `math_is_equiv()` 做归一化等价；
- HumanEval：执行生成代码与单元测试，统计 `Pass@1`。

### 10.2 评估流程

`evaluate_system()` 根据 mode 选择拓扑：

- 固定拓扑：调用 `realize_full()`、`realize_star()` 等；
- `RandomSystem`：每个样本调用 `realize()`；
- `OptimizedSystem`：`edge_probs > 0.5` 后 `realize_mask()`；
- `SATASystem`：传入 `edgelist=None`，由 `System.arun()` 每个样本动态决定。

评估时 batch 内样本通过 `asyncio.gather()` 并发运行。

---

## 11. 数据集适配

| Benchmark | 当前数据路径 | 适配器 | 说明 |
|---|---|---|---|
| `GSM8K` | `dataset/GSM8K/gsm8k.jsonl` | `gsm8k_dataset.py` | 提取 `question` 与 `####` 后答案。 |
| `AQUA` | `dataset/AQUA/test.json` | `aqua_dataset.py` | 拼接 options，答案为 A-E。 |
| `SVAMP` | `dataset/SVAMP/SVAMP.json` | `svamp_dataset.py` | `Body + Question` 拼接为 task。 |
| `MultiArith` | `dataset/MultiArith/MultiArith.json` | `multiarith_dataset.py` | 支持 `question/sQuestion` 与 `answer/lSolutions`。 |
| `HumanEval` | `dataset/HUMANEVAL/humaneval-py.jsonl` | `humaneval_dataset.py` | 读取 prompt/test/entry_point，去除代码 fence 后执行测试。 |
| `MMLU` | `dataset/MMLU/data/*.jsonl` | `mmlu_dataset.py` | `download.py` 会下载并解压 MMLU data。 |
| `MATH` | 代码预期 `dataset/MATH/data/train.jsonl` 与 `test.jsonl` | `math_dataset.py` | 当前工作区未看到该数据目录。 |
| `MBPP` | `dataset/MBPP/mbpp.jsonl` | 暂未看到主流程 run/evaluator | 数据存在，但未纳入当前主实验脚本。 |

注意事项：

1. `run_transfer.py` 中 `multiarith` 路径写为 `dataset/MultiArith/multiarith.json`，但实际文件是 `dataset/MultiArith/MultiArith.json`，Linux 下大小写敏感，可能导致迁移实验报错。
2. `run_math.py` 预期 `dataset/MATH/data` 存在；当前顶层数据目录中未看到 `MATH`。
3. `Accuracy.math_update()` 直接做 `float(predicted) == float(target)`，如果未经过前处理且字符串不可转 float，可能抛异常；`math_dataset.py` 的 `math_is_equiv()` 更稳健。
4. `MMLUDataset.postprocess_answer()` 取 `answer.textual_output[0]`，强依赖模型首字符就是选项字母。

---

## 12. 脚本与推荐复现实验口径

### 12.1 Shell 入口

主要脚本位于 `scripts/`：

- `run_gsm8k.sh`
- `run_aqua.sh`
- `run_svamp.sh`
- `run_multiarith.sh`
- `run_humaneval.sh`
- `run_mmlu.sh`
- `run_math.sh`
- `run_all.sh`
- `status.sh`

脚本通常会：

```bash
cd /data/MPAS
export PYTHONPATH=/data/MPAS:$PYTHONPATH
nohup python3 -u experiment/run_<task>.py ... >> logs/<task>_<timestamp>.log 2>&1 &
```

### 12.2 推荐主实验设置

论文与脚本中较一致的 SAMAS 主实验口径为：

```text
mode = SATASystem
model_name = tz-ds-v4
aggregation_strategy = GraphTransformer
rounds = 2
num_iterations = 30
batch_size = 4   # MMLU/HumanEval 部分脚本有更大 batch 的历史设置
sata_embedding_dim = 64
sata_top_k = 0 / auto
sata_n_backup = 2
sata_pool_bonus = 0.5
sata_bias_step = 0.01
alpha1 = 0.01
alpha2 = 0.005
round_adaptive = True
sata_predictive_routing = True 或按脚本具体设置
sata_route_ema = 0.95
seed = 42
```

重要：`run_*.py` 的默认参数不等同于论文口径。例如默认 `model_name` 多为 `gpt-4o-mini`，默认 `aggregation_strategy` 多为 `Concat`，默认 `num_iterations` 常为 `200`。正式复现实验需要显式传参。

### 12.3 `run_all.sh` 注意点

`run_all.sh` 注释写“Run all 7 datasets”，但实际循环是：

```text
gsm8k svamp multiarith aqua humaneval
```

未包含 `mmlu` 和 `math`。如果要完整六任务论文口径，需要单独补充 `mmlu`；如果采用七任务历史口径，还需补齐 `math` 数据。

---

## 13. 输出与分析产物

### 13.1 `run/` 文本日志

`mpma/utils/log.py` 中 `result_logger.output2txt()` 会写入：

```text
run/<experiment_name>/<record_time>.txt
```

内容包括：

- CLI 参数；
- 每个训练 batch 的 accuracy/loss；
- training time；
- evaluation result；
- evaluation time。

示例：`run/run_gsm8k/05-04-21-58.txt` 记录了 `SATASystem + GraphTransformer + tz-ds-v4`，最终 evaluation result 为 `0.9772727272727273`。

### 13.2 `analysis/` 结构化产物

`TopologyAnalyzer` 输出目录：

```text
analysis/<experiment_name>/<record_time>/
```

典型文件：

| 文件 | 含义 |
|---|---|
| `analysis_summary.json` | agent roles、training snapshots、eval samples、correct/incorrect 数、输出图列表。 |
| `training_history.json` | 每轮训练 accuracy/loss 与 edge probability snapshot。 |
| `pool_discovery.json` | 基于 learned agent embeddings 的 expert pool 聚类结果。 |
| `edge_heatmap.png` | agent × agent 边概率热力图。 |
| `centrality.png` | in-degree/out-degree 中心性。 |
| `topology_evolution.png` | 训练中边概率演化曲线。 |
| `correct_vs_incorrect.png` | 正确/错误样本的边模式对比。 |
| `sata_routing.png` | SATA routing score、pool-aware routing 诊断。 |
| `embedding_space.png` | learned agent embedding 的二维投影与相似度。 |

### 13.3 `CostTracker`

`CostTracker` 位于 `mpma/analysis/cost_tracker.py`，记录：

- train batch token/cost；
- eval batch token/cost；
- cumulative prompt/completion tokens；
- `cost_training.png`；
- `cost_records.json`。

当前 `tz-ds-v4` 后端可能记录 token 但 dollar cost 为 `0.0`，因此成本分析更适合先用 token 口径。

### 13.4 绘图脚本

`srcipts/` 中与论文图相关的脚本包括：

- `plot_token_performance_figure4.py`：token-performance bubble plot；
- `plot_robustness_figure4a.py`：prompt injection 前后鲁棒性柱状图；
- `plot_four_embedding_heatmaps.py`：四任务 embedding similarity heatmap；
- `run_pptx.py`：与 PPTX 图处理相关。

部分脚本内置 demo/placeholder 数据，正式论文使用前需要替换为真实 matched logs。

---

## 14. 论文工程与研究文档

### 14.1 `paper/`

当前论文主文件：`paper/main.tex`。标题为：

```text
SAMAS: Adaptive Multi-Agent Collaboration via State-Aware Topology Activation
```

章节：

| 文件 | 内容 |
|---|---|
| `paper/sections/0_abstract.tex` | 摘要 |
| `paper/sections/1_introduction.tex` | 引言与贡献 |
| `paper/sections/2_related_work.tex` | 相关工作 |
| `paper/sections/3_problem.tex` | 问题定义 |
| `paper/sections/4_method.tex` | 方法：SATA、拓扑对齐传播、routing optimization |
| `paper/sections/5_experiments.tex` | 实验 |
| `paper/sections/6_conclusion.tex` | 结论 |
| `paper/sections/A_appendix.tex` | 实现细节、超参、agent roles、分析流水线 |

核心问题定义是：将 LLM-based MAS collaboration 建模为 topology-constrained communication problem。核心方法三部分为：

1. `State-Aware Topology Activation`；
2. `Topology-Aligned Communication Protocol`；
3. `Outcome-Guided Routing Optimization`。

### 14.2 根目录研究文档

| 文件 | 用途 |
|---|---|
| `experiment_plan.md` | 实验设计、benchmark、主表/消融/效率/鲁棒性规划。 |
| `SAGF_three_modules_summary.md` | SAMAS/SATA/GraphTransformer/反馈优化三模块总结。 |
| `paper_core_idea_problem_innovations.md` | 核心问题、问题定义与创新点重构。 |
| `NARRATIVE_REPORT.md` | 早期叙事报告，记录 claims、实验证据、缺口与行动项。 |
| `LITERATURE_REVIEW.md` | MAS topology/collaboration 相关工作综述。 |
| `samas_framework_figure_plan.md` | 总框架图规划。 |
| `section5_experiment_design.md` | 实验第五节设计。 |
| `paper_figure_revision_plan.md` | 论文图修订计划。 |

---

## 15. 端到端数据流

完整运行链路可以概括为：

```text
输入样本 record
  -> Dataset adapter: record_to_system_input(record)
  -> Message(task=<question>)
  -> System.arun(raw_inputs)
      -> create_memory(task_id)
      -> for each round t:
          -> message_generation(): agents 并行生成 thought
          -> SATA / fixed topology: 得到 round_edgelist
          -> aggregate(): legacy 或 GraphTransformer 聚合
          -> update(): agents 并行更新 thought/answer
      -> system_answer(): final decision 汇总最终消息
  -> Evaluator: postprocess_answer()
  -> Accuracy / Pass@1
  -> optimize_system(): 用 correctness 更新 topology distribution
  -> result_logger / TopologyAnalyzer / CostTracker 输出日志和分析
```

对于 `SATASystem + GraphTransformer`，一轮通信的关键区别是：

```text
agent thought states
  -> SATADistribution.realize()/realize_deterministic()
  -> receiver-centric edgelist
  -> GraphTransformer prompt with in-neighbor whitelist
  -> per-agent updated thought
  -> agent update
```

---

## 16. 已知问题与复现注意事项

1. **命名不一致**  
   根目录旧文档中仍有 `SAGF`，论文当前使用 `SAMAS`。建议后续统一为 `SAMAS`，仅在历史文档中保留别名说明。

2. **边方向容易误解**  
   代码中 `edgelist[key]` 的 key 是 receiver，value 是 sender/in-neighbors。`src/dst` 变量名和论文 `sender -> receiver` 记法不完全一致，阅读和可视化时需显式映射。

3. **脚本默认值不是论文口径**  
   `run_*.py` 默认多为 `OptimizedSystem`、`gpt-4o-mini`、`Concat`、`200` iterations；论文主实验需显式传 `SATASystem`、`tz-ds-v4`、`GraphTransformer`、`30` iterations 等参数。

4. **MATH 数据缺失风险**  
   `run_math.py` 预期 `dataset/MATH/data/train.jsonl` 与 `test.jsonl`，当前数据目录中未看到该路径。

5. **`run_transfer.py` MultiArith 路径大小写问题**  
   代码写 `dataset/MultiArith/multiarith.json`，实际文件为 `dataset/MultiArith/MultiArith.json`。

6. **MMLU 数据下载依赖外网**  
   `dataset/MMLU/download.py` 会从 Berkeley URL 下载 `data.tar`，离线环境可能失败。

7. **部分分析目录只适合定性引用**  
   某些 `analysis/*` 中 `training_history.json` 为空或 `eval_samples=0`，这些目录可用作拓扑图示，但不应当作为定量 accuracy 证据。

8. **密钥安全**  
   `.env` 包含 API 配置，技术文档和论文不得记录实际密钥；提交代码前应移除或改成 `.env.example`。

9. **token/cost 口径**  
   `CostTracker` 当前对 `tz-ds-v4` 可能只有 token 统计、无 dollar cost。正式效率实验建议统一报告 `prompt tokens/sample`、`total tokens/sample`、LLM calls/sample 与 active edges/round。

---

## 17. 后续维护建议

1. 增加 `requirements.txt` 或 `pyproject.toml`，固定 `torch`、`openai`、`aiohttp`、`class_registry`、`loguru`、`matplotlib`、`seaborn`、`scikit-learn`、`sentence-transformers` 等依赖版本。
2. 将 `.env` 改为 `.env.example`，真实密钥从本地环境注入。
3. 修正 `run_transfer.py` 的 `MultiArith.json` 路径大小写。
4. 在 `TopologyAnalyzer` 中明确标注可视化边方向，避免 `src/dst` 与 receiver-centric edgelist 混淆。
5. 为 `MMLUDataset.postprocess_answer()` 增加更稳健的选项解析。
6. 为 `Accuracy.math_update()` 增加异常保护，避免不可转 float 输出中断训练。
7. 给 `GraphTransformer` 增加 protocol-fidelity 自动检查：抽样验证输出是否引用了非 whitelist agent。
8. 统一 `scripts/run_all.sh` 的任务列表与注释，明确当前论文六任务口径。
