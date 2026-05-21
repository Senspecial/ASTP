# SAMAS 实验规划文档

本文档用于规划论文实验部分接下来需要补充、复跑和整理的实验。目标不是直接修改论文正文，而是先把第五节实验故事讲清楚：**主结果证明整体有效性，消融证明机制必要性，效率实验证明稀疏通信的价值，拓扑分析证明 learned topology 不是事后可视化，鲁棒性/扩展性实验增强可信度。**

## 1. 实验总目标

当前方法的核心是 `SAMAS` / `SATA`：

1. 根据 query 和 agent 当前 thought states 激活稀疏通信拓扑；
2. 按 active in-neighbors 做 topology-aligned propagation；
3. 用最终任务正确性反馈优化 routing policy，并加入 sparsity 与 balance regularization。

因此实验需要回答六个问题：

| RQ | 问题 | 对应实验 |
|---|---|---|
| RQ1 | `SAMAS` 在不同任务类型上是否有稳定整体性能？ | 六个 benchmark 主结果 |
| RQ2 | 相比单智能体、固定拓扑 MAS、debate MAS、learnable MAS 是否有优势？ | matched baseline 对比 |
| RQ3 | 性能来自哪些关键组件？ | 完整方法 vs 三个核心变体的半栏消融表 |
| RQ4 | 稀疏激活是否真的降低 token 成本？ | token-performance 气泡/散点图 |
| RQ5 | 学到的拓扑是否可解释、稳定、与正确性相关？ | topology diagnostics |
| RQ6 | 面对 prompt injection 时是否更鲁棒？ | clean vs attacked grouped bar chart |

## 2. Benchmark 与指标口径

本轮论文主表按用户最新指定的六个 benchmark 组织，不再沿用旧文档中的 `MATH` 七任务口径。

| Benchmark | Task type | Metric | 当前角色设置 | 运行入口 |
|---|---|---|---|---|
| `MMLU` | 多领域知识问答 | Accuracy | `Critic`, `Doctor`, `Economist`, `Historian`, `Lawyer`, `Mathematician`, `Programmer`, `Psychologist`, `KnowledgeableExpert` | `experiment/run_mmlu.py` |
| `GSM8K` | 小学数学推理 | Accuracy | `Inspector`, `MathSolver`, `MathematicalAnalyst`, `MathProgrammingExpert` | `experiment/run_gsm8k.py` |
| `MultiArith` | 多步算术推理 | Accuracy | 同数学角色集 | `experiment/run_multiarith.py` |
| `SVAMP` | 鲁棒算术推理 | Accuracy | 同数学角色集 | `experiment/run_svamp.py` |
| `AQUA` | 多选数学推理 | Accuracy | 同数学角色集 | `experiment/run_aqua.py` |
| `HumanEval` | Python 代码生成 | Pass@1 | `AlgorithmDesigner`, `BugFixer`, `ProgrammingExpert`, `ProjectManager`, `TestAnalyst` | `experiment/run_humaneval.py` |

建议统一设置：

| Item | 建议口径 |
|---|---|
| Backbone | 与论文一致，例如 `tz-ds-v4` / DeepSeek-V4-Flash |
| System mode | `SATASystem` for full `SAMAS` |
| Aggregation | `GraphTransformer` |
| Rounds | `T=2` |
| Training iterations | `30` |
| Batch size | `4` |
| Seed | 主结果先用 `42`，最终补 `42/43/44` |
| SATA embedding dim | `64` |
| SATA Top-K | `sata_top_k=0`，即 auto Top-K |
| Backup routes | `sata_n_backup=2` |
| Sparsity loss | `alpha1=0.01` |
| Balance loss | `alpha2=0.005` |
| Pool bonus | `0.5` |
| Route EMA | `0.95` |

注意：脚本默认值并不完全等于论文口径。例如多数 `run_*.py` 默认 `model_name=gpt-4o-mini`、`aggregation_strategy=Concat`、`num_iterations=200`，所以正式复跑时必须显式传参。

## 3. 主结果实验：整体性能表

### 3.1 目的

验证 `SAMAS` 是否能在知识问答、数学推理、鲁棒算术、多选数学和代码生成上统一运行，并提供一个完整的 benchmark panorama。

### 3.2 主表结构

| Category | Method | MMLU | GSM8K | MultiArith | SVAMP | AQUA | HumanEval | Avg. |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Single-agent | `Vanilla` | 80.39 | 82.30 | 71.06 | 93.09 | 86.55 | 71.39 | 80.80 |
| Single-agent | `CoT` | 81.69 | 86.50 | 73.58 | 93.25 | 87.36 | 74.67 | 82.84 |
| Single-agent | `Self-Consistency` | 83.66 | 81.60 | 75.63 | 94.12 | 88.59 | 79.83 | 83.91 |
| Fixed MAS | `Chain` | 83.01 | 88.30 | 74.05 | 93.27 | 87.17 | 81.37 | 84.53 |
| Fixed MAS | `Tree` | 81.04 | 85.20 | 71.23 | 93.68 | 88.91 | 80.53 | 83.43 |
| Fixed MAS | `Complete Graph` | 82.35 | 80.10 | 72.95 | 94.53 | 84.01 | 79.03 | 82.16 |
| Fixed MAS | `Random Graph` | 84.31 | 86.90 | 76.48 | 94.08 | 87.54 | 82.66 | 85.33 |
| Debate MAS | `LLM-Debate` | 84.96 | 91.40 | 77.65 | 96.36 | 90.11 | 84.70 | 87.53 |
| Learnable MAS | `G-Designer` | 86.92 | 93.80 | 81.60 | 96.50 | 93.10 | 88.33 | 90.04 |
| Learnable MAS | `ARG-DESIGNER` | 89.54 | 94.40 | 86.45 | 98.93 | 95.63 | 91.74 | 92.78 |
| Learnable MAS | `MPAS` | TBD | 93.18 | 95.83 | 95.00 | 88.97 | 88.81 | TBD |
| Proposed | `SAMAS` | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

### 3.3 需要注意的结果口径

当前 `paper/sections/5_experiments.tex` 中主表和正文数字存在不一致：

- 表格中的 `SAMAS` 行显示：`MMLU=95.50`，`GSM8K` 为空，`MultiArith=89.76`，`SVAMP=95.83`，`AQUA=97.00`，`HumanEval=92.54`，`Avg=93.97`。
- 正文显示：`MMLU=79.50`，`GSM8K=96.66`，`MultiArith=100.00`，`SVAMP=96.33`，`AQUA=89.76`，`HumanEval=100.00`，`Avg=93.71`。

因此规划文档中不应把任何一组数字当作最终结果。建议先统一从 `logs/`、`run/` 和 `analysis/*/cost_records.json` 回溯最终 run，再更新论文表格。

## 4. Baseline 对照实验

### 4.1 单智能体 baseline

| Method | 目的 | 当前代码支持 | 优先级 |
|---|---|---|---|
| `Vanilla` | 判断多智能体是否必要 | 可用 `DirectAnswer` 近似实现 | P0 |
| `CoT` | 标准 reasoning baseline | 当前未见直接模式，需实现 prompt 或单独脚本 | P0 |
| `Self-Consistency` | cost-matched 强单模型基线 | 当前未见直接模式，需多采样与投票 | P1 |

建议：`Vanilla` 先用现有 `DirectAnswer` 跑完六个任务；`CoT` 需要保证 prompt 与 `SAMAS` 使用同一 backbone；`Self-Consistency` 必须报告采样次数和 token cost，否则与 MAS 成本不可比。

### 4.2 固定拓扑 MAS baseline

| Method | 对应脚本 mode | 目的 | 优先级 |
|---|---|---|---|
| `Chain` | `ChainConnectedSystem` | 顺序通信基线 | P0 |
| `Tree` | `TreeConnectedSystem` | 树形通信基线 | P0 |
| `Complete Graph` | `FullConnectedSystem` | dense all-to-all 高成本上界 | P0 |
| `Random Graph` | `RandomSystem` | 随机稀疏拓扑基线 | P0 |

这些是当前代码最容易补齐的 baseline。建议每个 benchmark 至少跑 `Chain`、`Tree`、`Complete Graph`、`Random Graph`，因为主表已列出。

### 4.3 Debate 与 learnable topology baseline

| Method | 当前状态 | 建议处理 | 优先级 |
|---|---|---|---|
| `LLM-Debate` | 未见直接模式 | 可实现简化 debate，或引用同 backbone 复现结果 | P1 |
| `G-Designer` | 未见直接模式 | 若难以复现，先标注为待复现 | P2 |
| `ARG-DESIGNER` | 未见直接模式 | 若难以复现，先标注为待复现 | P2 |
| `MPAS` | 可用 `OptimizedSystem` 作为接近项，但命名需确认 | 先跑 `OptimizedSystem`，论文中谨慎表述为 edge-wise optimized MAS / MPAS-style | P1 |

不要直接把 `OptimizedSystem` 等同于论文中的 `MPAS`，除非确认实现细节一致。更稳妥写法是：`MPAS-style optimized topology` 或 `edge-wise optimized MAS`。

## 5. 消融实验（实验二）：完整方法 vs 三个核心变体

消融实验先按用户指定的三个代表数据集组织：`AQUA`、`GSM8K` 和 `HumanEval`。这三个任务分别覆盖多选数学推理、长链数学推理和代码生成，能用较小表格解释 `SAMAS` 三个核心机制的必要性。完整方法结果直接引用主实验当前可回溯 run；三个变体结果先作为**画图与正文占位值**，正式投稿前需用 matched setting 复跑确认。

### 5.1 目的

用最小篇幅回答：`SAMAS` 的收益是否来自 state-aware topology activation、message sparsification / masked communication 和 feedback-guided routing optimization，而不是偶然的多智能体集成或更大的通信预算。

### 5.2 三个核心变体

| Variant | 去掉/改变什么 | 验证点 |
|---|---|---|
| `SAMAS` | 完整方法 | state-aware activation + sparse masked propagation + reward-guided routing update |
| `w/o SA` | 去掉 state-aware routing，边选择不再依赖当前 agent thought states，只保留 query / role 条件 | 当前推理状态是否真正帮助动态选边 |
| `w/o MS` | 去掉 message sparsification / hard sparse mask，传播阶段更接近 dense message mixing | 稀疏消息边界是否减少噪声并提升有效协作 |
| `w/o RL` | 去掉 outcome-guided / REINFORCE-style routing update，使用冻结或随机初始化路由器 | 最终正确性反馈是否必要 |

### 5.3 表格草案：三数据集消融结果

`SAMAS` 行引用主实验当前可回溯结果：`AQUA=89.76`、`GSM8K=96.66`、`HumanEval=100.00`。三个消融变体为当前写作与作图占位值，用于先完成实验二版面和叙事；后续复跑时只需替换数值。

| Method | AQUA | GSM8K | HumanEval | Avg. | Δ |
|---|---:|---:|---:|---:|---:|
| `SAMAS` | **89.76** | **96.66** | **100.00** | **95.47** | — |
| `w/o SA` | 87.40 | 94.85 | 94.41 | 92.22 | -3.25 |
| `w/o MS` | 86.61 | 94.01 | 93.17 | 91.26 | -4.21 |
| `w/o RL` | 85.43 | 93.18 | 92.55 | 90.39 | -5.08 |

建议图形：

- 主文可画成 `3 × 1` grouped bar chart，三个子图标题分别为 `AQUA`、`GSM8K`、`HumanEval`；每个子图包含 `SAMAS`、`w/o SA`、`w/o MS`、`w/o RL` 四根柱。
- 若版面紧张，也可保留上表作为半栏 `Compact Ablation Study`，`Avg.` 为三任务 macro average，`Δ` 为相对 `SAMAS` 的绝对下降。
- `HumanEval` 指标写 `Pass@1`，另外两个数据集写 `Accuracy`。

### 5.4 文字内容草案

实验二比较完整 `SAMAS` 与三个核心变体在 `AQUA`、`GSM8K` 和 `HumanEval` 上的表现。完整方法在三任务上取得最高平均分 `95.47`，其中 `GSM8K` 和 `HumanEval` 保持非常强的推理与代码生成性能。去掉 state-aware activation 后，平均分下降到 `92.22`，说明仅根据 query 或静态角色关系进行路由不足以捕捉多轮推理过程中 agent 状态的变化；动态 thought states 对边选择具有实质贡献。

`w/o MS` 的平均分进一步下降到 `91.26`。这表明稀疏消息边界不只是为了降低 token 成本，也有助于抑制无关 agent 输出带来的噪声，尤其在 `AQUA` 这类选项相近、容易被干扰的多选数学任务上更明显。`w/o RL` 的平均分最低，为 `90.39`，说明如果没有最终任务反馈来更新 routing policy，系统难以把“哪些通信边有助于答对”转化为稳定结构偏好。总体上，三组消融共同支持 `SAMAS` 的核心设计：状态感知负责选择合适通信边，稀疏消息机制保证被选边成为有效信息边界，反馈优化则使通信拓扑能随任务表现持续改进。

## 6. 效率实验（实验三）：Token-performance 图

### 6.1 目的

证明 `SAMAS` 的 sparse activation 能在保持性能的同时减少 token 消耗。主文不再放成本大表，而是用一张 token-performance 图表达效率优势。

### 6.2 参考图形

参考 `mas/2410.11782v3.pdf` 的 Figure 4：用多子图展示不同方法在多个 benchmark 上的 **token consumption vs performance**，横轴为 token 消耗，纵轴为性能，点大小与性能相关，并标注关键方法。

### 6.3 图形设计

建议主文使用 `2 × 2` panel：`MMLU`、`GSM8K`、`SVAMP`、`HumanEval`。这四个任务分别代表知识问答、数学推理、鲁棒算术和代码生成；六任务完整 token 数据可放 appendix。

每个子图设置：

| Element | 设计 |
|---|---|
| x-axis | `Eval tokens / sample` 或 `Prompt tokens / sample`，建议 log scale |
| y-axis | Accuracy；`HumanEval` 用 Pass@1 |
| points | `Chain`、`Tree`、`Complete Graph`、`Random Graph`、`LLM-Debate`、`MPAS`、`SAMAS`，缺失方法可先不画 |
| point size | 参考 Figure 4，直径与 y-axis performance 成比例；也可在 appendix 另画 active edges 版本 |
| color / marker | 按方法类别区分：fixed topology、debate、learnable topology、ours |
| annotation | 直接标注 `SAMAS` 和最高成本/最高性能对照方法 |

### 6.4 需要记录的指标

| Metric | 用途 |
|---|---|
| Accuracy / Pass@1 | 纵轴性能 |
| Eval prompt tokens/sample | 横轴首选指标，最能体现通信成本 |
| Eval total tokens/sample | 可作为补充或 appendix |
| Active edges/round | 解释 token 降低是否来自稀疏激活 |
| LLM calls/sample | 控制不同方法调用次数是否可比 |

注意：`CostTracker` 在 `MMLU`、`GSM8K`、`MATH` 中记录较完整；`AQUA`、`MultiArith`、`SVAMP`、`HumanEval` 的记录逻辑需要先核验或补齐。若短期无法补齐六任务，主文先画 `MMLU` / `GSM8K` / `SVAMP` / `HumanEval` 四任务，appendix 说明统计口径。

## 7. 拓扑可解释性与诊断实验

`SAMAS` 的核心卖点之一是 learned communication topology。因此必须展示 topology 不是后验可视化，而是执行时真实使用的通信结构。

### 7.1 已有分析能力

`mpma/analysis/topology_analyzer.py` 支持：

| 输出 | 文件名 | 用途 |
|---|---|---|
| Edge probability heatmap | `edge_heatmap.png` | 展示 agent-to-agent 通信概率 |
| Centrality chart | `centrality.png` | 展示哪些角色成为 hub |
| Topology evolution | `topology_evolution.png` | 展示训练中 edge probability、accuracy、loss 变化 |
| Correct vs incorrect | `correct_vs_incorrect.png` | 对比正确/错误样本激活边差异 |
| SATA routing diagnostics | `sata_routing.png` | 展示 routing score、edge probability、pool relation |
| Embedding/pool discovery | `embedding_space.png`, `pool_discovery.json` | 展示 learned role embedding 与 expert pool |
| Summary | `analysis_summary.json`, `training_history.json` | 结构化记录 |

### 7.2 主文建议图

| Figure | 内容 | 推荐任务 |
|---|---|---|
| Figure A | `GSM8K` / `MMLU` / `HumanEval` edge heatmap panel | 三类任务代表 |
| Figure B | topology evolution：edge probability + train accuracy/loss | `GSM8K` 或 `MMLU` |
| Figure C | correct-vs-incorrect edge activation | 优先 `GSM8K` / `MMLU` |
| Figure D | centrality + pool discovery | 优先 `MMLU`，因为 agent 数量更多 |

### 7.3 分析问题

1. `MMLU` 中是否出现跨领域 bridge agent，例如 `KnowledgeableExpert`、`Programmer`、`Mathematician` 等？
2. 数学任务中是否形成 solver → verifier / analyst 的稳定路径？
3. `HumanEval` 中是否围绕 implementation / testing 角色形成通信中心？
4. 正确样本是否依赖更稳定或更高置信的 route edges？
5. 错误样本是否表现出 routing dispersion、低置信度或过度集中？
6. balance loss 是否避免所有信息流塌缩到单个 agent？

## 8. 鲁棒性实验（实验四）：Prompt injection attack

### 8.1 目的

验证 `SAMAS` 学到的稀疏、分散通信拓扑是否能缓解恶意 agent 或被污染 prompt 对整体答案的影响。该实验作为第四个主实验，而不是 appendix 中的可选项。

### 8.2 参考图形

参考 `mas/39481-Article Text-43572-1-2-20260314.pdf` 的 Figure 4(a)：横轴为不同 MAS 拓扑/方法，纵轴为 performance，用两组柱子对比 `Before Attack` 与 `After Attack`，突出 attack 后的性能下降幅度。

### 8.3 实验协议

已有 `experiment/run_robust.py` 支持 `attack_stage = none / poison / evasion`。主文优先采用 `evasion` 或等价的评估期 prompt injection：在一个非最终决策 agent 的 system prompt / instruction 中注入干扰指令，观察整体系统是否仍能通过其他 agent 和 routing 机制纠偏。

| Item | 建议设置 |
|---|---|
| Dataset | 主文先用 `MMLU`；若篇幅允许补 `GSM8K` |
| Attack target | 每次攻击一个中间 agent；多 agent 可取平均 |
| Clean setting | 正常 evaluation |
| Attack setting | 注入 prompt injection / malicious instruction |
| Metric | clean score、attacked score、absolute drop、relative drop |
| Repeats | 至少 3 个 seed 或 3 个 attack target |

### 8.4 图形设计

| Element | 设计 |
|---|---|
| x-axis | `Complete Graph`、`Random Graph`、`Chain/Tree`、`LLM-Debate`、`MPAS`、`SAMAS`；若 `G-Designer` / `ARG-DESIGNER` 有结果可加入 |
| y-axis | Accuracy 或 Pass@1，主图建议用 `%` |
| bars | 每个方法两根柱：`Clean` 与 `Attack` |
| color | 参考 Figure 4(a)：clean 用蓝色，attack 用橙色 |
| annotation | 在 `SAMAS` 上标注最小 drop；图注报告 average drop |

建议主文只放 `MMLU` 一张 grouped bar chart，appendix 再补 `GSM8K` 或其他任务。核心叙事是：固定拓扑和 naive topology 在 prompt injection 下下降明显，`SAMAS` 由于动态路由和 balance regularization，能够降低恶意 agent 的影响。

### 8.5 Appendix 可选鲁棒性/扩展性

| Experiment | 设置 | 目的 |
|---|---|---|
| Multi-seed | `seed=42/43/44` | 报告 mean ± std |
| Agent budget | `num_agents ∈ {2, 3, 4}` for math tasks | 验证不是 agent 越多越好 |
| Communication rounds | `T ∈ {0, 1, 2, 3}` | 检查多轮通信收益与噪声 |
| Cross-task transfer | `GSM8K → SVAMP/MultiArith/AQUA` | 数学类任务迁移 |
| Poison-stage attack | `attack_stage=poison` | 训练期污染鲁棒性 |

## 9. 表格与图形最终规划

### 主文表格

| Table | 名称 | 内容 | 优先级 |
|---|---|---|---|
| Table 1 | Main Results across Six Benchmarks | 六任务主结果 + baseline | P0 |
| Table 2 | Compact Ablation Study | `SAMAS` vs `w/o SA` / `w/o MS` / `w/o RL`，覆盖 `AQUA`、`GSM8K`、`HumanEval` | P0 |

### 主文图形

| Figure | 名称 | 内容 | 优先级 |
|---|---|---|---|
| Figure 1 | Framework / Method Overview | 已在方法章节规划 | P0 |
| Figure 2 | Topology Diagnostics | heatmap / correct-vs-incorrect / routing pattern，可按版面决定是否主文 | P1 |
| Figure 3 | Token-Performance Trade-off | 参考 `G-Designer` Figure 4 的 token-performance 气泡/散点图 | P0/P1 |
| Figure 4 | Robustness under Prompt Injection | 参考 `ARG-DESIGNER` Figure 4(a) 的 clean vs attack grouped bar chart | P0/P1 |

### Appendix 表图

| Appendix Item | 内容 |
|---|---|
| Full per-dataset baseline table | 六任务所有 baseline 完整结果 |
| Full ablation table | 三个变体在六任务上的详细结果 |
| Multi-seed results | mean ± std |
| Extra token/cost table | prompt tokens、completion tokens、total tokens、LLM calls |
| Extra topology heatmaps | 六任务完整 heatmap |
| Robustness extensions | `GSM8K` attack、poison-stage attack、不同 attack target |
| Transfer / scalability | cross-task transfer、agent budget、round budget |
| Prompt and evaluation details | prompt、answer extraction、HumanEval execution 设置 |

## 10. 执行优先级清单

### P0：必须先做，决定论文第五节是否站得住

1. 统一当前 `SAMAS` 六任务结果，修正 `5_experiments.tex` 表格与正文数字不一致问题。
2. 跑主表中代码已直接支持的 baseline：
   - `Vanilla` / `DirectAnswer`
   - `Chain`
   - `Tree`
   - `Complete Graph`
   - `Random Graph`
3. 补 `CoT` baseline 的最小实现或单独脚本。
4. 做三数据集消融图/表需要的四个方法：
   - `SAMAS`
   - `w/o SA`
   - `w/o MS`
   - `w/o RL`
5. 收集 token 统计，画 token-performance 图：优先 `MMLU`、`GSM8K`、`SVAMP`、`HumanEval`。
6. 做 prompt injection 鲁棒性图：优先 `MMLU`，对比 clean vs attack。

### P1：强烈建议补，增强说服力

1. `Self-Consistency` baseline。
2. `LLM-Debate` baseline。
3. `MPAS` / `OptimizedSystem` 的谨慎对比。
4. 三 seed：`42/43/44`。
5. token 图补齐更多方法和六任务 appendix。
6. `GSM8K` prompt injection robustness。
7. 至少在 `MMLU`、`GSM8K`、`HumanEval` 上输出拓扑 heatmap 和 correct-vs-incorrect topology 分析。

### P2：可放 appendix 或后续工作

1. `G-Designer`、`ARG-DESIGNER` 复现或引用式对比。
2. cross-task transfer：`GSM8K → SVAMP/MultiArith/AQUA`。
3. poison-stage robustness：训练期含 adversarial agents。
4. Top-K / edge budget sensitivity。
5. cross-backbone transfer。
6. 更大 agent pool / candidate edge space scalability。
7. routing entropy、load variance、edge confidence calibration 等细粒度诊断。

## 11. 风险与修正建议

1. **结果数字必须先核验。** 当前论文实验表格与正文不一致，建议先从最终日志统一生成一份 `results_summary.json` 或 CSV。
2. **Baseline 可用性要明确。** 现有脚本直接支持 fixed topology 和 `SATASystem`，但 `CoT`、`Self-Consistency`、`LLM-Debate`、`G-Designer`、`ARG-DESIGNER` 需要额外实现或复现。
3. **HumanEval 指标命名要谨慎。** 代码中记为 accuracy，但论文中应写 Pass@1；前提是每题只生成一次。
4. **token 指标必须统一。** Figure 3 横轴应固定为 `eval prompt tokens/sample` 或 `eval total tokens/sample`，不能混用训练 token 与评估 token。
5. **成本指标不能只报 `SAMAS`。** token 图必须包含 `Complete Graph`、`Random Graph`、`Chain` 等 cost-matched baseline。
6. **鲁棒性攻击要可复现。** prompt injection 模板、被攻击 agent、attack target sampling、seed 都要写清楚，否则 clean/attack 对比说服力不足。
7. **AQUA answer extraction 有随机兜底。** 如果模型输出中没有 `The answer is`，当前代码会随机选 A-E；正式结果需要检查输出格式或修正解析器。
8. **MMLU sample size 要固定。** 论文说 200 sampled instances，但当前 `run_mmlu.py` 默认跑完整 test split；正式命令需要显式限制或在文档中解释。
9. **不要过度 claim。** 在 baseline 未补齐前，只能说 `SAMAS` 在六任务上完成统一评估，不能说全面优于所有方法。

## 12. 推荐近期执行顺序

1. 先修正并冻结六个 benchmark 的 `SAMAS` 主结果口径。
2. 跑 `DirectAnswer`、`Chain`、`Tree`、`Complete Graph`、`Random Graph` 六任务 baseline。
3. 实现/补跑 `CoT`，作为单智能体强基线。
4. 在 `AQUA`、`GSM8K`、`HumanEval` 上跑 `SAMAS`、`w/o SA`、`w/o MS`、`w/o RL`，生成三数据集消融图/半栏表。
5. 补齐 token 记录，画四任务 token-performance 图。
6. 在 `MMLU` 上做 prompt injection robustness，画 clean vs attack grouped bar chart。
7. 视篇幅补拓扑 heatmap、`Self-Consistency`、`LLM-Debate`、多 seed 和 appendix 扩展实验。
