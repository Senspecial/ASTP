# 第五节 Experiments 重构设计文档

本文档用于指导 `paper/sections/5_experiments.tex` 的重构。根据最新口径，实验 benchmark 统一写为七个：`GSM8K`、`MATH`、`MMLU`、`AQUA`、`MultiArith`、`SVAMP`、`HumanEval`。

核心结构建议：先写 `Datasets and Metrics`，再写 `Baselines and Setup`，随后正文按 `5.1 Main Results`、`5.2 Ablation Analysis`、`5.3 Efficiency and Optimization Analysis`、`5.4 Learned Topology Analysis` 展开。

参考材料：

- 当前方法：`paper/sections/4_method.tex`、`SAGF_three_modules_summary.md`
- 当前实验节：`paper/sections/5_experiments.tex`
- 实验结果：`analysis/`、`run/`
- 参考论文：
  - `mas/40231-Article Text-44322-1-2-20260314.pdf`：MPAS
  - `mas/39481-Article Text-43572-1-2-20260314.pdf`：ARG-Designer
  - `mas/24484_CARD_Towards_Conditional.pdf`：CARD
  - `mas/2502.02533v2.pdf`：MASS

---

## 1. 第五节推荐总结构

建议最终论文第五节按如下结构写：

```text
5 Experiments

Datasets and Metrics
    - 七个 benchmark：GSM8K, MATH, MMLU, AQUA, MultiArith, SVAMP, HumanEval
    - 指标：Accuracy / Pass@1 / Average accuracy / Token cost

Baselines and Setup
    - Baseline categories：single-agent, fixed-topology MAS, debate MAS, learnable-topology MAS
    - Agents, backbone, rounds, training iterations, SATA hyperparameters

5.1 Main Results
    - 一张总表：行是 methods，列是七个 benchmark + Avg. + Cost
    - 当前 SAMAS 行可先填完整；对比方法可先留 TBD

5.2 Ablation Analysis
    - 核心 2 × 2 消融：fixed vs learned topology × dense/local vs topology-faithful propagation
    - SATA 组件消融：w/o state, w/o sparsity, w/o balance, w/o load pressure
    - feedback optimization 消融：frozen router / random router / no update

5.3 Efficiency and Optimization Analysis
    - token cost、runtime、active edges、tokens/sample
    - training loss/reward dynamics
    - cost-matched comparison with full graph / random sparse / chain

5.4 Learned Topology Analysis
    - edge heatmap、centrality、topology evolution
    - correct-vs-incorrect topology
    - expert pool discovery
    - benchmark-level topology pattern comparison

Appendix / Optional
    - robustness: misinformation / agent perturbation
    - cross-task transfer
    - cross-backbone transfer
    - extra heatmaps and pool discovery details
```

注意：用户提到的 `5.2 笑容分析` 这里按论文实验语境理解为 `5.2 消融分析（Ablation Analysis）`。

---

## 2. Datasets and Metrics 应该怎么写

### 2.1 Benchmark 分组

七个 benchmark 不要只平铺，可以按任务类型组织，这样主结果更有叙事：

| Group | Benchmark | Task type | Metric | Eval samples in current run | 当前结果来源 |
|---|---|---|---|---:|---|
| Arithmetic reasoning | `GSM8K` | grade-school math word problems | Accuracy | 1,319 | `analysis/run_gsm8k/04-29-13-21/` + `run/run_gsm8k/04-29-13-21.txt` |
| Competition math | `MATH` | competition-level mathematics | Accuracy | 200 | `analysis/run_math/04-29-13-21/` + `run/run_math/04-29-13-21.txt` |
| Multi-domain QA | `MMLU` | multi-domain knowledge QA | Accuracy | 200 | `analysis/run_mmlu/04-29-13-21/` + `run/run_mmlu/04-29-13-21.txt` |
| Multiple-choice math | `AQUA` | algebraic word problems with choices | Accuracy | 254 | `run/run_aqua/04-29-13-21.txt`，analysis 图已有 |
| Arithmetic reasoning | `MultiArith` | multi-step arithmetic | Accuracy | 180 | `run/run_multiarith/04-29-13-21.txt`，analysis 图已有 |
| Robust arithmetic | `SVAMP` | perturbed arithmetic word problems | Accuracy | 300 | `run/run_svamp/04-29-13-21.txt`，analysis 图已有 |
| Code generation | `HumanEval` | Python program synthesis | Pass@1 | 164 | `run/run_humaneval/04-29-13-21.txt`，analysis 图已有 |

### 2.2 指标写法

建议正文定义四类指标：

1. **Task performance**：
   - `Accuracy` for `GSM8K/MATH/MMLU/AQUA/MultiArith/SVAMP`。
   - `Pass@1` for `HumanEval`。
2. **Average performance**：七个 benchmark 的 macro average。
3. **Optimization metrics**：training loss、training batch accuracy、reward trend。
4. **Efficiency metrics**：total tokens、tokens/sample、evaluation time、active edges/round。

写作提醒：

- `MATH` 和 `MMLU` 当前 run 只评估 200 samples，不要写成完整 test set。
- `AQUA/MultiArith/SVAMP/HumanEval` 的 performance 数值来自 `run/*.txt`；它们的 `analysis_summary.json` 目前 `eval_samples=0`，说明 topology 图和 performance log 尚未完全打通到结构化 analysis pipeline。论文中可以先写主表结果，但最好补导出结构化 `eval_records`，否则 `correct_vs_incorrect` 等分析会缺失。

---

## 3. Baselines and Setup 应该怎么写

### 3.1 Baseline 分类

参考 `MPAS`、`ARG-Designer`、`CARD`、`MASS`，baseline 建议分四类。主表可以先保留方法行，未补跑的数值填 `TBD`。

| Category | Method | 为什么需要 | 当前优先级 |
|---|---|---|---|
| Single-agent | `Direct Answer` | 判断 multi-agent 是否必要 | P0 |
| Single-agent | `CoT` | 标准 reasoning baseline | P0 |
| Single-agent | `Self-Consistency` | cost-matched 单模型强 baseline | P1 |
| Fixed-topology MAS | `Chain` | sequential communication baseline | P0 |
| Fixed-topology MAS | `Star` / `Tree` | handcrafted topology baseline | P0 |
| Fixed-topology MAS | `Complete Graph` | dense communication upper-cost baseline | P0 |
| Fixed-topology MAS | `Random Sparse` | same edge budget 下的随机路由 | P0 |
| Debate MAS | `LLM-Debate` | 常见多智能体 debate baseline | P1 |
| Learnable topology MAS | `GPTSwarm` | feedback-based topology optimization 相关 | P2 |
| Learnable topology MAS | `G-Designer` / `ARG-Designer` | 自动拓扑设计相关 | P2 |
| Learnable topology MAS | `AgentPrune` / `AgentDropout` / `AFlow` | pruning / workflow learning 相关 | P2 |
| Proposed | `SAMAS` | full model | 已有 |

### 3.2 Setup 固定口径

建议 setup 写成：

| Item | 当前设置 |
|---|---|
| Backbone | `tz-ds-v4 / DeepSeek` |
| Mode | `SATASystem` |
| Aggregation | `GraphTransformer` |
| Communication rounds | `T=2` |
| Training iterations | `30` |
| Batch size | `4` |
| Seed | `42` |
| SATA embedding dim | `64` |
| SATA Top-K | `sata_top_k=0`，即 auto |
| Backup routes | `sata_n_backup=2` |
| Sparsity regularization | `alpha1=0.01` |
| Balance regularization | `alpha2=0.005` |
| Pool bonus | `0.5` |
| Route EMA | `0.95` |
| Round adaptive | `True` |

需要修正当前 `5_experiments.tex` 的风险表述：

- 不建议写 `K set per benchmark`，因为当前日志是 `sata_top_k=0`。
- 不建议写 `alpha tuned per task`，因为当前七个 run 都是 `alpha1=0.01`、`alpha2=0.005`。
- 可以写：`We use auto Top-K routing with fixed regularization coefficients across benchmarks.`

### 3.3 Agent 设置

| Benchmark | Agents |
|---|---|
| `GSM8K` / `MATH` / `AQUA` / `MultiArith` / `SVAMP` | `Inspector`, `MathSolver`, `MathematicalAnalyst`, `MathProgrammingExpert` + decision agent |
| `MMLU` | `Critic`, `Doctor`, `Economist`, `Historian`, `Lawyer`, `Mathematician`, `Programmer`, `Psychologist`, `KnowledgeableExpert` + decision agent |
| `HumanEval` | programming-oriented agents + decision agent；建议在正文中明确实际 agent list |

---

## 4. 5.1 Main Results：总性能分析

### 4.1 这一节要回答的问题

`RQ1: Does SAMAS achieve strong overall performance across reasoning, knowledge, and code-generation benchmarks?`

这一节只做总性能分析，不展开机制。目标是给读者一个完整 benchmark panorama。

### 4.2 当前 SAMAS 主结果

| Method | GSM8K | MATH | MMLU | AQUA | MultiArith | SVAMP | HumanEval | Avg. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `SAMAS` | 96.66 | 95.50 | 79.50 | 89.76 | 100.00 | 96.33 | 100.00 | 93.97 |

数值来源：

| Benchmark | Correct / Eval | Score | Loss Start → End | Total tokens |
|---|---:|---:|---:|---:|
| `GSM8K` | 1275 / 1319 | 96.66 | 6.2364 → 0.1308 | 32.76M |
| `MATH` | 191 / 200 | 95.50 | 5.9617 → 0.1318 | 5.65M |
| `MMLU` | 159 / 200 | 79.50 | 38.7614 → 43.1118 | 8.58M |
| `AQUA` | 228 / 254 | 89.76 | 4.4710 → 0.1302 | 9.92M |
| `MultiArith` | 180 / 180 | 100.00 | 5.9937 → 0.1312 | 6.08M |
| `SVAMP` | 289 / 300 | 96.33 | 6.1326 → 0.1313 | 8.50M |
| `HumanEval` | 164 / 164 | 100.00 | 13.0824 → 7.4134 | 4.69M |

写作注意：

- `HumanEval=100.00` 和 `MultiArith=100.00` 很强，但要谨慎，最好补 baseline 和多 seed，否则审稿人会质疑是否数据划分、样本难度或 evaluator 过松。
- `MMLU` accuracy 可以写，但 loss 上升；不要写所有任务 loss 都下降。
- 这张表证明 “SAMAS can be trained and evaluated across seven benchmarks”，但还不能证明优于所有 baseline。

### 4.3 主表推荐格式：包含所有数据和对比方法

对比方法可先不填完整，但主表结构要一次设计好。

| Category | Method | GSM8K | MATH | MMLU | AQUA | MultiArith | SVAMP | HumanEval | Avg. | Cost |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Single | Direct Answer | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| Single | CoT | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| Single | Self-Consistency | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| Fixed MAS | Chain | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| Fixed MAS | Star / Tree | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| Fixed MAS | Complete Graph | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| Fixed MAS | Random Sparse | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| Debate MAS | LLM-Debate | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| Learnable MAS | GPTSwarm | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| Learnable MAS | G-Designer / ARG-Designer | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| Proposed | `SAMAS` | **96.66** | **95.50** | **79.50** | **89.76** | **100.00** | **96.33** | **100.00** | **93.97** | existing |

建议正文表述：

> Table X summarizes the overall performance across seven benchmarks. SAMAS obtains an average score of 93.97, with strong results on arithmetic reasoning, multiple-choice math, and code generation. Since matched baselines are still being completed, the current table should be interpreted as a consolidated performance report rather than a final superiority claim.

---

## 5. 5.2 Ablation Analysis：消融分析

### 5.2.1 这一节要回答的问题

`RQ2: Which components of SAMAS are necessary for performance?`

消融节是第五节最关键的机制证据。建议不要把它写成很多零散 ablation，而是分三层：

1. `Topology × Propagation` 核心 2 × 2；
2. `SATA` 组件消融；
3. `Feedback-guided optimization` 消融。

### 5.2.2 Core 2 × 2 ablation

这是最重要、最应该优先补跑的实验。

| Topology | Propagation | Variant name | 作用 |
|---|---|---|---|
| Fixed | Dense / Local | `Fixed + Dense` | 普通固定拓扑 MAS |
| Fixed | Topology-faithful | `Fixed + TF-Global` | 验证 topology-faithful propagation 本身是否有用 |
| Learned SATA | Dense / Local | `SATA + Dense` | 学到了图但不严格执行图，检查是否只是“可视化拓扑” |
| Learned SATA | Topology-faithful | `SAMAS` | 完整方法 |

推荐表：

| Variant | GSM8K | MATH | MMLU | AQUA | MultiArith | SVAMP | HumanEval | Avg. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Fixed + Dense` | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| `Fixed + TF-Global` | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| `SATA + Dense` | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| `SAMAS` | 96.66 | 95.50 | 79.50 | 89.76 | 100.00 | 96.33 | 100.00 | 93.97 |

预期论证：

- `SAMAS > SATA + Dense`：说明 learned topology 必须被真实执行，而不是只学一个图。
- `SAMAS > Fixed + TF-Global`：说明 topology-faithful propagation 需要和 state-aware learned topology 配合。
- `SATA + Dense ≈ Fixed + Dense`：说明只学习 topology 但不约束信息流是不够的。

### 5.2.3 SATA component ablation

| Variant | 去掉什么 | 对应 claim | 优先级 |
|---|---|---|---|
| `w/o state` | 不使用当前 agent thought states | state-aware routing 是否必要 | P0 |
| `task-only routing` | 只根据 query / task embedding 路由 | 动态状态是否优于静态任务条件 | P0 |
| `w/o sparsity loss` | `alpha1=0` | 稀疏通信是否必要 | P0 |
| `w/o balance loss` | `alpha2=0` | 是否避免 routing collapse | P0 |
| `w/o load pressure` | 去掉 receiver load pressure | 是否避免部分 agent 过载 | P1 |
| `w/o edge memory` | 去掉长期 edge utility / bias | topology evolution 是否需要历史记忆 | P1 |
| `Top-K sensitivity` | K = 1, 2, 4, full, auto | 通信预算敏感性 | P1 |

推荐表：

| Variant | GSM8K | MATH | MMLU | Avg. | Tokens/sample | Active edges | Routing entropy |
|---|---:|---:|---:|---:|---:|---:|---:|
| `SAMAS` | 96.66 | 95.50 | 79.50 | 90.55 | existing | TBD | TBD |
| `w/o state` | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| `task-only routing` | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| `w/o sparsity` | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| `w/o balance` | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

说明：SATA 组件消融建议先在 `GSM8K/MATH/MMLU` 三个代表任务上做，稳定后再扩展到七个 benchmark。

### 5.2.4 Feedback optimization ablation

| Variant | 目的 |
|---|---|
| `frozen initial router` | 验证不是初始化拓扑天然有效 |
| `random router no update` | 验证不是随机 sparse routing 就足够 |
| `reward shuffled` | 验证 correctness feedback 与 topology credit assignment 有关 |
| `no structural regularization` | 验证 regularizer 对 sparse/balanced topology 的作用 |

这一小节可以和训练曲线联动写，不一定需要独立大表。

---

## 6. 5.3 Efficiency and Optimization Analysis：成本与优化过程

### 6.1 这一节要回答的问题

`RQ3: Does SAMAS provide a favorable cost-performance trade-off, and how does optimization behave across tasks?`

这节建议把 `token cost`、`runtime`、`training dynamics` 合在一起，因为它们都解释系统可训练性和效率。

### 6.2 当前 cost/runtime 数据

| Benchmark | Score | Total tokens | Train time | Eval time | Rough tokens / eval sample |
|---|---:|---:|---:|---:|---:|
| `GSM8K` | 96.66 | 32.76M | 6330.10s | 16497.31s | 24.84K |
| `MATH` | 95.50 | 5.65M | 7436.53s | 4854.49s | 28.26K |
| `MMLU` | 79.50 | 8.58M | 5636.09s | 5094.85s | 42.89K |
| `AQUA` | 89.76 | 9.92M | 7036.12s | 6256.95s | 39.06K |
| `MultiArith` | 100.00 | 6.08M | 5914.87s | 4933.05s | 33.78K |
| `SVAMP` | 96.33 | 8.50M | 6103.38s | 6298.45s | 28.34K |
| `HumanEval` | 100.00 | 4.69M | 6242.26s | 5148.64s | 28.57K |

注意：`Rough tokens / eval sample` 是 `total_tokens / eval_samples`，包含训练和评估 token，不等同于纯 inference tokens/sample。若要严谨证明效率，需要从 `cost_records.json` 中拆分 train/eval prompt/completion tokens。

### 6.3 必须补的 cost-matched 对比

仅报告 `SAMAS` token cost 不能证明稀疏 routing 省成本。建议补：

| Method | 比较意义 |
|---|---|
| `Complete Graph` | dense communication 成本上界 |
| `Chain` | 低成本 sequential baseline |
| `Random Sparse` | same edge budget 的随机稀疏图 |
| `SAMAS` | learned sparse topology |

推荐表：

| Dataset | Method | Accuracy | Total tokens | Eval tokens/sample | Eval time/sample | Active edges/round |
|---|---|---:|---:|---:|---:|---:|
| GSM8K | Complete Graph | TBD | TBD | TBD | TBD | all |
| GSM8K | Chain | TBD | TBD | TBD | TBD | low |
| GSM8K | Random Sparse | TBD | TBD | TBD | TBD | matched |
| GSM8K | `SAMAS` | 96.66 | 32.76M | TBD | 12.51s | TBD |

### 6.4 Optimization dynamics

当前七个 run 的 loss 起止：

| Benchmark | Loss Start → End | 可以怎么解释 |
|---|---:|---|
| `GSM8K` | 6.2364 → 0.1308 | 明显收敛 |
| `MATH` | 5.9617 → 0.1318 | 明显收敛 |
| `MMLU` | 38.7614 → 43.1118 | loss 上升，说明 9-agent heterogeneous setting 方差更高 |
| `AQUA` | 4.4710 → 0.1302 | 明显收敛，但末轮 batch accuracy 低，需看完整曲线 |
| `MultiArith` | 5.9937 → 0.1312 | 明显收敛 |
| `SVAMP` | 6.1326 → 0.1313 | 明显收敛 |
| `HumanEval` | 13.0824 → 7.4134 | 下降但仍较高，代码生成任务结构优化更难 |

推荐图：

- `Figure 1`: seven-benchmark training loss curves。
- `Figure 2`: training batch accuracy curves。
- `Figure 3`: token accumulation over training/evaluation。

写作口径：

> Arithmetic benchmarks generally show stable convergence, while MMLU and HumanEval expose harder optimization regimes due to larger role heterogeneity or code-generation complexity.

---

## 7. 5.4 Learned Topology Analysis：拓扑结构分析

### 7.1 这一节要回答的问题

`RQ4: What communication structures does SAMAS learn, and are they interpretable?`

这一节是你的方法特色，建议不要只放 heatmap，而是按四种证据写。

### 7.2 Edge heatmap and topology evolution

已有图形：

- `analysis/run_gsm8k/04-29-13-21/edge_heatmap.png`
- `analysis/run_math/04-29-13-21/edge_heatmap.png`
- `analysis/run_mmlu/04-29-13-21/edge_heatmap.png`
- `analysis/run_aqua/04-29-13-21/edge_heatmap.png`
- `analysis/run_multiarith/04-29-13-21/edge_heatmap.png`
- `analysis/run_svamp/04-29-13-21/edge_heatmap.png`
- `analysis/run_humaneval/04-29-13-21/edge_heatmap.png`

建议主文只放一个 panel：

| Panel | 内容 | 用途 |
|---|---|---|
| A | `GSM8K` heatmap | compact math agents 形成强互通 |
| B | `MATH` heatmap | competition math 结构是否类似 GSM8K |
| C | `MMLU` heatmap | heterogeneous agents 形成更稀疏的跨域结构 |
| D | `HumanEval` heatmap or embedding | code-generation agents 是否形成 programming-centric structure |

### 7.3 Correct-vs-incorrect topology

已有完整 `correct_vs_incorrect.png` 的主要是 `GSM8K/MATH/MMLU`。建议这部分先写三大任务，不强行覆盖七个。

写作方式：

- 如果 correct samples 更依赖某些关键边，可以写 “successful reasoning correlates with specific communication pathways”。
- 如果差异不明显，就写成 diagnostic evidence，不要过度 claim。

### 7.4 Expert pool discovery

已有 pool discovery 可以作为 `learned embedding` 的解释证据。

| Benchmark | Agents | Agreement | 写作建议 |
|---|---:|---:|---|
| `GSM8K` | 4 | 33.3% | 谨慎，小 agent set 聚类空间太小 |
| `MATH` | 4 | 33.3% | 谨慎 |
| `MMLU` | 9 | 63.9% | 重点分析 |
| `HumanEval` | 5 | 90.0% | 可作为 qualitative highlight，但需检查 agent list 和聚类口径 |
| `AQUA` | 4 | 33.3% | 谨慎 |
| `MultiArith` | 4 | 33.3% | 谨慎 |
| `SVAMP` | 4 | 50.0% | 可轻度讨论 |

建议正文重点写 `MMLU`：

- `{Critic, Economist}`
- `{Doctor, Lawyer}`
- `{Historian, Mathematician}`
- `{Programmer, Psychologist, KnowledgeableExpert}`

不要把 4-agent 任务的 33.3% 写成失败或成功；应写小规模 agent set 中 pool agreement 分辨率有限。

### 7.5 Centrality and routing load

可从 `centrality.png`、`sata_routing.png` 支撑两点：

1. 哪些 expert 在任务中成为 communication hub；
2. `balance` / `load pressure` 是否避免所有信息流塌缩到单个 agent。

推荐表：

| Benchmark | Top central agent(s) | Interpretation | 是否支持方法 claim |
|---|---|---|---|
| GSM8K | TBD | math specialist collaboration | TBD |
| MATH | TBD | competition-math reasoning roles | TBD |
| MMLU | TBD | cross-domain bridge roles | TBD |
| HumanEval | TBD | programming expert role | TBD |

---

## 8. 表格与图形最终规划

### Table 1：Main Results across Seven Benchmarks

- 行：methods。
- 列：`GSM8K/MATH/MMLU/AQUA/MultiArith/SVAMP/HumanEval/Avg./Cost`。
- 当前 `SAMAS` 行可填完整，对比方法先 `TBD`。

### Table 2：Core 2 × 2 Ablation

- 行：`Fixed+Dense`、`Fixed+TF-Global`、`SATA+Dense`、`SAMAS`。
- 列：至少 `GSM8K/MATH/MMLU/Avg.`，最终可扩展七个 benchmark。

### Table 3：SATA Component Ablation

- 行：`w/o state`、`w/o sparsity`、`w/o balance`、`w/o load pressure`、`w/o edge memory`。
- 列：accuracy、tokens/sample、active edges、routing entropy。

### Table 4：Efficiency / Cost

- 行：dataset × method。
- 列：accuracy、total tokens、eval tokens/sample、latency、active edges/round。

### Figure 1：Training Dynamics

- 七个 benchmark 的 loss 曲线，或分成 math tasks / knowledge-code tasks 两张图。

### Figure 2：Topology Heatmap Panel

- `GSM8K`、`MATH`、`MMLU`、`HumanEval` 四宫格。

### Figure 3：Topology Diagnostics

- correct-vs-incorrect topology。
- centrality / routing load。
- embedding space / pool discovery。

---

## 9. 补跑优先级

### P0：必须补，决定第五节说服力

1. 主表 baseline：`Direct Answer`、`CoT`、`Chain`、`Complete Graph`、`Random Sparse`。
2. 核心 `2 × 2` 消融：`Fixed+Dense`、`Fixed+TF-Global`、`SATA+Dense`、`SAMAS`。
3. `SATA` P0 消融：`w/o state`、`w/o sparsity`、`w/o balance`。
4. 将 `AQUA/MultiArith/SVAMP/HumanEval` 的 `eval_records` 补导出到 `analysis_summary.json`，让七个 benchmark 的 performance 与 topology analysis 口径统一。

### P1：强烈建议补

1. `Self-Consistency`、`LLM-Debate`、`Star/Tree`。
2. 多 seed：`42/43/44`，报告 `mean ± std`。
3. active edges、routing entropy、load variance。
4. train/eval token 拆分，避免只用 total token。

### P2：可放 appendix 或 future work

1. `GPTSwarm/G-Designer/AgentPrune/AFlow/ARG-Designer`。
2. misinformation injection / agent perturbation。
3. cross-task transfer：`GSM8K → SVAMP/MultiArith`，`MATH → AQUA`。
4. cross-backbone transfer。

---

## 10. 最终写作主线

第五节建议围绕这四句话展开：

1. **Performance**：`SAMAS` 在七个 benchmark 上给出统一评估，平均分为 `93.97`，覆盖数学推理、多领域知识、鲁棒算术和代码生成。
2. **Necessity**：通过 `2 × 2` 和 `SATA` 消融证明性能来自 state-aware learned topology 与 topology-faithful propagation 的配合，而不是更多 agent 或更密通信。
3. **Efficiency and Optimization**：通过 token/time/active-edge 与 training dynamics 说明稀疏路由的成本收益和不同任务的优化难度。
4. **Interpretability**：通过 heatmap、centrality、pool discovery、correct-vs-incorrect topology 展示 learned communication topology 的结构意义。

一句话总结：第五节不要写成“若干结果截图和三张表”，而要写成“七个 benchmark 的总性能 + 机制消融 + 成本优化 + 拓扑解释”的完整实验故事。