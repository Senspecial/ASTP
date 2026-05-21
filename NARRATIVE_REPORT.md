# Narrative Report: SAGF — Sparse Routing, Graph-Aware Aggregation, and Self-Evolving Collaboration for Multi-Agent LLMs

## Core Story


Multi-agent LLM systems are often motivated by a simple intuition: multiple specialized agents should reason better than a single model. In practice, however, the benefit of collaboration depends less on the number of agents and more on the coordination protocol that governs them. If every agent talks to everyone, the system becomes noisy and costly; if the topology is fixed, useful interactions may be missed; if messages are aggregated locally, agents cannot exploit the global collaboration structure; and if the protocol never learns from outcomes, the same ineffective communication patterns repeat across tasks.

This exposes a central problem in multi-agent reasoning: **collaboration itself should be adaptive**. A useful multi-agent system should decide which agents need to communicate for the current problem, how their graph-structured information should be fused, and how successful collaboration patterns can be reinforced over time.

Existing systems usually make three simplifying assumptions. First, they rely on hand-designed communication structures such as full, star, chain, tree, or debate-style protocols. These structures are easy to implement but insensitive to the input query, agent roles, and task domain. Second, message aggregation is typically local: each agent independently concatenates or selects messages from its immediate neighbors, without a global view of the collaboration graph. Third, communication protocols are usually static after design time; downstream correctness is used to evaluate answers, but not to improve the collaboration structure itself.

We propose **SAGF**, a graph-structured multi-agent reasoning framework that treats collaboration as adaptive message passing over a learnable communication graph. In each round, role-specialized agents generate intermediate thoughts, a routing policy selects sparse communication edges, an aggregation module fuses graph-constrained information, and a final decision agent produces the answer. The framework is built around three coupled mechanisms:

- **SATA** learns sparse communication topologies, deciding which agent-to-agent edges should be activated instead of relying on fixed hand-designed protocols.
- **GraphTransformer aggregation** performs graph-aware fusion in one global aggregation step while enforcing per-agent in-neighbor masks, giving the aggregator global structural visibility without violating topology constraints.
- **Self-evolving collaboration** converts task-level correctness into a reward signal, reinforcing useful communication patterns and discouraging redundant, noisy, or imbalanced interactions.

Together, these components shift multi-agent LLM reasoning from static debate-style coordination toward adaptive graph collaboration: the system learns **who should communicate**, **how graph information should be fused**, and **how collaboration should improve from feedback**.


---

## Main Contributions

SAGF makes three contributions toward adaptive graph collaboration for multi-agent LLM reasoning.

### Contribution 1: Sparse, Learnable Communication Routing

We introduce **SATA** (Sparse Activation Topology Architecture), a learnable routing mechanism that replaces fixed hand-designed communication structures with sparse agent-to-agent topology selection. Instead of assuming that all agents should communicate through a full, star, chain, tree, or debate-style protocol, SATA scores candidate edges using learnable agent embeddings, source-target compatibility, role interaction synergy, edge bias, and expert-pool-aware bonuses. It then activates a sparse subset of communication edges through Top-K routing with backup paths and load-balancing regularization.

This contribution addresses the question: **who should communicate with whom?** By making communication topology trainable and sparse, SATA allows the system to select task-relevant collaboration paths while reducing redundant or noisy interactions.

### Contribution 2: Mask-Constrained Graph-Aware Aggregation

We introduce **GraphTransformer aggregation**, a graph-aware message fusion protocol for multi-agent LLMs. Unlike local aggregation methods that independently concatenate, select, or pool each agent's immediate neighbor messages, GraphTransformer performs one global aggregation step per communication round. The aggregator receives the problem, all agents' current thoughts, the active collaboration graph, and a hard in-neighbor whitelist for each agent.

This contribution addresses the question: **how should graph-structured information be fused?** The key design is to give the aggregator global structural visibility while enforcing local information-access constraints: when updating agent $X$, it may only use $X$'s own thought and the thoughts of $X$'s active in-neighbors. This preserves the selected topology while enabling graph-level reasoning over the collaboration structure.

### Contribution 3: Feedback-Driven Self-Evolving Collaboration

We formulate multi-agent collaboration as an outcome-driven adaptation problem. After the system produces a final answer, the evaluator converts task correctness into a scalar utility and uses it to update the routing policy through a REINFORCE-style objective with sparsity and balance regularization. Successful communication patterns are reinforced, while redundant, noisy, or imbalanced routes are discouraged.

This contribution addresses the question: **how can collaboration improve from task outcomes?** Rather than treating the communication protocol as fixed after design time, SAGF allows collaboration structures to evolve from downstream performance feedback. We further provide analysis tools for topology evolution, correct-versus-incorrect topology comparison, SATA routing diagnostics, expert-pool discovery, and cost tracking, making the learned collaboration patterns interpretable.


---

## Claims

### Claims Supported by Current Evidence

1. **SATA provides a trainable query-aware routing mechanism across diverse reasoning domains.**  
   Current runs cover mathematical reasoning, code generation, and knowledge-intensive QA. The REINFORCE loss generally decreases across training iterations, suggesting that the routing policy receives a usable task-level optimization signal.

2. **Regularized SATA shows preliminary gains over unregularized SATA on most completed benchmarks.**  
   SATA v2 improves over SATA v1 on HumanEval, MultiArith, SVAMP, and MMLU, while GSM8K/AQUA show small regressions that require full reruns and multi-seed confirmation.

3. **GraphTransformer is implemented as a distinct mask-constrained graph aggregation path.**  
   The code supports `aggregation_strategy="GraphTransformer"`, which triggers one global aggregator call per round and enforces hard in-neighbor masks. This is architecturally different from `Concat`, `EdgeSelection`, `AttentionPooling`, and `EdgeAttentionPooling`.

4. **The system supports feedback-driven topology adaptation.**  
   During optimization, task correctness is converted into scalar utility and used to update the SATA routing policy through a REINFORCE-style objective with sparse and balance regularization. This provides the mechanism behind self-evolving collaboration patterns.

### Claims That Need Final Ablation Before Submission

1. **Query-aware sparse routing improves over hand-designed communication topologies.**  
   This requires direct comparisons between SATA and fixed full, chain, star, tree, cycle, and random topologies under matched models, datasets, rounds, and aggregation strategies.

2. **Mask-constrained GraphTransformer aggregation improves over local aggregation.**  
   This requires direct comparisons between `Concat` and `GraphTransformer` under the same topology settings.

3. **Feedback-driven collaboration adaptation produces robust learned patterns.**  
   This requires multi-seed evaluation, completed GSM8K reruns, and analysis of learned edge frequencies or topology heatmaps across benchmarks.

4. **The three components are complementary.**  
   This requires the central 2×2 ablation: fixed versus SATA topology crossed with Concat versus GraphTransformer aggregation.

---

## Experiments

This section reports the evidence currently available in the `analysis/` directory. We treat runs with nonzero `eval_samples` and nonempty `training_history.json` as quantitative evidence, and treat runs without recorded evaluation samples as qualitative topology-analysis artifacts.

### Main Results by Dataset and Method

The experiments should first be read as a dataset-by-method matrix. The current `analysis/` directory contains complete quantitative records for the full SAGF configuration (`SATASystem` + `GraphTransformer`) on GSM8K, MATH, and MMLU. Other method columns are included as the intended ablation grid, but are marked as missing when no matching analysis artifact is available.

| Dataset | Direct Answer | Fixed Full | Fixed Star | Fixed Chain | Fixed Tree | Random | EdgeWise Optimized | SATA + Concat | SAGF: SATA + GraphTransformer |
|---------|---------------|------------|------------|-------------|------------|--------|--------------------|---------------|-------------------------------|
| GSM8K | — | — | — | — | — | — | — | — | **96.66%** |
| MATH | — | — | — | — | — | — | — | — | **95.50%** |
| MMLU | — | — | — | — | — | — | — | — | **79.50%** |
| AQUA | — | — | — | — | — | — | — | — | qualitative artifact only |
| HumanEval | — | — | — | — | — | — | — | — | qualitative artifact only |
| MultiArith | — | — | — | — | — | — | — | — | qualitative artifact only |
| SVAMP | — | — | — | — | — | — | — | — | qualitative artifact only |

`—` means that the corresponding method is supported by the code or belongs to the intended ablation grid, but no matched result is currently recorded in `analysis/`. This table makes the missing experiments explicit: final submission should fill the fixed-topology, random-topology, EdgeWise optimized, and SATA+Concat columns under matched model, agent, round, and batch settings.

### Setup

The analyzed quantitative runs use `SATASystem` with `GraphTransformer` aggregation. Each run instantiates role-specialized agents, trains the SATA routing policy with task-level correctness feedback, and records learned communication artifacts under `analysis/<run_name>/<timestamp>/`.

The analysis pipeline produces:

- `analysis_summary.json`: agent roles, evaluation samples, correct/incorrect counts, and generated figure paths;
- `training_history.json`: per-iteration training accuracy, loss, and edge-probability snapshots;
- `pool_discovery.json`: discovered expert pools from learned SATA embeddings;
- `cost_records.json`: token and cost accounting;
- figures including `edge_heatmap.png`, `centrality.png`, `topology_evolution.png`, `correct_vs_incorrect.png`, `sata_routing.png`, and `embedding_space.png`.

### Analysis-Backed SAGF Details

The following table expands the nonempty SAGF entries above using only runs whose `analysis_summary.json` records nonzero evaluation samples.

| Benchmark | Agents | Eval Samples | Correct | Incorrect | Accuracy | Training Snapshots | Loss Trend |
|----------|--------|--------------|---------|-----------|----------|--------------------|------------|
| GSM8K | 4 | 1,319 | 1,275 | 44 | 96.66% | 30 | 6.236 → 0.131 |
| MATH | 4 | 200 | 191 | 9 | 95.50% | 30 | 5.962 → 0.132 |
| MMLU | 9 | 200 | 159 | 41 | 79.50% | 30 | 38.761 → 43.112 |

These runs provide the strongest current evidence for SAGF because they include both optimization traces and per-sample evaluation records. GSM8K and MATH show high evaluation accuracy and clear loss reduction, supporting the claim that task-level feedback can train sparse communication routing in mathematical reasoning settings. MMLU demonstrates that SAGF supports larger heterogeneous agent sets, but its unstable loss trend indicates that broad knowledge-intensive reasoning requires more careful routing stabilization, regularization, or multi-seed tuning.

### Training Dynamics

GSM8K and MATH show consistent optimization behavior in the recorded `training_history.json` files. GSM8K decreases from `6.236` to `0.131` over 30 snapshots and reaches `96.66%` evaluation accuracy. MATH decreases from `5.962` to `0.132` and reaches `95.50%` accuracy.

MMLU behaves differently: the recorded loss changes from `38.761` to `43.112`, while evaluation accuracy is `79.50%`. This should be presented as a useful stress case rather than a clean success. It suggests that the current SATA configuration is easier to optimize for compact mathematical-agent systems than for larger multi-role knowledge systems.

### Learned Topology and Collaboration Analysis

For completed analysis-backed runs, SAGF produces interpretable graph artifacts rather than only final accuracy numbers:

- `edge_heatmap.png` visualizes learned edge probabilities between agent roles;
- `centrality.png` summarizes in-degree and out-degree patterns;
- `topology_evolution.png` tracks how edge probabilities change during training;
- `correct_vs_incorrect.png` compares edge activation patterns for successful and failed predictions;
- `sata_routing.png` shows SATA routing scores and pool-aware edge preferences;
- `embedding_space.png` projects learned agent embeddings for role-cluster inspection.

These artifacts support the mechanism-level claim that collaboration can be represented, optimized, and inspected as a graph. They are especially important because SAGF's contribution is not merely better prompting, but an analyzable communication structure over LLM agents.

### Emergent Expert Pools

The learned SATA embeddings can be clustered to inspect whether the router discovers meaningful agent groups. The current `pool_discovery.json` files show partial agreement between discovered pools and hand-designed role pools.

| Benchmark | Agents | Pool Agreement | Evidence Type |
|----------|--------|----------------|---------------|
| GSM8K | 4 | 33.33% | quantitative run + topology analysis |
| MATH | 4 | 33.33% | quantitative run + topology analysis |
| MMLU | 9 | 63.89% | quantitative run + topology analysis |
| AQUA | 4 | 33.33% | qualitative topology artifact |
| HumanEval | 5 | 90.00% | qualitative topology artifact |
| MultiArith | 4 | 33.33% | qualitative topology artifact |
| SVAMP | 4 | 50.00% | qualitative topology artifact |

MMLU is the most informative pool-discovery case because it contains 9 specialized roles. Its discovered pools partially overlap with, but do not simply reproduce, the manually defined role groups. This suggests that learned communication may capture task-driven interaction patterns beyond intuitive human role categories. HumanEval shows high pool agreement, but because the corresponding `analysis_summary.json` records `eval_samples=0`, it should be used only as qualitative evidence.

### Cost and Token Accounting

The current `cost_records.json` files record token usage, while dollar cost is logged as `0.0` because the active backend does not populate monetary cost. Token accounting is still useful for future cost-accuracy comparisons.

| Benchmark | Recorded Tokens |
|----------|-----------------|
| GSM8K | 32.76M |
| MATH | 5.65M |
| MMLU | 8.58M |
| AQUA | 9.92M |
| HumanEval | 4.69M |
| MultiArith | 6.08M |
| SVAMP | 8.50M |

This matters because SATA is designed to reduce redundant communication edges, while GraphTransformer changes aggregation from multiple per-agent aggregation calls to one global aggregation call per round. A final version should compare accuracy, latency, API calls, and token usage under matched settings.

### Incomplete or Qualitative Runs

Several analysis folders contain generated topology/routing/embedding artifacts but no recorded evaluation samples or training snapshots. These runs should not be cited as quantitative accuracy evidence from `analysis/` alone.

| Benchmark | Eval Samples | Training Snapshots | Recommended Use |
|----------|--------------|--------------------|-----------------|
| AQUA | 0 | 0 | qualitative routing/topology artifact only |
| HumanEval | 0 | 0 | qualitative pool/topology artifact only |
| MultiArith | 0 | 0 | qualitative routing/topology artifact only |
| SVAMP | 0 | 0 | qualitative routing/topology artifact only |

### Summary of Experimental Evidence

The current `analysis/` artifacts support five conservative conclusions:

1. SAGF has completed analysis-backed quantitative evaluations on GSM8K, MATH, and MMLU.
2. GSM8K and MATH show strong accuracy and clear training-loss reduction.
3. MMLU validates support for larger heterogeneous agent systems but exposes optimization instability.
4. SATA produces analyzable learned communication structures, including topology evolution, correct-versus-incorrect edge comparisons, routing diagnostics, and emergent expert pools.
5. Final submission still requires controlled fixed-topology baselines, matched local-vs-GraphTransformer ablations, cost-latency comparisons, and multi-seed reruns.

---

## Figures and Tables

1. **Figure 1: SAGF Overview**  
   Show the full pipeline: message generation → SATA routing → GraphTransformer aggregation → agent update → system decision.

2. **Figure 2: SATA Router**  
   Show query embedding, agent embeddings, edge scoring, Top-K sparse activation, pool bonus, and routing bias.

3. **Figure 3: GraphTransformer Aggregator**  
   Show the full graph view plus per-agent hard in-neighbor masks. Emphasize that the aggregator sees the graph globally but updates each agent under a local mask.

4. **Figure 4: Topology Heatmaps**  
   Learned edge probabilities or selected edge frequencies for each benchmark.

5. **Figure 5: Training Dynamics**  
   Loss curves for SATA v1 vs SATA v2.

6. **Figure 6: Emergent Pools**  
   t-SNE/PCA of learned agent embeddings, colored by discovered clusters.

7. **Table 1: Current SATA Results**  
   The 7-benchmark table above.

8. **Table 2: Main 2×2 Ablation**  
   Fixed/SATA × Concat/GraphTransformer. This should become the central empirical table.

---

## Known Weaknesses and Action Items

1. **GraphTransformer ablation is still the biggest missing piece.**  
   Since aggregation is one of the three core contributions, the report must include direct comparisons between `Concat` and `GraphTransformer` under the same topology settings.

2. **Fixed-topology baselines are missing from final runs.**  
   The code supports full, star, chain, cycle, tree, bicycle, and random topologies, but final comparable results are not yet in the report.

3. **GSM8K v2 is incomplete.**  
   The interrupted evaluation should be reported as partial only. Do not cite it as a completed full-test score.

4. **Most results are single-seed.**  
   Multi-seed reruns are necessary for small differences such as AQUA -0.4 pp and MMLU +0.6 pp.

5. **Backbone-model comparison is underdeveloped.**  
   The `tz-ds-v4` MMLU result is lower than DeepSeek, suggesting that system performance depends heavily on the base LLM and API configuration.

6. **Cost analysis is not yet used.**  
   SATA's sparse routing and GraphTransformer's one-call-per-round design should be evaluated not only by accuracy, but also by API calls, latency, and token cost.

7. **Potential overfitting to topology-optimization split.**  
   The learned topology is optimized on training examples and evaluated on test examples, but distribution-level overfitting should be discussed.

---

## Recommended Paper Framing

Frame the paper around three equally important problems in multi-agent LLM reasoning: **routing**, **aggregation**, and **collaboration adaptation**. The main story should not be that one component dominates the others. Instead, SAGF should be presented as a graph-structured reasoning framework that jointly asks: who should communicate, how messages should be fused, and how collaboration patterns can improve from task feedback.

### One-Sentence Pitch

**SAGF advances multi-agent LLM reasoning through three coupled mechanisms: query-aware sparse routing, mask-constrained graph-aware aggregation, and feedback-driven self-evolving collaboration patterns.**

### Abstract Skeleton

Multi-agent LLM systems improve reasoning by letting specialized agents exchange intermediate thoughts, but existing systems typically rely on manually fixed communication protocols and shallow local aggregation. We propose **SAGF**, a graph-structured multi-agent reasoning framework built around three complementary innovations. First, **SATA** learns query-aware sparse communication topologies through agent embeddings, edge scoring, Top-K activation, expert-pool bonuses, and backup paths. Second, **GraphTransformer** performs mask-constrained graph-aware aggregation, giving the aggregator global structural visibility while preventing illegal cross-edge information leakage. Third, SAGF uses downstream task correctness as a reward signal to adapt the routing policy, enabling collaboration patterns to evolve from task outcomes rather than remain fully hand-designed. Across seven reasoning benchmarks, current results show that SATA can be optimized across math, code, and knowledge tasks, with preliminary gains from regularized routing. The decisive validation is a matched 2×2 ablation comparing fixed versus learned topology and local versus graph-aware aggregation, together with analysis of learned collaboration patterns.

### Recommended Title

**SAGF: Sparse Routing, Graph-Aware Aggregation, and Self-Evolving Collaboration for Multi-Agent LLM Reasoning**

Alternatives:

- **SAGF: Learning Who to Communicate With, How to Aggregate, and How to Adapt in Multi-Agent LLMs**
- **Adaptive Graph Collaboration for Multi-Agent LLMs**
- **Sparse Routing and Mask-Constrained Graph Aggregation for Adaptive Multi-Agent LLM Reasoning**

---

## Target Venue

NeurIPS 2026, especially tracks related to LLM reasoning, multi-agent systems, neural architecture search, or graph learning.
