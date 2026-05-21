# Literature Review: Writing Methods & Structural Patterns in Multi-Agent System (MAS) Papers

**Source**: 10 local PDFs in `mas/` directory  
**Date**: 2026-04-29  
**Focus**: Paper writing methods, section structures, and presentation patterns for MAS topology/collaboration papers

---

## Paper Inventory

| # | Paper | Venue | Year | Focus |
|---|-------|-------|------|-------|
| 1 | **GPTSwarm**: Language Agents as Optimizable Graphs | ICML 2024 | 2024 | Graph-based agent framework + edge/node optimization |
| 2 | **AgentPO**: Enhancing Multi-Agent Collaboration via Reinforcement Learning | ICLR 2026 | 2026 | RL-trained Collaborator agent within fixed topologies |
| 3 | **CARD**: Towards Conditional Design of Multi-Agent Topological Structures | ICLR 2026 | 2026 | Conditional graph generation for environment-adaptive topologies |
| 4 | **EIB-Learner**: Understanding Information Propagation Effects of Communication Topologies | EMNLP 2025 | 2025 | Causal analysis of topology sparsity + dual-view GNN topology learner |
| 5 | **AMAS**: Adaptively Determining Communication Topology for LLM-based Multi-agent System | EMNLP 2025 (Industry) | 2025 | Dynamic graph selector for query-adaptive topologies |
| 6 | **NetSafe**: Exploring the Topological Safety of Multi-agent System | Findings of ACL 2025 | 2025 | Topological safety analysis under adversarial attacks |
| 7 | **G-Safeguard**: Topology-Guided Security Lens and Treatment on LLM-based MAS | ACL 2025 | 2025 | GNN-based attack detection + topological remediation |
| 8 | **MPAS**: Breaking Sequential Constraints of Multi-Agent Communication Topologies via Individual-Epistemic Message Propagation | AAAI 2026 | 2026 | Node-wise message passing breaking sequential DAG constraints |
| 9 | **ARG-Designer**: Assemble Your Crew: Automatic Multi-agent Communication Topology Design via Autoregressive Graph Generation | AAAI 2026 | 2026 | Autoregressive generative model for topology construction |
| 10 | **MASS**: Multi-Agent Design: Optimizing Agents with Better Prompts and Topologies | ICLR 2026 | 2026 | Joint prompt + topology optimization via multi-stage search |

---

## Structural Patterns Across Papers

### Common Section Templates

**Pattern A — Method Paper (most common, 7/10 papers)**
```
1. Introduction          (~1.5 pages)
2. Related Work           (~1 page)
3. Problem Formulation / Preliminaries  (~0.5-1 page)
4. Method (named section)  (~2-3 pages)
5. Experiments             (~2-3 pages)
6. Conclusion              (~0.5 page)
```
Used by: GPTSwarm, AgentPO, CARD, EIB-Learner, AMAS, ARG-Designer, MASS

**Pattern B — Analysis + Method Paper (2/10 papers)**
```
1. Introduction
2. Problem Definition / Formulation
3. Analysis of [Phenomenon]   ← empirical analysis BEFORE method
4. Proposed Method
5. Experiments
6. Conclusion
```
Used by: EIB-Learner (analysis of error/insight propagation before method), MASS (design space analysis before optimization)

**Pattern C — Framework + Safety Paper (1/10 paper)**
```
1. Introduction
2. Related Work (by research thread)
3. Methodology (Framework + Attack + Evaluation)
4. Experiments
5. Conclusion
```
Used by: NetSafe (safety perspective)

### Key Structural Observations

1. **Problem formulation is always separate from the method.** Every paper dedicates a distinct subsection (usually §2 or §3) to formalizing MAS as a directed graph $\mathcal{G} = (\mathcal{V}, \mathcal{E})$, defining agents as nodes, edges as communication links, and the communication protocol as $K$ rounds of message passing. This convention is universal.

2. **The "Named Method" section is the centerpiece.** The core contribution always gets a dedicated section with the system name as header (e.g., "4. Conditional Agentic Graph Designer", "4. Our Proposed MPAS", "3. AMAS"). This section is typically 2-3 pages and contains:
   - Architecture overview (with reference to a main figure)
   - Component-by-component description
   - Optimization objective / training procedure
   - Algorithm pseudocode (7/10 papers include formal pseudocode)

3. **Related Work placement varies by venue.** ICLR/ICML papers tend to place Related Work at §2 (before method). AAAI papers sometimes defer it to §2 but keep it short. ACL/EMNLP papers follow NLP convention with Related Work at §2 organized by `\paragraph{}` categories.

---

## Writing Method Patterns

### Abstract Structure (consistent 5-part pattern)

All 10 papers follow nearly identical abstract structure:
1. **Context** — MAS + LLMs have shown promise for complex tasks (1-2 sentences)
2. **Problem/Gap** — Current topologies are fixed/static/suboptimal (1-2 sentences)  
3. **Approach** — "We propose [NAME], a [adjective] framework that..." (2-3 sentences)
4. **Results** — Concrete numbers: "+X% on Y benchmark" (1-2 sentences)
5. **Availability** — Code URL (most papers)

**Best practice observed**: AgentPO and CARD give specific quantitative results in the abstract ("+1.8% and +7.2%", "recovering over 40%"). GPTSwarm and MASS are more qualitative. **Specific numbers in abstracts are stronger.**

### Introduction Writing Pattern

Every paper follows a 4-stage introduction:

**Stage 1: Motivation hook** (1 paragraph)
- MAS outperforms single agents for complex tasks
- Cite 3-5 recent MAS frameworks (AutoGen, MetaGPT, CAMEL, ChatDev)

**Stage 2: Gap identification** (1-2 paragraphs)  
- Current approaches: (a) hand-designed topologies, (b) static after design time, (c) no adaptation
- Uses "However, ..." pivot sentence
- Often categorizes existing work into 2 categories then shows both are insufficient

**Stage 3: Approach overview** (1 paragraph)
- "To address this, we propose [NAME], ..."
- Brief description of key mechanisms
- Usually includes reference to Figure 1

**Stage 4: Contributions** (bulleted/numbered list)
- 2-4 specific contributions
- Format: "We propose/introduce/formalize X" or "We conduct/present Y"
- Often includes a "to the best of our knowledge, this is the first..." claim

**Distinctive technique**: CARD and EIB-Learner use an explicit **research question** framing in the introduction:
- CARD: defines AMACP protocol as a formal optimization problem with 3 objectives (Effectiveness, Cost-efficiency, Adaptiveness) in a highlighted box
- EIB-Learner: asks "why and when do sparse topologies help?" and "why and when do dense topologies underperform?"

### Related Work Organization

Three organizational patterns observed:

**Pattern 1: By topic category** (most common, 8/10)
- Uses `\paragraph{Category Name.}` formatting
- Typical categories: "Multi-Agent LLM Systems", "Communication Topology Optimization", "Graph-based Agent Frameworks"
- Each paragraph: 5-8 citations synthesized, ending with positioning statement

**Pattern 2: By research thread** (2/10, safety papers)
- NetSafe: "LLM Safety" → "Multi-agent Systems" → "Agent Safety"
- G-Safeguard: organized chronologically within safety context

**Key citations appearing across almost all papers** (citation hotspots):
- GPTSwarm (Zhuge et al., 2024) — cited in 9/10 papers
- MetaGPT (Hong et al., 2023) — cited in 8/10
- CAMEL (Li et al., 2023) — cited in 7/10
- AutoGen (Wu et al., 2023) — cited in 7/10
- AgentPrune / G-Designer (Zhang et al., 2025a,b) — cited in 6/10

### Method Section Writing Techniques

**Formalization pattern** (universal):
1. Define MAS as graph: $\mathcal{G} = (\mathcal{V}, \mathcal{E})$, nodes = agents, edges = communication
2. Define agent: $v_i = \{Role_i, State_i\}$ or $C_i = \{Base_i, Role_i, Mem_i, Plugin_i\}$
3. Define communication round: $K$ rounds, topological sort for execution order
4. Define objective: $\max_{\mathcal{G}} \phi(\mathcal{G}(\mathcal{Q}))$ — maximize utility over topology space

**Component description pattern**:
- Each major component gets a `\paragraph{Component Name.}` or subsection
- Start with "what it does" (1 sentence), then "how it works" (formulas + text)
- Include at least one equation per component
- Reference the architecture figure for visual grounding

**Algorithm pseudocode** (7/10 papers):
- GPTSwarm: Algorithm 1 (Graph Execution), Algorithm 2 (Edge Optimization with REINFORCE), Algorithm 3 (Node Optimization)
- MPAS: Algorithm 1 (Sequential execution), Algorithm 2 (Message propagation protocol)
- ARG-Designer: autoregressive generation loop
- AgentPO: GRPO optimization
- **Best practice**: Side-by-side algorithm comparison (MPAS shows sequential vs. parallel)

### Experiment Section Structure

**Universal structure** across all 10 papers:
```
§X.1 Setup
  - Datasets (with citations and sizes)
  - Baselines (numbered list, 5-8 methods)
  - Implementation Details (model, hyperparameters)
  - Evaluation Metrics

§X.2 Main Results
  - Large comparison table (Table 1 or 2)
  - Bold best, underline second-best
  - Δ improvement column

§X.3 Ablation Study / Analysis
  - Component ablation (remove each part)
  - Or: parameter sensitivity, topology analysis

§X.4 [Optional] Additional Analysis
  - Visualization, case study, efficiency comparison
```

**Table formatting conventions**:
- Use `\toprule`, `\midrule`, `\bottomrule` (booktabs)
- **Bold** best result, ___underline___ second-best
- Group baselines by category (single-agent / multi-agent / ours)
- Include average column or Δ improvement
- AgentPO: splits table by backbone model (Llama-3.2 vs Llama-3.1)
- CARD: splits by static vs dynamic environment conditions

**Common benchmarks** across these papers:
- MATH, GSM8K (math reasoning)
- HumanEval (code generation)
- MMLU (knowledge QA)
- GAIA (general agent tasks)
- Mini Crosswords (puzzle solving)

### Figure Usage Patterns

**Figure 1 (Hero Figure)**: Always an architecture/pipeline overview
- GPTSwarm: 3-level hierarchy (Node → Agent → Swarm) with optimization arrows
- CARD: 4-stage pipeline (Agent Representation → Graph Generation → Training → Runtime Adaptation)
- AgentPO: Multiple topology configurations (Feed-forward, Feedback, Debate, Role Assignment)
- MPAS: Side-by-side comparison of Sequential vs Message-Passing execution
- ARG-Designer: Comparison of template modification (existing) vs autoregressive generation (ours)

**Key observation**: The hero figure in CARD, ARG-Designer, and AMAS explicitly contrasts "existing approach" vs "our approach" visually — this is highly effective for positioning.

**Figure 2**: Usually the detailed method architecture or empirical results
- CARD: Detailed encoder-decoder architecture with condition adaptation
- G-Safeguard: Attack workflow showing progressive contamination
- MASS: Accuracy vs token cost tradeoff plot

### Conclusion Writing Pattern

Short (0.5 page), 3-part structure:
1. **Summary** — 2-3 sentences restating contributions (rephrased, not copied)
2. **Limitations** — 1-2 sentences acknowledging constraints
3. **Future work** — 1-2 concrete directions

**Notable**: ICLR 2026 papers (AgentPO, CARD, MASS) have slightly longer conclusions than AAAI/ACL papers.

---

## Key Writing Techniques Worth Adopting for SAGF

### 1. Formal Protocol Definition (from CARD)
CARD defines AMACP as a formal optimization problem with 3 named objectives in a highlighted box. This gives reviewers a clear, referenceable target. **SAGF should similarly formalize its 3-component framework.**

### 2. Dual-Algorithm Presentation (from MPAS)
MPAS shows Algorithm 1 (sequential) and Algorithm 2 (message-passing) side by side, making the contrast immediately visible. **SAGF could contrast fixed-topology execution vs. SATA-learned execution.**

### 3. Research-Question-Driven Structure (from EIB-Learner)
EIB-Learner asks "why and when" questions before proposing its method, building an empirical case for the design. **SAGF's three questions (who should communicate, how to aggregate, how to adapt) already follow this pattern — make them more prominent.**

### 4. Hero Figure with Explicit Contrast (from ARG-Designer, CARD)
The most effective hero figures show "before (existing)" and "after (ours)" side by side. **SAGF should show fixed topology → SATA-learned topology with concrete edge differences.**

### 5. Baseline Organization by Category (from AgentPO)
AgentPO groups baselines cleanly: CoT, Self-Consistency, Self-Refine, Multi-Agent Debate, Step-back Abstraction, Quality-Diversity, Role Assignment, EvoAgent. **SAGF should organize baselines into: single-agent, fixed-topology MAS, learned-topology MAS, and SAGF variants.**

### 6. Environment/Condition Ablation (from CARD)
CARD tests under dynamic conditions (model upgrades, tool changes). This goes beyond standard accuracy tables. **SAGF could test robustness to agent role changes or backbone model changes.**

### 7. Per-Model Backbone Tables (from AgentPO, AMAS)
Both AgentPO and AMAS show results across multiple backbone models (Llama-3.2, Llama-3.1, Qwen2.5). **SAGF currently only uses DeepSeek — multi-backbone results would strengthen the paper significantly.**

---

## Shared Formalization Conventions

All 10 papers share these formalization elements:

| Element | Common Notation | Papers Using It |
|---------|----------------|-----------------|
| MAS as graph | $\mathcal{G} = (\mathcal{V}, \mathcal{E})$ | 10/10 |
| Agent as node | $v_i \in \mathcal{V}$ | 10/10 |
| Communication rounds | $K$ or $T$ rounds | 10/10 |
| Adjacency matrix | $\mathbf{A} \in \{0,1\}^{N \times N}$ | 7/10 |
| In-neighbors | $\mathcal{N}_{in}(v_i)$ | 8/10 |
| Utility/reward | $\phi(\cdot)$ or $R(\cdot)$ | 9/10 |
| Topological sort for execution | $\sigma: \mathcal{G} \to$ permutation | 6/10 |
| REINFORCE for edge optimization | $\nabla_\theta \log p_\theta(G) \cdot \hat{u}(G)$ | 4/10 (GPTSwarm, MPAS, MASS, SAGF) |

**Observation for SAGF**: Our paper already follows these conventions. The MoE-inspired edge scoring and Top-K Gumbel sampling are unique among these papers — this is our main technical differentiation point.

---

## Summary of Landscape & Positioning

The 10 papers reveal a **rapidly converging research agenda** around treating MAS topology as a learnable optimization variable. The field has moved in clear stages:

1. **Fixed topologies** (chain, star, debate) → still used as baselines
2. **Template modification** (GPTSwarm, AgentPrune, G-Designer) → prune/reweight a predefined graph
3. **Conditional generation** (CARD, ARG-Designer) → generate topology from scratch per query
4. **Joint optimization** (MASS, AgentPO) → optimize prompts + topology together
5. **Analysis-driven design** (EIB-Learner, NetSafe) → understand WHY certain topologies work

**SAGF's unique positioning**: SAGF is the only paper combining (a) MoE-inspired sparse routing, (b) mask-constrained global aggregation (GraphTransformer), and (c) REINFORCE-driven self-evolving collaboration in a single framework. The closest competitor is MPAS (also message-passing + AAAI 2026), but MPAS focuses on breaking sequential constraints while SAGF focuses on learned sparse routing with graph-aware aggregation.

**Missing from all 10 papers** (opportunity for SAGF):
- None uses MoE-style expert pool bonuses for routing
- None implements mask-constrained global aggregation (all use local per-agent aggregation)
- None provides emergent expert pool discovery analysis
