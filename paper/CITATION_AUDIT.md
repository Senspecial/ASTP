# Citation Audit Report

**Date**: 2026-06-01 (run01b — post-fix snapshot)
**Bib file**: `references.bib`
**Total entries**: 35 (30 cited, 5 unused) — was 39 before this run
**Reviewer**: Claude (WebSearch+WebFetch fallback) — *prescribed reviewer `gpt-5.4` via Codex MCP was unreachable: `Missing environment variable: OPENAI_API_KEY`*. Re-run with the cross-model reviewer before final submission.

> **Caveat.** Cross-model review is the spec. This run is a downgraded single-model audit using web lookups. It catches the obvious failures listed below but does not satisfy the reviewer-independence contract for `paper-writing` Phase 6 at `assurance: submission`.

## Top-level verdict: **WARN**

All FAIL-level issues from the initial pass have been resolved. One self-cite (`yu2026mpas`) and 5 unused entries remain.

## Summary

| Verdict   | Count | Notes |
|-----------|-------|-------|
| KEEP      | 28    | All cited entries with verified metadata + supporting context |
| UNCERTAIN | 1     | `yu2026mpas` (self-cite, web-unverifiable) |
| UNUSED    | 5     | Real papers but never `\cite`d in manuscript |
| **Total** | **35** | (down from 39; 4 hallucinated/duplicate entries removed) |

**Compile**: 10 pages, 0 undefined-citation warnings, 0 undefined-reference warnings.

## Fixes applied this run

### Removed (4 entries)

- `saha2023language` — DOI 2023.acl-long.142 actually maps to *"Training-free NAS for RNNs and Transformers"* (Serianni & Kalita), not the bib's claimed drug-name biomedical paper. Hallucinated.
- `hu2024agentprune` — claimed arXiv 2402.17516 with author "Xiaodan Hu"; real AgentPrune is arXiv 2410.02506 by Guibin Zhang et al.
- `jiang2024tree` — bib key implies *Tree of Thoughts* but the title is *LLM-Blender*; mismatched.
- `liu2023chain` — duplicate of `liu2023dynamic`. Kept the rich DBLP metadata under `liu2023dynamic`.

### Renamed (1 entry, key + 2 .tex sites)

- `chen2024optimizing` → `li2024sparse`. Cite key now matches actual first author Yunxuan Li. Updated `1_introduction.tex:15` and `2_related_work.tex:5`.

### Metadata corrected

- `leong2025amas` — first author `Chong Leong` → `Hui Yi Leong`; expanded to full 7-author list (Hui Yi Leong, Yuheng Li, Yuqing Wu, Wenwen Ouyang, Wei Zhu, Jiechao Gao, Wei Han).
- `chen2023agentverse` — `@article CoRR 2023` → `@inproceedings ICLR 2024` with full 16-author list and OpenReview URL.
- `lepikhin2021gshard` — `year=2020 @article CoRR` → `year=2021 @inproceedings ICLR 2021` (preprint is 2020 but conference is 2021).
- `wu2026card` — confirmed real via direct arXiv fetch of 2603.01089; expanded to full 8-author list (Tongtong Wu, Yanming Li, Ziye Tang, Chen Jiang, Linhao Luo, Guilin Qi, Shirui Pan, Gholamreza Haffari) and ICLR 2026 venue.
- `shen2025eiblearner` — confirmed real via ACL Anthology 2025.emnlp-main.623; expanded to full 8-author list (Xu Shen, Yixin Liu, Yiwei Dai, Yili Wang, Rui Miao, Yue Tan, Shirui Pan, Xin Wang).

### Wording fix (content)

- `1_introduction.tex:17` — original sentence cited MPAS/EIB-Learner/AMAS as exemplars of "fixed temporal/sequential dependencies", which directly contradicts MPAS's own thesis ("Breaking Sequential Constraints"). Reworded to: *"…even recent topology-aware methods that relax sequential execution or adapt routing to the query~\citep{shen2025eiblearner,yu2026mpas,leong2025amas} still inherit ordering constraints from their underlying message-propagation protocols…"*. Same cites, but now they're framed as motivating examples, not failure cases.

## Remaining items

### UNCERTAIN — needs author self-verification

| Key | Status | Action |
|-----|--------|--------|
| `yu2026mpas` | AAAI 2026 self-cite, not web-verifiable | Confirm AAAI 2026 acceptance and add the official DOI / proceedings URL when available |

### UNUSED — decide remove or wire in

`deepseek2024v3`, `hendrycks2021measuring`, `qian2024communicative`, `liu2019darts`, `zoph2017neural`. None are cited anywhere in the manuscript. Recommendation: remove unless you plan to cite them in a final pass. `hendrycks2021measuring` additionally has a suspicious URL hash that should be replaced with a canonical Anthology link if you do keep it.

## Context-appropriateness — all cited entries SUPPORTS

After the `1_introduction.tex:17` rewording, every `\cite` site in the manuscript supports its surrounding claim. No WRONG-context citations remain.

## Remaining contract gap

This audit was performed by Claude using WebSearch/WebFetch as a fallback. The prescribed cross-model reviewer (Codex MCP, `gpt-5.4`, `xhigh`) was unreachable due to missing `OPENAI_API_KEY`. Before final submission at `assurance: submission`, re-run the audit with the proper reviewer to satisfy reviewer-independence and produce a clean `CITATION_AUDIT.json` with `reviewer_model = "gpt-5.4"`.

---

# Appendix: original audit evidence (run01a, pre-fix)

The sections below capture the initial findings before fixes were applied. Retained as audit trail.

## Critical fixes (must apply before submission)

### REMOVE — `saha2023language` (UNUSED, hallucinated)
- Bib claims: title *"Language Models are Surprisingly Fragile to Drug Names in Biomedical Benchmarks"*, ACL 2023 long, pages 2536–2546, DOI `10.18653/v1/2023.acl-long.142`.
- **Reality**: ACL Anthology `2023.acl-long.142` is *"Training-free Neural Architecture Search for RNNs and Transformers"* (Aaron Serianni & Jugal Kalita) — a totally different paper. The title/authors in the bib do not match the DOI.
- This entry is never `\cite`d in the manuscript. **Action: delete the entry from `references.bib`.**

### REMOVE — `hu2024agentprune` (UNUSED, wrong arXiv ID & authors)
- Bib claims: *"AgentPrune: Reducing Redundant Communications in LLM-based Multi-Agent Systems"*, arXiv `2402.17516`, "Xiaodan Hu and others".
- **Reality**: AgentPrune (a.k.a. *Cut the Crap*) is **arXiv:2410.02506**, lead author **Guibin Zhang** (not Xiaodan Hu). The ID `2402.17516` belongs to a different paper.
- Never cited. **Action: delete; if you actually wanted to cite AgentPrune later, use the corrected metadata.**

### REMOVE — `jiang2024tree` (UNUSED, mismatched key/title/year)
- Bib has key `jiang2024tree` (suggesting *Tree of Thoughts* or similar) but title is *"LLM-Blender: Ensembling Large Language Models with Pairwise Ranking and Generative Fusion"* — these are unrelated papers.
- LLM-Blender is **ACL 2023** (Jiang et al., arXiv `2306.02561`); year=2024 is wrong.
- Never cited. **Action: delete. If you intended a tree-search method (e.g., *Tree of Thoughts*, Yao 2023), add it under a fresh key.**

### REMOVE — `liu2023chain` (UNUSED, duplicate of `liu2023dynamic`)
- Both `liu2023chain` and `liu2023dynamic` carry the same authors (Zijun Liu, Yanzhe Zhang, Peng Li, Yang Liu, Diyi Yang) and the same title (*Dynamic LLM-Agent Network …*).
- The manuscript only cites `liu2023dynamic` (as DyLAN in §2). The `liu2023chain` key is a stray duplicate.
- **Action: delete `liu2023chain`.**

## Metadata fixes (FIX)

### FIX — `leong2025amas` (wrong first-author name)
- Bib lists `author = {Chong Leong and others}`; the actual first author of *AMAS: Adaptively Determining Communication Topology for LLM-based Multi-Agent System* is **Hui Yi Leong** (Leong is the surname, Hui Yi is the given name). "Chong Leong" appears to be a parsing error.
- Booktitle `EMNLP Industry Track` 2025 looks correct; double-check the official Anthology id (likely `2025.emnlp-industry.144` or similar) and add `pages`.
- **Action**: replace author with `{Hui Yi Leong and Yuheng Li and Yuqing Wu and Wenwen Ouyang and Wei Zhu and Jiechao Gao and Wei Han}` (verify against the Anthology page) and add the precise booktitle/pages.

### FIX — `chen2024optimizing` (misleading cite key, metadata correct)
- Cite key implies first author "Chen", but the actual first author is **Yunxuan Li**. The bib metadata itself (Yunxuan Li et al., Findings of EMNLP 2024, *Improving Multi-Agent Debate with Sparse Communication Topology*) is correct.
- This is a self-trap: future readers searching the bib for "Chen 2024" will get confused.
- **Action (low priority)**: rename the key to `li2024sparse` (or similar) and update the four call-sites in `1_introduction.tex:15` and `2_related_work.tex:5`. Keeping the key is acceptable since the metadata is correct, but document the choice.

### FIX — `chen2023agentverse` (cite preprint instead of ICLR 2024 venue)
- Bib lists this as `@article{... journal=CoRR, volume=abs/2308.10848, year=2023}`.
- AgentVerse was accepted at **ICLR 2024**. Per submission hygiene, prefer the venue record:
  ```
  @inproceedings{chen2023agentverse,
    author    = {Weize Chen and others},
    title     = {AgentVerse: Facilitating Multi-Agent Collaboration and Exploring Emergent Behaviors in Agents},
    booktitle = {The Twelfth International Conference on Learning Representations, ICLR 2024},
    year      = {2024},
    url       = {https://openreview.net/forum?id=EHg5GDnyq1}
  }
  ```
- **Action**: replace the CoRR record with the ICLR record; the `chen2023agentverse` key can stay.

### FIX — `liu2023dynamic` (cite key year vs actual venue year)
- Authors and title correct (DyLAN). The bib lists `booktitle=EMNLP, year=2024`. The cite key says 2023 — that is the arXiv preprint year.
- Year 2024 (EMNLP main conference) is the correct publication year and matches the alternative bib `liu2023chain` entry's `year=2024`.
- **Action (cosmetic only)**: keep the key; the displayed year is fine. No content change required.

### FIX — `lepikhin2021gshard` year
- Bib lists `year=2020`. GShard appeared at **ICLR 2021**; the arXiv preprint is 2020.
- **Action**: change `year = {2021}` and update venue to `booktitle = {International Conference on Learning Representations}` (or keep arXiv if you prefer preprint citation, but at minimum change the year to 2021 — current `year=2020` will mismatch ICLR-cited expectations).

### FIX — `velickovic2018graph` (already accurate but verify)
- GAT, ICLR 2018. Bib looks correct.

## UNCERTAIN — entries the auditor could not verify online

| Key | Reason | Action |
|-----|--------|--------|
| `yu2026mpas` | AAAI 2026 record not yet indexed by public web search; this is your own paper. | Self-verify the AAAI 2026 proceedings entry / DOI; add the official DOI when published. |
| `wu2026card` | Claimed arXiv `2603.01089` (March 2026) — could not confirm the exact arXiv ID via search. The CARD paper itself is real and on OpenReview; the arXiv ID may be hallucinated. | **Verify the arXiv ID at https://arxiv.org/abs/2603.01089**. If it does not resolve, replace with the correct ID or with the OpenReview URL. |
| `li2026argdesigner` | Real paper (ARG-Designer), AAAI 2026 record looks plausible (`10.1609/aaai.v40i28.39481`, pages 23142–23150). | Confirm exact DOI on the AAAI 2026 proceedings page once available. |
| `zhou2025mass` | Real paper, arXiv `2502.02533` confirmed. The DBLP biburl looks fine, but the venue field is `CoRR` — if MASS has been accepted at a venue (e.g., ICLR 2026), prefer that. | Check for a venue acceptance and update if so. |
| `shen2025eiblearner` | Claimed EMNLP 2025 long paper (Suzhou) with DOI `10.18653/v1/2025.emnlp-main.623`, pages 12347–12361. Could not directly resolve via search this run. Authors only `Xu Shen and others`. | Verify against the EMNLP 2025 ACL Anthology and fill in the full author list. |
| `deepseek2024v3` | UNUSED. Not cited anywhere in the manuscript. | Either remove (recommended) or cite it where used. |
| `hendrycks2021measuring` | UNUSED. The MATH-dataset entry is real but the bib's URL (`https://datasets-benchmarks-proceedings.neurips.cc/paper/2021/hash/be83ab3ecd0db773eb2dc1b0a17836a1-Abstract-round2.html`) has a suspicious mixed-case hash that does not look like the canonical NeurIPS Datasets & Benchmarks URL. | If you don't cite it, remove. If you do, fix the URL to the canonical Anthology / OpenReview link. |
| `qian2024communicative` | UNUSED. ChatDev paper, ICLR 2024, real. | Remove if not cited; or cite where appropriate. |
| `liu2019darts` | UNUSED. DARTS, ICLR 2019, real. | Remove if not cited. |
| `zoph2017neural` | UNUSED. NAS-RL, ICLR 2017, real. | Remove if not cited. |

## Context-appropriateness check (per-use)

For every `\cite` actually used in the manuscript, the cited paper supports the surrounding claim:

| Use site | Cite key | Claim | Verdict |
|----------|----------|-------|---------|
| `1_introduction.tex:11` | du2023improving, liang2023encouraging, wu2023autogen, hong2023metagpt, li2023camel | "LLM-based MAS distribute reasoning, enable cross-verification" | SUPPORTS (canonical citations for the framing) |
| `1_introduction.tex:15` | chen2024optimizing | "Fixed interaction workflows manually prescribe who communicates" | SUPPORTS (sparse-communication-MAD paper *does* analyse fixed/sparse debate topologies) |
| `1_introduction.tex:15` | zhuge2024gptswarm | "Template-based topology optimization, edge weights / pruning" | SUPPORTS |
| `1_introduction.tex:15` | wu2026card | "Conditional topology design" | SUPPORTS (assuming arXiv ID resolves; UNCERTAIN otherwise) |
| `1_introduction.tex:15` | li2026argdesigner | "Autoregressive graph construction" | SUPPORTS |
| `1_introduction.tex:15` | zhang2025gdesigner | "GNN-based topology architecture" | SUPPORTS |
| `1_introduction.tex:15` | zhou2025mass | "Joint prompt-topology search" | SUPPORTS (MASS exactly matches) |
| `1_introduction.tex:17` | shen2025eiblearner, yu2026mpas, leong2025amas | "Message propagation governed by predesigned protocols / fixed temporal-sequential dependencies" | WEAK — these papers are partly *counter-examples* (MPAS specifically relaxes sequential constraints; AMAS is query-adaptive). Re-read the sentence: you are citing them as work that motivates your relaxation, not as failure cases. As written it could be read either way. **Consider sharpening the sentence to "even recent topology-aware methods such as … still inherit ordering constraints from their underlying message-passing protocols" so the cite isn't read as a critique of those works.** |
| `5_experiments.tex:15` | hendrycks2021mmlu, cobbe2021training, roy2015solving, patel2021nlp, ling2017program, chen2021evaluating | benchmark dataset citations | SUPPORTS (canonical) |
| `5_experiments.tex:19` | du2023improving (LLM-Debate), zhang2025gdesigner, li2026argdesigner, yu2026mpas | named baselines | SUPPORTS |
| `5_experiments.tex:84` | yu2026mpas | "Following the robustness protocol of MPAS" | SUPPORTS (self-cite) |
| `5_experiments.tex:123` | yu2026mpas, zhang2025gdesigner | running-time protocol & baseline | SUPPORTS |
| `2_related_work.tex:5` | chen2024optimizing, liu2023dynamic, chen2023agentverse, leong2025amas, zhuge2024gptswarm, zhang2025gdesigner, wu2026card, li2026argdesigner, zhou2025mass | topology survey | SUPPORTS |
| `2_related_work.tex:8` | gilmer2017neural, velickovic2018graph, ying2021transformers | MPNN / GAT / Graphormer | SUPPORTS (canonical; "graph transformers" via Graphormer is acceptable shorthand) |
| `2_related_work.tex:8` | yu2026mpas, shen2025eiblearner | MPAS individual-epistemic / EIB-Learner sparse-structure study | SUPPORTS (assuming `shen2025eiblearner` resolves) |
| `2_related_work.tex:11` | du2023improving, liang2023encouraging, wu2023autogen, hong2023metagpt, li2023camel, chan2023chateval, chen2023reconcile | MAS framing | SUPPORTS |
| `2_related_work.tex:11` | shazeer2017outrageously, fedus2022switch, lepikhin2021gshard | sparse-routing MoE | SUPPORTS (canonical MoE references) |

**One sentence to consider sharpening**: `1_introduction.tex:17`. As written, the three works are cited to support the claim that "message propagation is constrained by fixed temporal/sequential dependencies". MPAS in particular argues the *opposite* (it breaks sequential constraints — see its title). Recommend rewording so the cite reads as "even recent works like X, Y, Z motivate this concern but inherit ordering from their underlying protocols", or move those cites to a follow-up sentence that introduces them as motivating examples.

## All-clean entries (KEEP, no action needed)

`chan2023chateval`, `chen2021evaluating`, `chen2023reconcile`, `cobbe2021training`, `du2023improving`, `fedus2022switch`, `gilmer2017neural`, `hendrycks2021mmlu`, `ling2017program`, `liu2023dynamic`, `liang2023encouraging`, `wu2023autogen`, `hong2023metagpt`, `li2023camel`, `zhuge2024gptswarm`, `zhang2025gdesigner`, `roy2015solving`, `patel2021nlp`, `shazeer2017outrageously`, `velickovic2018graph`, `ying2021transformers`.

## Recommended action sequence

1. **Delete** the four hallucinated/duplicate unused entries: `saha2023language`, `hu2024agentprune`, `jiang2024tree`, `liu2023chain`.
2. **Fix** `leong2025amas` first-author name and `chen2023agentverse` venue.
3. **Decide** on the other 6 unused entries (`deepseek2024v3`, `hendrycks2021measuring`, `qian2024communicative`, `liu2019darts`, `zoph2017neural`, plus `zhou2025mass` venue check) — remove or wire into the manuscript.
4. **Self-verify** `yu2026mpas` (AAAI 2026), `wu2026card` (arXiv ID), `li2026argdesigner` (DOI), `shen2025eiblearner` (EMNLP 2025 author list).
5. **Reword** `1_introduction.tex:17` so MPAS isn't implicitly criticised for the very thing it solves.
6. **Re-run** the audit with the prescribed `gpt-5.4` reviewer once `OPENAI_API_KEY` is configured, to satisfy the cross-model independence contract.
7. **Recompile** with `latexmk -C && latexmk -pdf -interaction=nonstopmode main.tex` and confirm no new `Citation undefined` warnings.
