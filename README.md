# ASTP: Adaptive State-Aware Topology Planning

Official implementation of **"Evolving Communication Graphs: Adaptive State-Aware Topology Planning for Multi-Agent Orchestration via Holistic Thought-Grounded Propagation"**.

## Repository Structure

```text
.
├── mpma/                  # Core framework (agents, operations, prompts, GraphTransformer, ASTP planner)
│   ├── optimizer/         # State-aware topology planner (Gumbel Top-K with null options & Plackett-Luce)
│   ├── system/            # Synchronous multi-round orchestration & message propagation
│   ├── environment/       # Role-specialized agents, prompts, and aggregation operators
│   └── llm/               # LLM client wrappers
├── experiment/            # Benchmark runners & evaluators (MMLU, GSM8K, MultiArith, SVAMP, AQUA, HumanEval, robustness)
└── scripts/               # Shell scripts to launch benchmark runs
```

## Setup

1. Install Python dependencies (Python 3.10+):
   ```bash
   pip install torch numpy pandas tqdm aiohttp requests sentence-transformers shortuuid scikit-learn
   ```
2. Configure your LLM API key:
   ```bash
   export OPENAI_API_KEY="your-api-key"
   # Optional: custom OpenAI-compatible endpoint
   export BASE_URL="https://api.openai.com/v1/chat/completions"
   ```

## Usage

Run an individual benchmark (e.g., GSM8K):
```bash
PYTHONPATH=. python3 experiment/run_gsm8k.py \
  --mode SATASystem \
  --model_name gpt-4o-mini \
  --aggregation_strategy GraphTransformer \
  --rounds 2 \
  --sata_per_receiver_k 2 \
  --alpha1 0.01 \
  --alpha2 0.005 \
  --sata_ensemble_n 1 \
  --seed 42
```

Or use the provided launch scripts under `scripts/`:
```bash
bash scripts/run_gsm8k.sh
bash scripts/run_mmlu.sh
bash scripts/run_aqua.sh
bash scripts/run_svamp.sh
bash scripts/run_multiarith.sh
bash scripts/run_humaneval.sh
bash scripts/run_robust.sh
```
