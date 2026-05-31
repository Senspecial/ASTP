#!/bin/bash
cd /data/MPAS
export PYTHONPATH=/data/MPAS:$PYTHONPATH

TIMESTAMP=$(date +%m-%d-%H-%M)
LOG_FILE="logs/multiarith_${TIMESTAMP}.log"

echo "=== MultiArith SATA+LLM Hint ===" | tee "$LOG_FILE"
echo "Started at: $(date)" | tee -a "$LOG_FILE"

nohup python3 -u experiment/run_multiarith.py \
  --mode SATASystem \
  --model_name gpt-4o-mini \
  --aggregation_strategy GraphTransformer \
  --domain multiarith \
  --num_iterations 50 \
  --batch_size 4 \
  --rounds 2 \
  --sata_embedding_dim 64 \
  --sata_n_backup 2 \
  --sata_pool_bonus 0.5 \
  --sata_bias_step 0.01 \
  --alpha1 0.01 \
  --alpha2 0.005 \
  --round_adaptive True \
  --sata_use_text_embeddings True \
  --sata_ensemble_n 3 \
  --sata_eval_temperature 1.3 \
  --max_tokens 800 \
  --pipeline_depth 2 \
  --seed 42 \
  >> "$LOG_FILE" 2>&1 &

echo "PID: $!" | tee -a "$LOG_FILE"
echo "Log: $LOG_FILE"
echo "Monitor: tail -f $LOG_FILE"
