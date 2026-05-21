#!/bin/bash
cd /data/MPAS
export PYTHONPATH=/data/MPAS:$PYTHONPATH

TIMESTAMP=$(date +%m-%d-%H-%M)
LOG_FILE="logs/mmlu_${TIMESTAMP}.log"

echo "=== MMLU SATA+LLM Hint ===" | tee "$LOG_FILE"
echo "Started at: $(date)" | tee -a "$LOG_FILE"

nohup python3 -u experiment/run_mmlu.py \
  --mode SATASystem \
  --model_name tz-ds-v4\
  --aggregation_strategy GraphTransformer \
  --domain mmlu \
  --num_iterations 30 \
  --batch_size 32 \
  --rounds 2 \
  --sata_embedding_dim 64 \
  --sata_n_backup 2 \
  --sata_pool_bonus 0.5 \
  --sata_bias_step 0.01 \
  --alpha1 0.01 \
  --alpha2 0.005 \
  --round_adaptive True \
  --seed 42 \
  >> "$LOG_FILE" 2>&1 &

echo "PID: $!" | tee -a "$LOG_FILE"
echo "Log: $LOG_FILE"
echo "Monitor: tail -f $LOG_FILE"
