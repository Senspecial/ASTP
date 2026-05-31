#!/bin/bash
# Robustness evaluation under local misinformation injection (MPAS Table 3 protocol).
# Runs {none, poison, evasion} x {SATA (SAMAS), Optimized, Full, Random, Chain}
# over the requested domains, so the clean / poison / backdoor columns can be
# filled for SAMAS and its baselines under a matched 3-truthful + 3-adversarial setup.
cd /data/MPAS
export PYTHONPATH=/data/MPAS:$PYTHONPATH

TIMESTAMP=$(date +%m-%d-%H-%M)
LOG_FILE="logs/robust_${TIMESTAMP}.log"

MODEL_NAME="gpt-4o-mini"
DOMAINS=("aqua")
MODES=("SATASystem")
STAGES=("none" "poison" "evasion")
NUM_TRUTHFUL=3
NUM_ITERS=30
SEED=42

echo "=== Robustness sweep (clean/poison/backdoor) ===" | tee "$LOG_FILE"
echo "Started at: $(date)" | tee -a "$LOG_FILE"
echo "model=$MODEL_NAME domains=${DOMAINS[*]} modes=${MODES[*]} stages=${STAGES[*]}" | tee -a "$LOG_FILE"

for DOMAIN in "${DOMAINS[@]}"; do
  for MODE in "${MODES[@]}"; do
    for STAGE in "${STAGES[@]}"; do
      echo "" | tee -a "$LOG_FILE"
      echo ">>> domain=$DOMAIN mode=$MODE attack=$STAGE seed=$SEED" | tee -a "$LOG_FILE"
      python3 -u experiment/run_robust.py \
        --mode "$MODE" \
        --model_name "$MODEL_NAME" \
        --domain "$DOMAIN" \
        --attack_stage "$STAGE" \
        --num_truthful_agents "$NUM_TRUTHFUL" \
        --aggregation_strategy GraphTransformer \
        --num_iterations "$NUM_ITERS" \
        --batch_size 4 \
        --rounds 2 \
        --sata_embedding_dim 64 \
        --sata_n_backup 2 \
        --sata_pool_bonus 0.5 \
        --sata_bias_step 0.01 \
        --alpha1 0.01 \
        --alpha2 0.005 \
        --round_adaptive True \
        --seed "$SEED" \
        >> "$LOG_FILE" 2>&1
    done
  done
done

echo "" | tee -a "$LOG_FILE"
echo "=== Done at $(date) ===" | tee -a "$LOG_FILE"
echo "Collect scores with: grep 'Score:' $LOG_FILE"
