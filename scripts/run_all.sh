#!/bin/bash
# Run all 7 datasets sequentially (one at a time to avoid API rate limits)
# Usage: bash scripts/run_all.sh

cd /data/MPAS

echo "========================================="
echo "  MPAS SATA+LLM Hint - Full Benchmark"
echo "  $(date)"
echo "========================================="

for task in gsm8k svamp multiarith aqua humaneval; do
    echo ""
    echo ">>> Starting $task ..."
    bash scripts/run_${task}.sh
    PID=$!

    # Wait for the nohup process to finish
    BGPID=$(jobs -p | tail -1)
    if [ -n "$BGPID" ]; then
        echo ">>> Waiting for $task (PID: $BGPID) ..."
        wait $BGPID
        echo ">>> $task finished at $(date)"
    fi
done

echo ""
echo "========================================="
echo "  All tasks completed at $(date)"
echo "========================================="
echo "Logs:     ls -lt logs/"
echo "Analysis: ls analysis/"
