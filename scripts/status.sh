#!/bin/bash
# Check status of all running experiments
# Usage: bash scripts/status.sh

cd /data/MPAS

echo "=== Running Processes ==="
ps aux | grep "run_.*\.py" | grep -v grep | awk '{print $2, $NF}' || echo "  (none)"

echo ""
echo "=== Latest Logs ==="
for log in logs/*.log; do
    [ -f "$log" ] || continue
    name=$(basename "$log")
    lines=$(wc -l < "$log")
    last=$(tail -1 "$log" 2>/dev/null)
    echo "  $name ($lines lines) | $last"
done

echo ""
echo "=== Analysis Reports ==="
for dir in analysis/run_*/; do
    [ -d "$dir" ] || continue
    latest=$(ls -td "${dir}"*/ 2>/dev/null | head -1)
    if [ -n "$latest" ]; then
        n_files=$(ls "$latest" 2>/dev/null | wc -l)
        echo "  $latest ($n_files files)"
    fi
done
