#!/usr/bin/env bash
# Check progress of the three experiment groups

echo "=== Experiment Progress Check ==="
echo ""

# Check A group (no-AGE baseline)
echo "A) no-AGE baseline:"
for s in 0 1 2; do
    if [ -f "results/unseen200_s${s}_noAGE_cuda.csv" ]; then
        lines=$(wc -l < "results/unseen200_s${s}_noAGE_cuda.csv")
        echo "  seed $s: DONE (CSV has $lines lines)"
    elif [ -f "results/unseen200_s${s}_noAGE_cuda.log" ]; then
        echo "  seed $s: RUNNING (log exists)"
    else
        echo "  seed $s: NOT STARTED"
    fi
done

echo ""
echo "B) AGE (no-CP):"
for s in 0 1 2; do
    if [ -f "results/unseen200_s${s}_age_noCP_cuda.csv" ]; then
        lines=$(wc -l < "results/unseen200_s${s}_age_noCP_cuda.csv")
        echo "  seed $s: DONE (CSV has $lines lines)"
    elif [ -f "results/unseen200_s${s}_age_noCP_cuda.log" ]; then
        echo "  seed $s: RUNNING (log exists)"
    else
        echo "  seed $s: NOT STARTED"
    fi
done

echo ""
echo "C) AGE+CP:"
for s in 0 1 2; do
    if [ -f "results/unseen200_s${s}_age_real_cuda.csv" ]; then
        lines=$(wc -l < "results/unseen200_s${s}_age_real_cuda.csv")
        echo "  seed $s: DONE (CSV has $lines lines)"
    else
        echo "  seed $s: MISSING"
    fi
done

echo ""
echo "=== Active Processes ==="
ps aux | grep -E "inference.py.*(noAGE|age_noCP)" | grep -v grep | wc -l | xargs echo "Active inference processes:"


