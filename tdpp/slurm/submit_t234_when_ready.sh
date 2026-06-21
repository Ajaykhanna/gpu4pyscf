#!/bin/bash
# Polls for completion of Test 1 XYZ files, then submits Tests 2, 3, 4.
# Run from the slurm/ directory:  nohup bash submit_t234_when_ready.sh &

SLURM_DIR="$(cd "$(dirname "$0")" && pwd)"
RESULTS="/vast/home/akhanna2/data/software/gpu4pyscf/tdpp/results"
LOG="$SLURM_DIR/autosubmit.log"

XYZ_631Gd="$RESULTS/6-31Gd/gs_opt_631Gd.xyz"
XYZ_631G="$RESULTS/6-31G/gs_opt_631G.xyz"

echo "[$(date)] Autosubmit monitor started. Waiting for:" | tee "$LOG"
echo "  $XYZ_631Gd" | tee -a "$LOG"
echo "  $XYZ_631G"  | tee -a "$LOG"

# Poll every 5 minutes
while true; do
    GOT_631Gd=false
    GOT_631G=false
    [[ -f "$XYZ_631Gd" ]] && GOT_631Gd=true
    [[ -f "$XYZ_631G"  ]] && GOT_631G=true

    echo "[$(date)] 6-31Gd XYZ: $GOT_631Gd  |  6-31G XYZ: $GOT_631G" | tee -a "$LOG"

    if $GOT_631Gd && $GOT_631G; then
        echo "[$(date)] Both XYZ files found — submitting Tests 2, 3, 4..." | tee -a "$LOG"
        break
    fi

    sleep 300  # check every 5 minutes
done

cd "$SLURM_DIR"

echo "" | tee -a "$LOG"
echo "=== Submitting Test 2 (ES single point + forces) ===" | tee -a "$LOG"
for f in t2_631Gd_1gpu.sh t2_631Gd_2gpu.sh t2_631Gd_4gpu.sh \
          t2_631G_1gpu.sh  t2_631G_2gpu.sh  t2_631G_4gpu.sh; do
    out=$(sbatch "$f" 2>&1)
    echo "  $f → $out" | tee -a "$LOG"
    sleep 1
done

echo "" | tee -a "$LOG"
echo "=== Submitting Test 3 (ES optimization states 1-5) ===" | tee -a "$LOG"
for f in t3_631Gd_1gpu.sh t3_631Gd_2gpu.sh t3_631Gd_4gpu.sh \
          t3_631G_1gpu.sh  t3_631G_2gpu.sh  t3_631G_4gpu.sh; do
    out=$(sbatch "$f" 2>&1)
    echo "  $f → $out" | tee -a "$LOG"
    sleep 1
done

echo "" | tee -a "$LOG"
echo "=== Submitting Test 4 (NAC pairs) ===" | tee -a "$LOG"
for f in t4_631Gd_1gpu.sh t4_631Gd_2gpu.sh t4_631Gd_4gpu.sh \
          t4_631G_1gpu.sh  t4_631G_2gpu.sh  t4_631G_4gpu.sh; do
    out=$(sbatch "$f" 2>&1)
    echo "  $f → $out" | tee -a "$LOG"
    sleep 1
done

echo "" | tee -a "$LOG"
echo "[$(date)] All 18 jobs submitted. Done." | tee -a "$LOG"
squeue -u akhanna2 >> "$LOG"
