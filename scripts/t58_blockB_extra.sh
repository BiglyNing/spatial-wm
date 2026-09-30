#!/bin/bash
# Task 58 Block B -- accuracy + nonlinear-reader registration, polled until L240 lands.
set -u
cd /bigtemp/rnx2bc/spatial-wm || exit 1
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate swm
export OMP_NUM_THREADS=${T:-4} OPENBLAS_NUM_THREADS=${T:-4} MKL_NUM_THREADS=${T:-4}
CMD=$1
LOG="logs/t58/blockB_${CMD}.$(hostname).log"
for round in $(seq 1 60); do
  echo "[$(date '+%F %T')] round $round" >> "$LOG"
  python -u scripts/t58_blockB_extra.py "$CMD" ${2:-} >> "$LOG" 2>&1
  n=$(grep -c '"step": 240000' runs/sep10/t58_blockB/*.jsonl 2>/dev/null | awk -F: '{s+=$2} END{print s+0}')
  echo "[$(date '+%F %T')] cells at 240k: $n" >> "$LOG"
  [ "$round" -ge 60 ] && break
  sleep 900
done
