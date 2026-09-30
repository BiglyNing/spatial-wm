#!/bin/bash
set -u
cd /bigtemp/rnx2bc/spatial-wm || exit 1
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate swm
S=$1; NT=${2:-4}; DEV=${3:-cpu}
export OMP_NUM_THREADS=$NT OPENBLAS_NUM_THREADS=$NT MKL_NUM_THREADS=$NT
LOG=logs/t57/blockB_${S}.$(hostname).log
echo "[$(date '+%F %T')] $(hostname) pid=$$ subject=$S" >> "$LOG"
python -u scripts/t57_blockB.py --subjects "$S" --stage both --device "$DEV" \
  --out runs/sep09/t57_blockB/cells_${S}.jsonl >> "$LOG" 2>&1
echo "[$(date '+%F %T')] $(hostname) subject=$S EXIT=$?" >> "$LOG"
