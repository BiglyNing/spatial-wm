#!/bin/bash
# Block B b3/b5: the remaining subjects. All readers on NLPIN-a (b3 must be complete),
# admissible-only elsewhere -- a reader that failed the b2 gate has nothing to say.
set -u
cd /bigtemp/rnx2bc/spatial-wm || exit 1
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate swm
S=$1; shift
NT=${NT:-4}
export OMP_NUM_THREADS=$NT OPENBLAS_NUM_THREADS=$NT MKL_NUM_THREADS=$NT
LOG=logs/t57/blockB_${S}.$(hostname).log
echo "[$(date '+%F %T')] $(hostname) pid=$$ subject=$S readers=$*" >> "$LOG"
python -u scripts/t57_blockB.py --subjects "$S" --stage both --device cpu \
  --readers "$@" --out runs/sep09/t57_blockB/cells_${S}.jsonl >> "$LOG" 2>&1
echo "[$(date '+%F %T')] $(hostname) subject=$S EXIT=$?" >> "$LOG"
