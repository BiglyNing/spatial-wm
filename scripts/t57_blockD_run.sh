#!/bin/bash
# One Block D shard = one table, all readers, both protocols. Own JSONL shard so the
# lock is never contended across hosts on the shared filesystem.
set -u
cd /bigtemp/rnx2bc/spatial-wm || exit 1
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate swm
T=$1; NT=${2:-4}
export OMP_NUM_THREADS=$NT OPENBLAS_NUM_THREADS=$NT MKL_NUM_THREADS=$NT
SAFE=$(echo "$T" | tr -d '[]')
LOG=logs/t57/blockD_${SAFE}.$(hostname).log
echo "[$(date '+%F %T')] $(hostname) pid=$$ table=$T threads=$NT" >> "$LOG"
python -u scripts/t57_blockD.py --tables "$T" --readers all \
  --out runs/sep09/t57_blockD/cells_${SAFE}.jsonl >> "$LOG" 2>&1
echo "[$(date '+%F %T')] $(hostname) table=$T EXIT=$?" >> "$LOG"
