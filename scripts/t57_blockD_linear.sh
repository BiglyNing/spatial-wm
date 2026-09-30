#!/bin/bash
# The `linear` reader ONLY, re-run after swm.readers.RIDGE_ALPHAS was aligned with
# swm.probes._RIDGE_ALPHAS. These are the authoritative `linear` cells; the first pass's
# linear cells used a 6-point alpha grid and are superseded.
set -u
cd /bigtemp/rnx2bc/spatial-wm || exit 1
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate swm
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
LOG=logs/t57/blockD_linearfix.$(hostname).log
for T in model_seed0 model_seed1 model_seed2 T1_global T3_charts T7_redundant \
         T8_nonlinear T6_random untrained pairmlp_null_seed0 pinned_linear_seed0 \
         'pinned_linear_seed0[complement]' NLPINa_seed0; do
  SAFE=$(echo "$T" | tr -d '[]')
  python -u scripts/t57_blockD.py --tables "$T" --readers linear \
    --out runs/sep09/t57_blockD/linfix_${SAFE}.jsonl >> "$LOG" 2>&1
done
echo "[$(date '+%F %T')] linear refit EXIT=$?" >> "$LOG"
