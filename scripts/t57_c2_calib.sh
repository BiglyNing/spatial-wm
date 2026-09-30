#!/bin/bash
# c2 CALIBRATION. The first c2 run omitted the LINEAR PINNED arm, so there was no
# like-for-like positive under this implementation to compare NLPIN-b against -- §49's
# x1.11 came from a different script. It also ran 10 windows against §49's 39 invented
# cities. This run fixes both: pinned_seed0 alongside NLPIN-b and the negative control,
# at 30 windows.
set -u
cd /bigtemp/rnx2bc/spatial-wm || exit 1
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate swm
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6
LOG=logs/t57/c2calib.$(hostname).log
echo "[$(date '+%F %T')] $(hostname) pid=$$ c2 calibration, 30 windows, 3 subjects" >> "$LOG"
python -u scripts/t57_blockC.py c2 --n-windows 30 --seed 0 --device cpu \
  --subjects pinned_seed0 nlpin_b_seed0 transformer_seed0 \
  --out runs/sep09/t57_blockC/t57_c2_calib2_seed0.jsonl >> "$LOG" 2>&1
echo "[$(date '+%F %T')] c2 calibration EXIT=$?" >> "$LOG"
