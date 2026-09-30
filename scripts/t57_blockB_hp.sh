#!/bin/bash
# Block B HIGH-POWER pass. 120 windows x 32 targets = 3,840 gradients per site against
# the 800 of the first pass, because a NULL is being claimed on the trained model and
# 800 rows is thin evidence for one. Admissible readers only -- a reader that failed the
# b2 gate has nothing to say -- plus ridge1e3 as the on-the-same-rows gate reference.
set -u
cd /bigtemp/rnx2bc/spatial-wm || exit 1
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate swm
S=$1; NT=${NT:-5}
export OMP_NUM_THREADS=$NT OPENBLAS_NUM_THREADS=$NT MKL_NUM_THREADS=$NT
LOG=logs/t57/blockBhp_${S}.$(hostname).log
echo "[$(date '+%F %T')] $(hostname) pid=$$ subject=$S HIGH-POWER 120x32" >> "$LOG"
T57_GRAD_DIR=grads_hp python -u scripts/t57_blockB.py --subjects "$S" --stage both --device cpu \
  --windows 120 --targets 32 --readers ridge1e3 linear krr_rbf mlp_reg \
  --out runs/sep09/t57_blockB/hp_cells_${S}.jsonl >> "$LOG" 2>&1
echo "[$(date '+%F %T')] $(hostname) subject=$S EXIT=$?" >> "$LOG"
