#!/bin/bash
# Task 58 Block A -- one process per subject, all detached.  Readers run sequentially
# inside a subject so a subject's four cells share one table load.
set -u
cd /bigtemp/rnx2bc/spatial-wm || exit 1
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate swm
export OMP_NUM_THREADS=${T:-2} OPENBLAS_NUM_THREADS=${T:-2} MKL_NUM_THREADS=${T:-2} \
       NUMEXPR_NUM_THREADS=${T:-2} VECLIB_MAXIMUM_THREADS=${T:-2}
mkdir -p logs/t58 runs/sep10/t58_blockA
HOST=$(hostname)
SUBJECTS="${SUBJECTS:-T1_global T3_charts T6_random T7_redundant T8_nonlinear ck_untrained pairmlp_seed0 pinned_seed0 nlpin_a_seed0 nlpin_a_seed1 nlpin_a_seed2 nlpin_b_seed0 nlpin_b_seed1 nlpin_b_seed2 transformer_seed0 transformer_seed1 transformer_seed2}"
for S in $SUBJECTS; do
  LOG="logs/t58/blockA_${S}.${HOST}.log"
  setsid nohup python -u scripts/t58_blockA.py --subject "$S" \
      >> "$LOG" 2>&1 < /dev/null &
  echo "launched $S -> $LOG (pid $!)"
done
wait
