#!/bin/bash
# Task 61 Block B -- one seed per GPU on gpusrv11 via scripts/gpurun.
#   usage: t61_runB.sh <subject> <cuda_device> [windows] [batch]
set -u
cd /bigtemp/rnx2bc/spatial-wm || exit 1
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate swm
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
       NUMEXPR_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
SUBJ=$1; DEV=$2; WIN=${3:-300}; BATCH=${4:-10}
mkdir -p logs/t61 runs/sep14/t61_blockB
LOG="logs/t61/B_${SUBJ}.$$.log"
echo "[$(date '+%F %T')] START B $SUBJ dev=$DEV win=$WIN host=$(hostname) pid=$$" >> "$LOG"
CUDA_VISIBLE_DEVICES=$DEV scripts/gpurun /u/rnx2bc/.conda/envs/swm/bin/python \
  scripts/t61_blockB.py --subject "$SUBJ" --windows "$WIN" --batch "$BATCH" \
  --out "runs/sep14/t61_blockB/${SUBJ}.json" >> "$LOG" 2>&1
RC=$?
echo "[$(date '+%F %T')] DONE B $SUBJ rc=$RC" >> "$LOG"
exit $RC
