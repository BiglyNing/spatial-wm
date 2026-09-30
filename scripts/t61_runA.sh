#!/bin/bash
# Task 61 Block A -- one subject per process, three GPUs on gpusrv11 via scripts/gpurun.
# Each subject writes its OWN json, so no two processes contend for one lock (§13's
# t51_blockB manifest-clobber: re-running one unit must not be able to delete the others).
#   usage: t61_runA.sh <subject> <cuda_device> <which> [windows] [targets] [batch]
set -u
cd /bigtemp/rnx2bc/spatial-wm || exit 1
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate swm
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
       NUMEXPR_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
SUBJ=$1; DEV=$2; WHICH=$3; WIN=${4:-600}; TGT=${5:-40}; BATCH=${6:-24}
mkdir -p logs/t61 runs/sep14/t61_blockA
TAG="${SUBJ}__${WHICH}"
LOG="logs/t61/A_${TAG}.$$.log"
echo "[$(date '+%F %T')] START $TAG dev=$DEV win=$WIN tgt=$TGT batch=$BATCH host=$(hostname) pid=$$" >> "$LOG"
CUDA_VISIBLE_DEVICES=$DEV scripts/gpurun /u/rnx2bc/.conda/envs/swm/bin/python \
  scripts/t61_blockA.py --subjects "$SUBJ" --windows "$WIN" --targets "$TGT" \
  --batch "$BATCH" --which "$WHICH" \
  --out "runs/sep14/t61_blockA/${TAG}.json" >> "$LOG" 2>&1
RC=$?
# §13: `echo EXIT=$?` after a command substitution reports date's status, not the job's.
echo "[$(date '+%F %T')] DONE $TAG rc=$RC" >> "$LOG"
exit $RC
