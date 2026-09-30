#!/bin/bash
# One NLPIN training arm (Task 56 A3). Mirrors t50_run.sh, plus the pin flags that
# runner has no path for. §42's subspace_pinned arm in every field except the encoding:
# 128x6, 60k steps, f=0.900, embed_init AND embed_pin both pointing at the same npz, and
# train.py's frame-intact assertion at 1e-4 every diag_every steps.
#   usage: t57_nlpinb_run.sh <tag> <pin_npz> <seed> <cuda_device> [steps] [diffmax]
set -u
cd /bigtemp/rnx2bc/spatial-wm || exit 1
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate swm
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

TAG=$1; PIN=$2; SEED=$3; DEV=${4:-0}; STEPS=${5:-60000}; DIFFMAX=${6:-2}
WORKERS=${WORKERS:-20}
BASE="runs/t39_d64_transformer_seed${SEED}/config.json"
RUN="t57_${TAG}"
RUNDIR="runs/${RUN}_transformer_seed${SEED}"
SNAPS="0,250,500,1000,2000,5000,10000,20000,30000,40000,60000"
HOST=$(hostname)
LOG="logs/t57/${RUN}_seed${SEED}.${HOST}.$$.log"
mkdir -p logs/t57
STARTED=$(date '+%F %T')
echo "[$STARTED] $HOST pid=$$ tag=$TAG seed=$SEED dev=$DEV steps=$STEPS pin=$PIN expected_diff_entries=$DIFFMAX" >> "$LOG"

if [ ! -f "$BASE" ]; then echo "[$(date '+%F %T')] MISSING BASELINE $BASE" >> "$LOG"; exit 3; fi
if [ ! -f "$PIN" ];  then echo "[$(date '+%F %T')] MISSING PIN $PIN"       >> "$LOG"; exit 3; fi

CUDA_VISIBLE_DEVICES=$DEV python -u scripts/train_fresh.py \
  --run "$RUN" --shared-run t28 --from-config "$BASE" --config-diff-max "$DIFFMAX" \
  --arch transformer --seed "$SEED" \
  --embed-init "$PIN" --embed-pin "$PIN" \
  --steps "$STEPS" --workers "$WORKERS" --eval-every 10000 \
  --emb-snapshots "$SNAPS" \
  --wet-cache /tmp/rnx2bc_swm/wet_50m.sqlite >> "$LOG" 2>&1
RC=$?
echo "[$(date '+%F %T')] $HOST $RUN seed$SEED EXIT=$RC" >> "$LOG"

python -u scripts/t48_manifest.py --run-dir "$RUNDIR" --host "$HOST" \
  --exit-code "$RC" --device "$DEV" --d-embed 64 --seed "$SEED" \
  --started "$STARTED" >> "$LOG" 2>&1
exit $RC
