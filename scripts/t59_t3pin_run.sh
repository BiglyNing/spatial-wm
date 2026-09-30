#!/bin/bash
# One T3-k training arm (Task 59 Block B). Mirrors t57_nlpinb_run.sh exactly -- §42's
# subspace_pinned arm in every field except the encoding: 128x6, 60k steps, f=0.900,
# embed_init AND embed_pin both pointing at the same npz, and train.py's frame-intact
# assertion at 1e-4 every diag_every steps.
#   usage: t59_t3pin_run.sh <k> <pin_npz> <seed> <cuda_device> [steps] [diffmax]
set -u
cd /bigtemp/rnx2bc/spatial-wm || exit 1
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate swm
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

K=$1; PIN=$2; SEED=$3; DEV=${4:-0}; STEPS=${5:-60000}; DIFFMAX=${6:-2}
# MUST stay at the baseline's 20: n_workers is part of the machine-checked config diff
# (train_fresh refuses at >2 real entries), and the example stream is generated per
# worker, so changing it would not be the same arm. 3 arms x 20 + 3 trainers = 63,
# which is why this runs on the 80-core host and not the 40-core one.
WORKERS=${WORKERS:-20}
BASE="runs/t39_d64_transformer_seed${SEED}/config.json"
RUN="t59_T3k${K}"
RUNDIR="runs/${RUN}_transformer_seed${SEED}"
SNAPS="0,250,500,1000,2000,5000,10000,20000,30000,40000,60000"
HOST=$(hostname)
LOG="logs/t59/${RUN}_seed${SEED}.${HOST}.$$.log"
mkdir -p logs/t59
STARTED=$(date '+%F %T')
echo "[$STARTED] $HOST pid=$$ k=$K seed=$SEED dev=$DEV steps=$STEPS workers=$WORKERS pin=$PIN expected_diff_entries=$DIFFMAX" >> "$LOG"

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
