#!/bin/bash
# One Task 65 training arm. = t64_run.sh with only the case block (and log dir) changed.
# differences are which arm-specific flags get appended.
#   usage: t65_run.sh <arm:frozenown|transplant> <seed> <cuda_device> [steps]
set -u
cd /bigtemp/rnx2bc/spatial-wm || exit 1
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate swm
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

ARM=$1; SEED=$2; DEV=${3:-0}; STEPS=${4:-60000}
WORKERS=${WORKERS:-20}
BASE="runs/t39_d64_transformer_seed${SEED}/config.json"
SNAPS="0,250,500,1000,2000,5000,10000,15000,20000,30000,40000,60000"
HOST=$(hostname)
mkdir -p logs/t65

case "$ARM" in
  frozenown)
    # Task 64 B at seed SEED: the baseline's own seed-SEED table, frozen; fresh body seed SEED.
    RUN="t65_frozenown"; SHARED="t28"; DIFFMAX=2
    P="runs/sep29/t65_tables/frozenown_seed${SEED}.npz"
    [ -f "$P" ] || { echo "MISSING $P"; exit 3; }
    EXTRA=(--embed-init "$P" --embed-pin "$P") ;;
  transplant)
    # Task 62 A4 at seed SEED: null seed 0's table (no other parameter-matched null seed
    # exists), frozen; fresh body seed SEED.
    RUN="t65_transplant"; SHARED="t28"; DIFFMAX=2
    P="runs/sep29/t65_tables/transplant_seed${SEED}.npz"
    [ -f "$P" ] || { echo "MISSING $P"; exit 3; }
    EXTRA=(--embed-init "$P" --embed-pin "$P") ;;
  *) echo "unknown arm $ARM"; exit 2 ;;
esac

RUNDIR="runs/${RUN}_transformer_seed${SEED}"
LOG="logs/t65/${RUN}_seed${SEED}.${HOST}.$$.log"
STARTED=$(date '+%F %T')
echo "[$STARTED] $HOST pid=$$ arm=$ARM seed=$SEED dev=$DEV steps=$STEPS workers=$WORKERS diffmax=$DIFFMAX" >> "$LOG"
[ -f "$BASE" ] || { echo "[$(date '+%F %T')] MISSING BASELINE $BASE" >> "$LOG"; exit 3; }

CUDA_VISIBLE_DEVICES=$DEV python -u scripts/train_fresh.py \
  --run "$RUN" --shared-run "$SHARED" --from-config "$BASE" --config-diff-max "$DIFFMAX" \
  --arch transformer --seed "$SEED" "${EXTRA[@]}" \
  --steps "$STEPS" --workers "$WORKERS" --eval-every 10000 \
  --emb-snapshots "$SNAPS" \
  --wet-cache /tmp/rnx2bc_swm/wet_50m.sqlite >> "$LOG" 2>&1
RC=$?
echo "[$(date '+%F %T')] $HOST $RUN seed$SEED EXIT=$RC" >> "$LOG"

python -u scripts/t48_manifest.py --run-dir "$RUNDIR" --host "$HOST" \
  --exit-code "$RC" --device "$DEV" --d-embed 64 --seed "$SEED" \
  --started "$STARTED" >> "$LOG" 2>&1
exit $RC
