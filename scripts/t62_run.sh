#!/bin/bash
# One Task 62 Block A training arm. Mirrors t60_t6pin_run.sh field for field; the only
# differences are which arm-specific flags get appended.
#   usage: t62_run.sh <arm:winf|dup|transplant> <seed> <cuda_device> [steps]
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
mkdir -p logs/t62

case "$ARM" in
  winf)
    RUN="t62_winf"; SHARED="t28"; DIFFMAX=1
    EXTRA=(--w-km inf) ;;
  dup)
    # V changes, so this arm owns its exam; 7 diff entries, all consequences of the
    # one intended change (see §58). Asserted, not waved through.
    RUN="t62_dup"; SHARED="t62dup"; DIFFMAX=7
    EXTRA=(--city-frame cities_cities15000_wdedup_pop50000_DUP150.parquet
           --window-scales-tag pop50kdup) ;;
  transplant)
    RUN="t62_transplant"; SHARED="t28"; DIFFMAX=2
    P="runs/sep15/t62_transplant/transplant_seed${SEED}.npz"
    [ -f "$P" ] || { echo "MISSING $P"; exit 3; }
    EXTRA=(--embed-init "$P" --embed-pin "$P") ;;
  *) echo "unknown arm $ARM"; exit 2 ;;
esac

RUNDIR="runs/${RUN}_transformer_seed${SEED}"
LOG="logs/t62/${RUN}_seed${SEED}.${HOST}.$$.log"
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
