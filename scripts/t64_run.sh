#!/bin/bash
# One Task 64 training arm. Mirrors t60_t6pin_run.sh field for field; the only
# differences are which arm-specific flags get appended.
#   usage: t64_run.sh <arm:frozenown|twininit> <seed> <cuda_device> [steps]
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
  frozenown)
    # Block B. Same pin device and same R_SEED as t62's transplant arm; the ONLY
    # difference is the identity of P (the model's own table, not the null's), so the
    # config diff is the same 2 entries: model.embed_init and model.embed_pin.
    RUN="t64_frozenown"; SHARED="t28"; DIFFMAX=2
    P="runs/sep25/t64_frozenown/frozenown_seed${SEED}.npz"
    [ -f "$P" ] || { echo "MISSING $P"; exit 3; }
    EXTRA=(--embed-init "$P" --embed-pin "$P") ;;
  twininit)
    # Block C1. A3 exactly, plus --embed-init. A3 itself carries 7 diff entries against
    # the baseline (V, cities_path, window_scales, n_centres, centres_sha, y_mean,
    # y_std -- all consequences of the one intended vocabulary change, §58); the added
    # embed_init makes 8. Shares A3's exam, as A3 owns its own (--shared-run t62dup).
    RUN="t64_twininit"; SHARED="t62dup"; DIFFMAX=8
    P="runs/sep25/t64_twininit/twininit_seed${SEED}.npz"
    [ -f "$P" ] || { echo "MISSING $P"; exit 3; }
    EXTRA=(--city-frame cities_cities15000_wdedup_pop50000_DUP150.parquet
           --window-scales-tag pop50kdup
           --embed-init "$P") ;;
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
