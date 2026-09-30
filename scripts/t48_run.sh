#!/bin/bash
# One Task 48 arm: an ordinary unpinned model at width d.
#   usage: t48_run.sh <d_embed> <seed> <cuda_device>
#
# Differences from run39.sh, all of them required by the Task 48 spec:
#   * §1  config is INHERITED from the seed-matched t39_d64 baseline via --from-config,
#         and only --d-embed is typed. --config-diff-max 1 refuses to train if the
#         machine diff has more than the one intended entry.
#   * §1  pre-flight asserts alpha=19.0247 and the rest of the frozen operating point
#         out of the inherited config, and aborts before a 4.6 h run rather than after.
#   * §4  embedding snapshots at 0,250,500,1k,2k,5k,10k,20k,40k,60k; diagnostics every
#         1,000 steps (grad norms split embed/body, rows moved, canaries, row norms).
#   * §7  log path carries host AND pid and is opened with >> -- never > . §44b: a
#         relaunch on another host truncated a live run's log with > and hid a six-day
#         hang behind another host's EXIT=0.
#   * §7  the manifest is the only success artifact, written atomically at the end with
#         every checkpoint hashed.
set -u
cd /bigtemp/rnx2bc/spatial-wm || exit 1
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate swm

# One thread per process. 20 workers each spawning one BLAS thread per core is ~1,960
# threads against ulimit -u 2000, and a second job then cannot fork at all.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

D=$1; SEED=$2; DEV=${3:-0}
STEPS=${STEPS:-60000}; WORKERS=${WORKERS:-20}
BASE="runs/t39_d64_transformer_seed${SEED}/config.json"
RUN="t48_d${D}"
RUNDIR="runs/${RUN}_transformer_seed${SEED}"
SNAPS="0,250,500,1000,2000,5000,10000,20000,40000,60000"
HOST=$(hostname)
LOG="logs/t48/${RUN}_seed${SEED}.${HOST}.$$.log"
mkdir -p logs/t48
STARTED=$(date '+%F %T')
echo "[$STARTED] $HOST pid=$$ d_embed=$D seed=$SEED dev=$DEV steps=$STEPS" >> "$LOG"

if [ ! -f "$BASE" ]; then
  echo "[$(date '+%F %T')] MISSING BASELINE $BASE" >> "$LOG"; exit 3
fi

# ---- pre-flight (§1). Aborts the arm before any GPU time is spent. ----------
CUDA_VISIBLE_DEVICES=$DEV python -u scripts/t48_preflight.py \
  --from-config "$BASE" --d-embed "$D" --device "$DEV" \
  --wet-cache /tmp/rnx2bc_swm/wet_50m.sqlite --expect-gpus 1 >> "$LOG" 2>&1
if [ $? -ne 0 ]; then
  echo "[$(date '+%F %T')] $HOST d=$D seed=$SEED PREFLIGHT FAILED, not training" >> "$LOG"
  exit 4
fi

# ---- train -----------------------------------------------------------------
CUDA_VISIBLE_DEVICES=$DEV python -u scripts/train_fresh.py \
  --run "$RUN" --shared-run t28 --from-config "$BASE" --config-diff-max 1 \
  --arch transformer --seed "$SEED" --d-embed "$D" \
  --steps "$STEPS" --workers "$WORKERS" --eval-every 10000 \
  --emb-snapshots "$SNAPS" \
  --wet-cache /tmp/rnx2bc_swm/wet_50m.sqlite >> "$LOG" 2>&1
RC=$?
echo "[$(date '+%F %T')] $HOST $RUN seed$SEED EXIT=$RC" >> "$LOG"

# ---- manifest (§7). The only success artifact. -----------------------------
python -u scripts/t48_manifest.py --run-dir "$RUNDIR" --host "$HOST" \
  --exit-code "$RC" --device "$DEV" --d-embed "$D" --seed "$SEED" \
  --started "$STARTED" >> "$LOG" 2>&1
exit $RC
