#!/bin/bash
# One Task 50 scaling arm.
#   usage: t50_run.sh <tag> <d_model> <layers> <d_ff> <seed> <cuda_device> [steps]
#
# Inherited from Task 48's runner, and differing from it only where Task 50 requires:
#   * §1  config INHERITED from the seed-matched t39_d64 baseline via --from-config;
#         only the body fields and the step horizon are typed. The machine diff is
#         printed and capped.
#   * §3  ONE CONTINUOUS RUN to the full horizon. The LR schedule is cosine-annealed
#         to `cfg.steps` (src/swm/train.py:51), and `ckpt_*.pt` stores model weights,
#         step and config -- NOT optimizer state and NOT the RNG stream. So a stop and
#         restart is a warm start, not a continuation, and cannot be made exact without
#         changing the checkpoint format. The horizon is therefore set to 120k FROM THE
#         START for every arm, and the 30k/60k/90k checkpoints are scored while the run
#         keeps going. Consequence, flagged everywhere it matters: the 60k point here is
#         mid-schedule (LR still high) and is NOT comparable to t39_d64's fully annealed
#         60k. S@120k vs t39_d64@60k is the duration comparison; L@120k vs S@120k is the
#         size comparison. Both are like-for-like; the mixed one is not.
#   * §4  embedding snapshots on the trajectory plus every 30k scoring point.
#   * §7  log path carries host AND pid, opened with >> (§44b).
#   * §7  manifest is the only success artifact, written atomically with every
#         checkpoint hashed (A7).
set -u
cd /bigtemp/rnx2bc/spatial-wm || exit 1
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate swm
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

TAG=$1; DM=$2; NL=$3; DF=$4; SEED=$5; DEV=${6:-0}; STEPS=${7:-120000}
DIFFMAX=${8:-4}   # EXACT expected count of real config-diff entries for this arm
WORKERS=${WORKERS:-20}
BASE="runs/t39_d64_transformer_seed${SEED}/config.json"
RUN="t50_${TAG}"
RUNDIR="runs/${RUN}_transformer_seed${SEED}"
SNAPS="0,250,500,1000,2000,5000,10000,20000,30000,40000,60000,90000,120000,150000"
HOST=$(hostname)
LOG="logs/t50/${RUN}_seed${SEED}.${HOST}.$$.log"
mkdir -p logs/t50
STARTED=$(date '+%F %T')
echo "[$STARTED] $HOST pid=$$ tag=$TAG body=${DM}x${NL} d_ff=$DF seed=$SEED dev=$DEV steps=$STEPS expected_diff_entries=$DIFFMAX" >> "$LOG"

if [ ! -f "$BASE" ]; then
  echo "[$(date '+%F %T')] MISSING BASELINE $BASE" >> "$LOG"; exit 3
fi

CUDA_VISIBLE_DEVICES=$DEV python -u scripts/t48_preflight.py \
  --from-config "$BASE" --d-embed 64 --device "$DEV" \
  --wet-cache /tmp/rnx2bc_swm/wet_50m.sqlite --expect-gpus 1 >> "$LOG" 2>&1
if [ $? -ne 0 ]; then
  echo "[$(date '+%F %T')] $HOST $TAG seed=$SEED PREFLIGHT FAILED, not training" >> "$LOG"
  exit 4
fi

CUDA_VISIBLE_DEVICES=$DEV python -u scripts/train_fresh.py \
  --run "$RUN" --shared-run t28 --from-config "$BASE" --config-diff-max "$DIFFMAX" \
  --arch transformer --seed "$SEED" \
  --d-model "$DM" --layers "$NL" --d-ff "$DF" \
  --steps "$STEPS" --workers "$WORKERS" --eval-every 10000 \
  --emb-snapshots "$SNAPS" \
  --wet-cache /tmp/rnx2bc_swm/wet_50m.sqlite >> "$LOG" 2>&1
RC=$?
echo "[$(date '+%F %T')] $HOST $RUN seed$SEED EXIT=$RC" >> "$LOG"

python -u scripts/t48_manifest.py --run-dir "$RUNDIR" --host "$HOST" \
  --exit-code "$RC" --device "$DEV" --d-embed 64 --seed "$SEED" \
  --started "$STARTED" >> "$LOG" 2>&1
exit $RC
