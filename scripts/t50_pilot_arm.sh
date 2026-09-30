#!/bin/bash
# One pilot arm on one GPU. Split out of t50_pilot.sh because the first pilot found the
# 8 GiB Quadro RTX 4000 cards cannot hold L at all (OOM at 7.30/7.60 GiB) and put M at
# 1.67 it/s against S's 3.72 -- i.e. everything above S is GPU-bound, so the arm's
# it/s is a property of the CARD and has to be re-measured on the 20 GiB RTX 4000 Ada
# hosts where the big arms will actually run.
#   usage: t50_pilot_arm.sh <tag> <d_model> <layers> <d_ff> <dev> [steps] [workers]
set -u
cd /bigtemp/rnx2bc/spatial-wm || exit 1
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate swm
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
TAG=$1; DM=$2; NL=$3; DF=$4; DEV=$5; STEPS=${6:-500}; WORKERS=${7:-20}
HOST=$(hostname); mkdir -p logs/t50
LOG=logs/t50/pilotarm_${TAG}.$HOST.$$.log
RUN="t50p_${TAG}"
rm -rf "runs/${RUN}_transformer_seed0"
echo "=== [$(date '+%F %T')] $HOST dev$DEV pilot $TAG ${DM}x${NL} d_ff=$DF steps=$STEPS workers=$WORKERS ===" >> "$LOG"
( while true; do nvidia-smi --query-compute-apps=used_memory --format=csv,noheader -i "$DEV" 2>/dev/null; sleep 4; done ) > "/tmp/rnx2bc_swm/mem_${TAG}.txt" 2>&1 &
MP=$!
T0=$(date +%s)
CUDA_VISIBLE_DEVICES=$DEV python -u scripts/train_fresh.py \
  --run "$RUN" --shared-run t28 --from-config runs/t39_d64_transformer_seed0/config.json \
  --config-diff-max 6 --arch transformer --seed 0 \
  --d-model "$DM" --layers "$NL" --d-ff "$DF" \
  --steps "$STEPS" --workers "$WORKERS" --eval-every 100000 \
  --wet-cache /tmp/rnx2bc_swm/wet_50m.sqlite >> "$LOG" 2>&1
RC=$?; T1=$(date +%s); kill $MP 2>/dev/null
echo "[$(date '+%F %T')] pilot $TAG EXIT=$RC wall=$((T1-T0))s" >> "$LOG"
python -u scripts/t50_pilot_read.py --run-dir "runs/${RUN}_transformer_seed0" \
  --tag "$TAG" --body "${DM}x${NL}" --wall "$((T1-T0))" --host "$HOST" \
  --mem-file "/tmp/rnx2bc_swm/mem_${TAG}.txt" --exit-code "$RC" >> "$LOG" 2>&1
