#!/bin/bash
# Task 50 Stage 2: the 500-step pilot. Four bodies, ONE AT A TIME on an uncontended
# host, so it/s and stall are properties of the arm and not of a co-tenant.
#
# Every wall-clock number in this project comes from a GENERATION-bound regime: d_embed
# does not move it/s (§44c) and what moves it is cores per run. None of that
# extrapolates to a 12x body, which is the whole reason this pilot exists: it measures
# where the crossover from generation-bound to GPU-bound sits.
set -u
cd /bigtemp/rnx2bc/spatial-wm || exit 1
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate swm
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

BASE=runs/t39_d64_transformer_seed0/config.json
STEPS=${STEPS:-500}; WORKERS=${WORKERS:-20}; DEV=${DEV:-0}
HOST=$(hostname); mkdir -p logs/t50 runs/sep03
LOG=logs/t50/pilot.$HOST.$$.log

run_arm () {   # tag d_model layers d_ff
  local tag=$1 dm=$2 nl=$3 df=$4
  local run="t50p_${tag}"
  echo "=== [$(date '+%F %T')] pilot $tag  ${dm}x${nl} d_ff=$df  steps=$STEPS ===" >> "$LOG"
  rm -rf "runs/${run}_transformer_seed0"
  # peak GPU memory, sampled from outside the trainer: torch's own counter is not in
  # the history and a co-tenant would contaminate nvidia-smi's total, so the host is
  # uncontended by construction and this is the process's own allocation.
  ( while true; do nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader \
      2>/dev/null | grep -E "^$$|" ; sleep 5; done ) > /tmp/rnx2bc_swm/mem_${tag}.txt 2>&1 &
  local MP=$!
  local t0=$(date +%s)
  CUDA_VISIBLE_DEVICES=$DEV python -u scripts/train_fresh.py \
    --run "$run" --shared-run t28 --from-config "$BASE" --config-diff-max 6 \
    --arch transformer --seed 0 --d-model "$dm" --layers "$nl" --d-ff "$df" \
    --steps "$STEPS" --workers "$WORKERS" --eval-every 100000 \
    --wet-cache /tmp/rnx2bc_swm/wet_50m.sqlite >> "$LOG" 2>&1
  local rc=$?; local t1=$(date +%s)
  kill $MP 2>/dev/null
  echo "[$(date '+%F %T')] pilot $tag EXIT=$rc wall=$((t1-t0))s" >> "$LOG"
  python -u scripts/t50_pilot_read.py --run-dir "runs/${run}_transformer_seed0" \
    --tag "$tag" --body "${dm}x${nl}" --wall "$((t1-t0))" --host "$HOST" \
    --mem-file "/tmp/rnx2bc_swm/mem_${tag}.txt" --exit-code "$rc" >> "$LOG" 2>&1
}

echo "[$(date '+%F %T')] Task 50 Stage 2 pilot on $HOST, ${STEPS} steps/arm" | tee -a "$LOG"
run_arm S 128 6  512
run_arm M 256 6  1024
run_arm L 384 8  1536
run_arm D 128 12 512
echo "[$(date '+%F %T')] pilot complete" >> "$LOG"
python -u scripts/t50_pilot_read.py --collect --out runs/sep03/t50_pilot.json >> "$LOG" 2>&1
echo "[$(date '+%F %T')] PILOT DONE" >> "$LOG"
