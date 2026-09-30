#!/bin/bash
set -u
cd /bigtemp/rnx2bc/spatial-wm || exit 1
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate swm
LOG=logs/t56/waitF2.$(hostname).$$.log; mkdir -p logs/t56
DEADLINE=$(( $(date +%s) + 14*3600 ))
while :; do
  N=0
  for s in 0 1 2; do
    [ -f "runs/t56_NLPINa_transformer_seed${s}/ckpt_final.pt" ] && N=$((N+1))
  done
  echo "[$(date '+%F %T')] ckpt_final present: $N/3" >> "$LOG"
  [ "$N" -ge 3 ] && break
  [ "$(date +%s)" -gt "$DEADLINE" ] && break
  sleep 300
done
export OMP_NUM_THREADS=8
CUDA_VISIBLE_DEVICES=${DEV:-1} python -u scripts/t56_nlpin_post.py >> "$LOG" 2>&1
echo "[$(date '+%F %T')] nlpin_post EXIT=$?" >> "$LOG"
tail -25 "$LOG"
