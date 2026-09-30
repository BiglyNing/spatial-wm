#!/bin/bash
# Task 56 Block C -- score the 72k arms at 30k/60k/72k.
#
# TARGETED at L72/S72 by name rather than globbing runs/t50_*: L240 and S240 are training
# in the same namespace and the brief says explicitly not to score them. A glob would pick
# them up the moment their 30k checkpoint lands.
#
# Scoring is CPU-bound probe fitting (~7 min, ~8 cores per snapshot), so it is kept OFF
# every training host: stolen cores surface as a trainer's stall, and stall is a reported
# number. Pool is the hosts training nothing. gpusrv11 is in the pool DESPITE its broken
# GPU (§51b) precisely because this work is CPU-only -- it is 40 idle cores.
set -u
cd /bigtemp/rnx2bc/spatial-wm || exit 1
HOSTS=(gpusrv11 gpusrv11 gpusrv07 gpusrv08 gpusrv11 gpusrv07)
RUNS_=(t50_L72_transformer_seed0 t50_S72_transformer_seed0)
STEPS_=(30000 60000 72000)
mkdir -p logs/t56/score
i=0
for RD_ in "${RUNS_[@]}"; do
  for STEP in "${STEPS_[@]}"; do
    RD="runs/$RD_"; N=$(printf '%06d' "$STEP")
    OUT="$RD/t50_score_${N}.json"
    if [ -f "$OUT" ]; then echo "have $RD_ @ $STEP"; continue; fi
    if [ ! -f "$RD/emb/emb_${N}.npy" ] && [ ! -f "$RD/ckpt_${N}.pt" ]; then
      echo "skip $RD_ @ $STEP (no table)"; continue; fi
    H=${HOSTS[$((i % ${#HOSTS[@]}))]}; i=$((i+1))
    LOG="logs/t56/score/${RD_}_${N}.$H.log"
    echo "dispatch $RD_ @ $STEP -> $H"
    timeout 60 ssh -o BatchMode=yes -o ConnectTimeout=10 "$H" \
      "RD=$RD STEP=$STEP OUT=$OUT LOG=$LOG bash -s" <<'REMOTE' &
cd /bigtemp/rnx2bc/spatial-wm || exit 1
nohup setsid bash -c '
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate swm
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
python -u scripts/t50_score.py --run-dir '"$RD"' --steps '"$STEP"' \
  --out '"$OUT"' >> '"$LOG"' 2>&1
' >/dev/null 2>&1 </dev/null &
sleep 2
REMOTE
    sleep 1
  done
done
wait
echo "all dispatched"
