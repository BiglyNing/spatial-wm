#!/bin/bash
# Task 50 Stage 4 dispatcher: score every arm that has the requested step on disk,
# spread over the hosts NOT running a trainer.
#
#   scripts/t50_score_driver.sh <step> [host1 host2 ...]
#
# Scoring is CPU-bound (probe fitting; ~7 min and ~8 cores per snapshot at 60k), so it is
# kept OFF the training hosts entirely: a scoring job stealing cores from a trainer would
# show up as that trainer's stall, and stall is one of the numbers being reported.
set -u
cd /bigtemp/rnx2bc/spatial-wm || exit 1
STEP=$1; shift
HOSTS=("$@")
# gpusrv09 and gpusrv16 were in this pool when it was written and are now TRAINING
# (XL and S180, added at 02:46). Scoring on a training host steals cores from its
# generator and surfaces as that run's stall -- which is one of the numbers being
# reported -- so the pool is the hosts that are training nothing: gpusrv10 (80 cores),
# gpusrv11, gpusrv15 (40 each) and gpusrv17 (20; its GPU has a co-tenant, but scoring
# is CPU-only).
[ ${#HOSTS[@]} -eq 0 ] && HOSTS=(gpusrv10 gpusrv11 gpusrv15 gpusrv17)
mkdir -p logs/t50/score
i=0
for RD in runs/t50_*_transformer_seed*; do
  [ -d "$RD" ] || continue
  N=$(printf '%06d' "$STEP")
  if [ ! -f "$RD/emb/emb_${N}.npy" ] && [ ! -f "$RD/ckpt_${N}.pt" ]; then
    echo "skip $(basename $RD) @ $STEP (no snapshot and no checkpoint)"; continue
  fi
  OUT="$RD/t50_score_${N}.json"
  if [ -f "$OUT" ]; then echo "have $(basename $RD) @ $STEP"; continue; fi
  H=${HOSTS[$((i % ${#HOSTS[@]}))]}; i=$((i+1))
  LOG="logs/t50/score/$(basename $RD)_${N}.$H.log"
  timeout 60 ssh -o BatchMode=yes -o ConnectTimeout=10 "$H" "RD=$RD STEP=$STEP OUT=$OUT LOG=$LOG bash -s" <<'REMOTE' &
cd /bigtemp/rnx2bc/spatial-wm || exit 1
nohup setsid bash -c '
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate swm
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
python -u scripts/t50_score.py --run-dir '"$RD"' --steps '"$STEP"' \
  --out '"$OUT"' >> '"$LOG"' 2>&1
' >/dev/null 2>&1 </dev/null &
sleep 1
echo "  $(hostname) <- $(basename $RD) @ $STEP"
REMOTE
done
wait
echo "[$(date '+%F %T')] dispatched step $STEP"
