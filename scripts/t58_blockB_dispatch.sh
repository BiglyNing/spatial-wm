#!/bin/bash
# Task 58 Block B -- score L240 and S240 at every 30k checkpoint.
#
# `t50_score.py` UNCHANGED, one invocation per (run, step) writing its own file, so a
# session that dies leaves every finished snapshot on disk. Registration, both city
# diagonals, PCA (PR / dim_95 / entropy_dim), the loss curve, steps-to-0.10 and the TAIL
# SLOPE all come from that script; the exam accuracies by forward pass, the coherence
# sweep and the behavioural set are separate units (t58_blockB_acc.py,
# t58_blockB_coherence.sh, t58_blockB_behav.sh).
#
# By EXPLICIT run name, never a runs/t50_* glob.
# Scoring is kept OFF gpusrv09, which is training L240 -- stolen cores surface as the
# trainer's stall, and stall is a reported number (§52 Block C).
set -u
cd /bigtemp/rnx2bc/spatial-wm || exit 1
POOL=(gpusrv08 gpusrv07 gpusrv12 gpusrv08 gpusrv07 gpusrv12 gpusrv08 gpusrv07)
STEPS_ALL="30000 60000 90000 120000 150000 180000 210000 240000"
mkdir -p logs/t58/score
i=0; n_disp=0
for RD_ in t50_L240_transformer_seed0 t50_S240_transformer_seed0; do
  for STEP in $STEPS_ALL; do
    RD="runs/$RD_"; N=$(printf '%06d' "$STEP")
    OUT="$RD/t58_score_${N}.json"
    [ -f "$OUT" ] && continue
    if [ ! -f "$RD/emb/emb_${N}.npy" ] && [ ! -f "$RD/ckpt_${N}.pt" ]; then continue; fi
    LOG="logs/t58/score/${RD_}_${N}.log"
    # a running job for this cell leaves a marker; do not double-dispatch
    [ -f "$LOG.claimed" ] && continue
    H=${POOL[$((i % ${#POOL[@]}))]}; i=$((i+1)); n_disp=$((n_disp+1))
    date "+%F %T claimed on $H" > "$LOG.claimed"
    echo "dispatch $RD_ @ $STEP -> $H"
    timeout 60 ssh -o BatchMode=yes -o ConnectTimeout=10 "$H" \
      "RD=$RD STEP=$STEP OUT=$OUT LOG=$LOG bash -s" <<'REMOTE' &
cd /bigtemp/rnx2bc/spatial-wm || exit 1
nohup setsid bash -c '
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate swm
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6
echo "[$(date "+%F %T")] $(hostname) start" >> '"$LOG"'
python -u scripts/t50_score.py --run-dir '"$RD"' --steps '"$STEP"' \
  --out '"$OUT"' >> '"$LOG"' 2>&1
echo "[$(date "+%F %T")] EXIT=$? " >> '"$LOG"'
rm -f '"$LOG"'.claimed
' >/dev/null 2>&1 </dev/null &
sleep 1
REMOTE
    sleep 1
  done
done
wait
echo "dispatched $n_disp"
