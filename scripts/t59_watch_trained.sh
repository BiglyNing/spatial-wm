#!/bin/bash
# Task 59 -- detached watcher: score the three T3-k TRAINED arms the moment each one's
# final checkpoint lands, then regenerate the gradcheck and the report.
#
# WHY THIS EXISTS. §13: "a gated analysis stage runs once its gate passes -- it does
# not, and nothing noticed." Task 48 lost a night because the parent process had exited
# before the manifests landed, so the gate never re-fired. This loop is `setsid`-detached
# and polls the artifacts themselves, so it survives the session that started it.
set -u
cd /bigtemp/rnx2bc/spatial-wm || exit 1
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate swm
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6
LOG=logs/t59/watch_trained.log
mkdir -p logs/t59
echo "[$(date '+%F %T')] watcher up on $(hostname) pid=$$" >> "$LOG"

declare -A HOST=( [5]=gpusrv01 [20]=gpusrv02 [50]=gpusrv05 )
declare -A DONE=( [5]=0 [20]=0 [50]=0 )
DEADLINE=$(( $(date +%s) + 15*3600 ))

while :; do
  all=1
  for k in 5 20 50; do
    CK="runs/t59_T3k${k}_transformer_seed0/ckpt_final.pt"
    OUTC="runs/sep12/t59_blockAB/T3k${k}_trained_curves.jsonl"
    if [ "${DONE[$k]}" = "1" ]; then continue; fi
    if grep -q "COMPLETE" "logs/t59/AB_T3k${k}_trained.log" 2>/dev/null; then
      DONE[$k]=1; echo "[$(date '+%F %T')] k=$k scoring COMPLETE" >> "$LOG"; continue
    fi
    all=0
    # dispatch once, only when the checkpoint exists and no scoring job is live
    if [ -f "$CK" ] && ! [ -f "logs/t59/AB_T3k${k}_trained.log" ]; then
      echo "[$(date '+%F %T')] k=$k ckpt present -> dispatch to ${HOST[$k]}" >> "$LOG"
      ssh -f -n -o BatchMode=yes "${HOST[$k]}" \
        "cd /bigtemp/rnx2bc/spatial-wm && \
         source \"\$(conda info --base)/etc/profile.d/conda.sh\" && conda activate swm && \
         export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6 && \
         setsid nohup python -u scripts/t59_blockAB.py --tables T3k${k}_trained \
           --out runs/sep12/t59_blockAB/T3k${k}_trained.jsonl \
           > logs/t59/AB_T3k${k}_trained.log 2>&1 < /dev/null &" \
        >> "$LOG" 2>&1
    fi
  done
  if [ "$all" = "1" ]; then
    echo "[$(date '+%F %T')] all three trained arms scored; finalising" >> "$LOG"
    python -u scripts/t59_gradcheck.py >> "$LOG" 2>&1
    python -u scripts/t59_report.py    >> "$LOG" 2>&1
    python -u scripts/stage_check.py   >> "$LOG" 2>&1
    echo "[$(date '+%F %T')] WATCHER DONE" >> "$LOG"
    exit 0
  fi
  if [ "$(date +%s)" -gt "$DEADLINE" ]; then
    echo "[$(date '+%F %T')] WATCHER TIMEOUT -- arms not all scored" >> "$LOG"; exit 2
  fi
  sleep 120
done
