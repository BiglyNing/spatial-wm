#!/bin/bash
# Task 60 Blocks A/B -- one subject per process, spread over the idle hosts.
# Mirrors t59_launch_AB.sh: `ssh -f -n` is required (without it ssh holds the channel
# open on the backgrounded child's inherited fds and the dispatcher blocks on host 1),
# and each subject writes its OWN jsonl so no two hosts contend for one lock.
set -u
cd /bigtemp/rnx2bc/spatial-wm || exit 1
mkdir -p logs/t60 runs/sep13/t60_cells

RUNONE() {  # host, subject, extra-args...
  local H=$1; shift; local S=$1; shift
  if grep -q "COMPLETE" "logs/t60/probe_${S}.log" 2>/dev/null; then
    echo "  skip $S (already complete)"; return
  fi
  ssh -f -n -o BatchMode=yes -o StrictHostKeyChecking=no "$H" \
    "cd /bigtemp/rnx2bc/spatial-wm && \
     source \"\$(conda info --base)/etc/profile.d/conda.sh\" && conda activate swm && \
     export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6 && \
     setsid nohup python -u scripts/t60_probe.py --subject $S $* \
       > logs/t60/probe_${S}.log 2>&1 < /dev/null &"
  echo "  dispatched $S -> $H"
}

case "${1:-main}" in
main)
  RUNONE gpusrv01 model_seed0
  RUNONE gpusrv02 model_seed1
  RUNONE gpusrv05 model_seed2
  RUNONE gpusrv08 pairmlp_null
  RUNONE gpusrv10 untrained
  RUNONE gpusrv10 T1_trained
  RUNONE gpusrv11 T3k50_trained
  RUNONE gpusrv11 NLPINb_trained
  ;;
t6)
  RUNONE gpusrv01 T6frozen_trained
  RUNONE gpusrv02 T6perm_trained
  ;;
esac
echo "dispatch done $(date -Is)"
