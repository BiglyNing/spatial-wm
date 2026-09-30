#!/bin/bash
# Task 59 Blocks A/B -- one subject per process, spread over the idle CPU hosts.
# Each subject writes its OWN jsonl so no two hosts contend for one lock over shared
# storage; the report globs them back together.
# ssh -f -n is required: without it ssh holds the channel open waiting on the
# backgrounded child's inherited fds and the dispatcher blocks on the first host.
set -u
cd /bigtemp/rnx2bc/spatial-wm || exit 1
mkdir -p logs/t59 runs/sep12/t59_blockAB

RUNONE() {  # host, tag, extra-args...
  local H=$1; shift; local TAG=$1; shift
  if [ -f "logs/t59/AB_${TAG}.log" ] && grep -q "COMPLETE" "logs/t59/AB_${TAG}.log" 2>/dev/null; then
    echo "  skip $TAG (already complete)"; return
  fi
  ssh -f -n -o BatchMode=yes -o StrictHostKeyChecking=no "$H" \
    "cd /bigtemp/rnx2bc/spatial-wm && \
     source \"\$(conda info --base)/etc/profile.d/conda.sh\" && conda activate swm && \
     export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6 && \
     setsid nohup python -u scripts/t59_blockAB.py $* \
       --out runs/sep12/t59_blockAB/${TAG}.jsonl \
       > logs/t59/AB_${TAG}.log 2>&1 < /dev/null &"
  echo "  dispatched $TAG -> $H"
}

case "${1:-main}" in
main)
  RUNONE gpusrv01 T6_random          --tables T6_random
  RUNONE gpusrv02 T3_charts          --tables T3_charts
  RUNONE gpusrv02 T3k5_init          --tables T3k5_init
  RUNONE gpusrv05 T3k20_init         --tables T3k20_init
  RUNONE gpusrv05 T3k50_init         --tables T3k50_init
  RUNONE gpusrv06 NLPINb_seed0       --tables NLPINb_seed0
  RUNONE gpusrv06 pairmlp_null_seed0 --tables pairmlp_null_seed0
  RUNONE gpusrv07 model_seed0        --tables model_seed0
  RUNONE gpusrv07 model_seed1        --tables model_seed1
  RUNONE gpusrv12 model_seed2        --tables model_seed2
  RUNONE gpusrv12 unmatched_model_seed0 --tables model_seed0 --draws 1 --no-match
  RUNONE gpusrv09 unmatched_model_seed1 --tables model_seed1 --draws 1 --no-match
  RUNONE gpusrv09 unmatched_model_seed2 --tables model_seed2 --draws 1 --no-match
  ;;
trained)
  RUNONE gpusrv01 T3k5_trained  --tables T3k5_trained
  RUNONE gpusrv02 T3k20_trained --tables T3k20_trained
  RUNONE gpusrv05 T3k50_trained --tables T3k50_trained
  ;;
esac
echo "all dispatched"
