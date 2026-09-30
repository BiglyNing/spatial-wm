#!/bin/bash
# Detaching remote launcher for arbitrary train_model.py invocations.
#   _launch_generic.sh <gpu> <logname> <args...>
cd /bigtemp/rnx2bc/spatial-wm || exit 1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate swm
DEV=$1; LOG=$2; shift 2
CUDA_VISIBLE_DEVICES=$DEV nohup python -u scripts/train_model.py "$@" \
  > "logs/${LOG}.log" 2>&1 &
disown
sleep 3
echo "launched $LOG on gpu $DEV: $*"
