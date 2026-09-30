#!/bin/bash
# Remote shell starts in $HOME; cd before any relative path is used.
cd /bigtemp/rnx2bc/spatial-wm || exit 1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate swm
DEV=$1; LOG=$2; shift 2
CUDA_VISIBLE_DEVICES=$DEV nohup python -u "$@" > "logs/${LOG}.log" 2>&1 &
disown
sleep 3
echo "launched $LOG on gpu $DEV"
