#!/bin/bash
# Reliable remote launcher. Backgrounding a compound command inside `ssh host "... &"`
# does not survive the ssh exit -- nohup protects the python process but the shell chain
# around it still takes the SIGHUP. Running this script over ssh detaches properly.
cd /bigtemp/rnx2bc/spatial-wm || exit 1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate swm
TAG=$1; SEED=$2; DEV=$3
CUDA_VISIBLE_DEVICES=$DEV nohup python -u scripts/train_model.py --tag "$TAG" --run full \
  --steps 30000 --seed "$SEED" --eval-every 2000 \
  > "logs/${TAG}_train_seed${SEED}.log" 2>&1 &
disown
sleep 4
echo "launched seed $SEED pid $!"
