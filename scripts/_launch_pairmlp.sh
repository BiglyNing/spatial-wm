#!/bin/bash
# Remote shell starts in $HOME -- cd before any relative path is used.
cd /bigtemp/rnx2bc/spatial-wm || exit 1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate swm
CUDA_VISIBLE_DEVICES=$1 nohup python -u scripts/train_pair_mlp.py --tag main2k --seed $2 \
  > "logs/pairmlp_refit_s$2.log" 2>&1 &
disown
sleep 3
echo "launched pairmlp seed $2 on gpu $1"
