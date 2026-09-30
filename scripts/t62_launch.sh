#!/bin/bash
# Task 62 Block A -- launch the three training arms, one per GPU, detached, on gpusrv10.
# A2 (prior_injected) is NOT here: it is already on disk as runs/t45pi_transformer_seed{0,1,2}
# at the exact operating point (see §58.0). Only its missing analysis columns are built.
set -u
cd /bigtemp/rnx2bc/spatial-wm || exit 1
mkdir -p logs/t62
dev=0
for arm in winf dup transplant; do
  setsid nohup bash scripts/t62_run.sh "$arm" 0 "$dev" 60000 \
      > "logs/t62/launch_${arm}.out" 2>&1 < /dev/null &
  echo "launched $arm dev=$dev pid=$!"
  dev=$((dev+1))
  sleep 5
done
sleep 10
echo "--- live run scripts ---"
pgrep -u "$USER" -f 't62_run\.sh' | wc -l
