#!/bin/bash
# Task 59 Block B -- launch the three T3-k arms, one per GPU, detached.
set -u
cd /bigtemp/rnx2bc/spatial-wm || exit 1
mkdir -p logs/t59
D=runs/sep12/t59_t3pin
dev=0
for k in 5 20 50; do
  pin="$D/t3_k${k}_f0.90_seed0.npz"
  [ -f "$pin" ] || { echo "MISSING $pin"; exit 3; }
  setsid nohup bash scripts/t59_t3pin_run.sh "$k" "$pin" 0 "$dev" 60000 2 \
      > "logs/t59/launch_k${k}.out" 2>&1 < /dev/null &
  echo "launched k=$k dev=$dev pid=$!"
  dev=$((dev+1))
  sleep 3
done
sleep 5
echo "--- live run scripts ---"
pgrep -u "$USER" -f 't59_t3pin_run\.sh' | wc -l
