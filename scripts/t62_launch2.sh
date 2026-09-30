#!/bin/bash
# Task 62 Block A relaunch after gpusrv10 went unreachable mid-run (~step 900).
# Two arms on gpusrv12 (40 cores: 2 x 20 workers), one on gpusrv13.
set -u
cd /bigtemp/rnx2bc/spatial-wm || exit 1
mkdir -p logs/t62
HOSTARG=${1:?usage: t62_launch2.sh <arms...>}
shift || true
dev=0
for arm in "$@"; do
  setsid nohup bash scripts/t62_run.sh "$arm" 0 "$dev" 60000 \
      > "logs/t62/launch_${arm}.out" 2>&1 < /dev/null &
  echo "launched $arm dev=$dev pid=$!"
  dev=$((dev+1))
  sleep 5
done
sleep 8
pgrep -u "$USER" -f 't62_run\.sh' | wc -l
