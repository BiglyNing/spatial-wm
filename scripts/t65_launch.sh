#!/bin/bash
# Task 65 Block C -- the four seed arms, one per HOST (§13: cores bind, not GPUs), detached.
# = t64_launch.sh with the arm list changed. Null seeds 1/2 do not exist at the operating
# point, so both transplant seeds use null seed 0's table (see t65_tables.py).
set -u
cd /bigtemp/rnx2bc/spatial-wm || exit 1
mkdir -p logs/t65
launch () {  # host arm seed dev
  local h=$1 arm=$2 seed=$3 dev=$4
  timeout 30 ssh -o BatchMode=yes -o ConnectTimeout=10 "$h" \
    "cd /bigtemp/rnx2bc/spatial-wm && setsid nohup bash scripts/t65_run.sh $arm $seed $dev 60000 \
       > logs/t65/launch_${arm}_s${seed}.${h}.out 2>&1 < /dev/null & echo \"launched $arm s$seed on $h dev=$dev pid=\$!\""
}
launch gpusrv09 frozenown  1 0
launch gpusrv10 frozenown  2 0
launch gpusrv12 transplant 1 0
launch gpusrv07 transplant 2 0
