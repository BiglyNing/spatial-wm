#!/bin/bash
# Task 64 -- launch the two MISSING training arms, one per host, detached.
#
# NOT here, deliberately:
#   A2-s1 / A2-s2 -- already on disk as runs/t45pi_transformer_seed{1,2} at the exact
#   operating point, 60k steps, embed_pin null, per-seed init files (verified). Task 62's
#   own launcher records the same for seed 0. Only analysis columns are needed.
#
# One arm per HOST, not per GPU: §13 records that cores are the binding resource and that
# 20 workers per arm contend when co-located.
set -u
cd /bigtemp/rnx2bc/spatial-wm || exit 1
mkdir -p logs/t64
launch () {  # host arm dev
  local h=$1 arm=$2 dev=$3
  ssh -o BatchMode=yes -o ConnectTimeout=10 "$h" \
    "cd /bigtemp/rnx2bc/spatial-wm && setsid nohup bash scripts/t64_run.sh $arm 0 $dev 60000 \
       > logs/t64/launch_${arm}.${h}.out 2>&1 < /dev/null & echo \"launched $arm on $h dev=$dev pid=\$!\""
}
launch gpusrv07 frozenown 0
launch gpusrv10 twininit  0
