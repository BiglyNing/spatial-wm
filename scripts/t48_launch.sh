#!/bin/bash
# Task 48 sweep launcher. Fires ONE width per host, three seeds sequentially.
#
# §3 placement. Cores are the binding resource, not GPUs (§44c): ~40 logical cores feed
# ONE trainer at sub-2% stall, and a 20-core host sits at ~48% and costs an extra hour a
# run, so 20-core hosts are excluded entirely. All three seeds of a width share a host so
# that within-width seed sd -- the quantity P1 is judged against -- is not partly a host
# effect.
#
#   d=4   gpusrv14   40 cores, clean (no other users)
#   d=8   gpusrv15   40 cores, clean
#   d=16  gpusrv11   40 cores, clean, via gpurun (§44a dead-card mask)
#   d=32  gpusrv13   40 cores, one idle co-tenant
#   d=48  gpusrv16   40 cores, one idle co-tenant
#
# d=64 is NOT rerun: t39_d64 seeds 0/1/2 already exist at this exact operating point and
# are reused (§3).
#
# The remote command is delivered on stdin rather than as an argument string. An inline
# `ssh host "cd ... && nohup ... &"` silently dropped the cd three times during setup and
# started nothing at all; piping a real script removes the quoting layer entirely.
set -u
cd /bigtemp/rnx2bc/spatial-wm || exit 1

run_remote () {   # host width gpurun_flag
  local h=$1 d=$2 g=${3:-}
  timeout 40 ssh -o BatchMode=yes -o ConnectTimeout=10 "$h" "D=$d G=$g bash -s" <<'REMOTE'
cd /bigtemp/rnx2bc/spatial-wm || exit 1
nohup setsid bash scripts/t48_width_driver.sh "$D" "$G" >/dev/null 2>&1 < /dev/null &
sleep 2
n=$(ps -u "$(id -un)" -o args= --no-headers | grep -c '[t]48_width_driver')
echo "  $(hostname) d=$D driver_procs=$n"
REMOTE
}

echo "[$(date '+%F %T')] Task 48 sweep launch"
run_remote gpusrv14 4
run_remote gpusrv15 8
run_remote gpusrv11 16 gpurun
run_remote gpusrv13 32
run_remote gpusrv16 48
echo "[$(date '+%F %T')] all launches issued"
