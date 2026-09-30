#!/bin/bash
# Task 50 Stage 1: fleet-wide set-blind tally.
# One shard per ~38 logical cores; gpusrv10 (80 cores) takes two. gpusrv12 is held out
# for the Stage 2 pilot, which must run on an uncontended host to give a usable it/s.
# Remote command on stdin, never as an argument string (§ t48_launch.sh).
set -u
cd /bigtemp/rnx2bc/spatial-wm || exit 1
SNAPS=${SNAPS:-200000,1000000,2000000,4000000}

launch () {  # host shard seed
  local h=$1 sh=$2 sd=$3
  timeout 40 ssh -o BatchMode=yes -o ConnectTimeout=10 "$h" "SH=$sh SD=$sd SNAPS=$SNAPS bash -s" <<'REMOTE'
cd /bigtemp/rnx2bc/spatial-wm || exit 1
mkdir -p logs/t50
nohup setsid bash -c '
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate swm
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -u scripts/t50_setblind.py tally --shard '"$SH"' --seed '"$SD"' \
   --workers 38 --snapshots '"$SNAPS"' \
   >> logs/t50/tally_'"$SH"'.$(hostname).$$.log 2>&1
' >/dev/null 2>&1 </dev/null &
sleep 2
echo "  $(hostname) shard=$SH procs=$(ps -u "$(id -un)" -o args= --no-headers | grep -c '[t]50_setblind')"
REMOTE
}

echo "[$(date '+%F %T')] Task 50 Stage 1 tally launch, snapshots=$SNAPS"
launch gpusrv09 A 5001
launch gpusrv10 B 5002
launch gpusrv10 C 5003
launch gpusrv11 D 5004
launch gpusrv13 E 5005
launch gpusrv14 F 5006
launch gpusrv15 G 5007
launch gpusrv16 H 5008
echo "[$(date '+%F %T')] all tally shards issued"
