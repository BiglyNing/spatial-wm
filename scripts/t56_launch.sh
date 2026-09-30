#!/bin/bash
# t56_launch.sh <host> <tag> <pin_npz> <seed> <dev> <steps> <diffmax> <workers>
set -u
cd /bigtemp/rnx2bc/spatial-wm || exit 1
H=$1; TAG=$2; PIN=$3; SEED=$4; DEV=$5; ST=$6; DX=$7; W=$8
timeout 90 ssh -o BatchMode=yes -o ConnectTimeout=10 "$H" \
  "TAG=$TAG PIN=$PIN SEED=$SEED DEV=$DEV ST=$ST DX=$DX W=$W bash -s" <<'REMOTE'
cd /bigtemp/rnx2bc/spatial-wm || exit 1
bash .scratch/prep_host.sh >/dev/null 2>&1
mkdir -p logs/t56
WORKERS=$W nohup setsid bash scripts/t56_nlpin_run.sh "$TAG" "$PIN" "$SEED" "$DEV" "$ST" "$DX" \
  >/dev/null 2>&1 </dev/null &
sleep 3
echo "  $(hostname) $TAG seed$SEED dev$DEV steps=$ST workers=$W procs=$(ps -u "$(id -un)" -o args= --no-headers | grep -c '[t]56_nlpin_run.sh')"
REMOTE
