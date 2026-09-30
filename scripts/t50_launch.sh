#!/bin/bash
# Task 50 Stage 3 launcher. See §46b for the published plan and the sizing evidence.
#   t50_launch.sh <host> <tag> <d_model> <layers> <d_ff> <seed> <dev> <steps> <diffmax> <workers>
set -u
cd /bigtemp/rnx2bc/spatial-wm || exit 1
H=$1; TAG=$2; DM=$3; NL=$4; DF=$5; SEED=$6; DEV=$7; ST=$8; DX=$9; W=${10}
timeout 90 ssh -o BatchMode=yes -o ConnectTimeout=10 "$H" \
  "TAG=$TAG DM=$DM NL=$NL DF=$DF SEED=$SEED DEV=$DEV ST=$ST DX=$DX W=$W bash -s" <<'REMOTE'
cd /bigtemp/rnx2bc/spatial-wm || exit 1
bash .scratch/prep_host.sh >/dev/null 2>&1
mkdir -p logs/t50
WORKERS=$W nohup setsid bash scripts/t50_run.sh "$TAG" "$DM" "$NL" "$DF" "$SEED" "$DEV" "$ST" "$DX" \
  >/dev/null 2>&1 </dev/null &
sleep 3
echo "  $(hostname) $TAG seed$SEED dev$DEV steps=$ST workers=$W procs=$(ps -u "$(id -un)" -o args= --no-headers | grep -c '[t]50_run.sh')"
REMOTE
