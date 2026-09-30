#!/bin/bash
# Task 54 remote launcher.  t54_launch.sh <host> <dev> <logname> <cmd...>
# setsid so the job outlives the ssh AND the local session (§0 of the brief).
set -u
H=$1; DEV=$2; NAME=$3; shift 3
timeout 90 ssh -o BatchMode=yes -o ConnectTimeout=10 "$H" \
  "DEV=$DEV NAME=$NAME CMD=$(printf '%q' "$*") bash -s" <<'REMOTE'
cd /bigtemp/rnx2bc/spatial-wm || exit 1
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate swm
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
bash .scratch/prep_host.sh >/dev/null 2>&1
mkdir -p logs/t54
LOG="logs/t54/${NAME}.$(hostname).$$.log"
echo "[$(date '+%F %T')] $(hostname) pid=$$ dev=$DEV :: $CMD" >> "$LOG"
# `bash -c` re-reads the system bashrc on these hosts and that resets PATH, so the
# conda env is re-entered INSIDE the detached shell rather than relied on from here.
# NO `exec` before $CMD: exec replaces the shell with the first command, so a chained
# `a && b` silently loses b -- which is exactly how Block B's b2 pass went missing on the
# first launch (b1 ran, printed DONE, and the shell was already gone).
CUDA_VISIBLE_DEVICES=$DEV nohup setsid bash -c \
  'source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate swm; cd /bigtemp/rnx2bc/spatial-wm; '"$CMD" >> "$LOG" 2>&1 </dev/null &
sleep 3
echo "  $(hostname) $NAME dev=$DEV log=$LOG pids=$(pgrep -u "$(id -un)" -f t54_ | tr '\n' ' ')"
REMOTE
