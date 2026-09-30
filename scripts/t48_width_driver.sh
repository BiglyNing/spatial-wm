#!/bin/bash
# Task 48: run all three seeds of ONE width, sequentially, on ONE host.
#   usage: t48_width_driver.sh <d_embed> [gpurun]
#
# §3: "Put all three seeds of a given width on the SAME host where possible, so
# within-width seed variance is not confounded with host." That is why this driver is
# per-width rather than per-seed -- the seed sd is the quantity P1 is judged against, and
# a seed sd that is partly a host effect cannot do that job.
#
# Sequential, not concurrent: §28d measured that fresh-per-batch cannot feed two trainers
# on a 40-core host (~40 logical cores per run for sub-2% stall), and §3 forbids the 48%
# stall that oversubscription produces.
#
# Pass "gpurun" as $2 on gpusrv11, where the dead card at PCI b1:00.0 must be masked
# (§44a). Everywhere else the GPUs enumerate normally.
set -u
cd /bigtemp/rnx2bc/spatial-wm || exit 1
D=$1
USE_GPURUN=${2:-}
HOST=$(hostname)
DRIVERLOG="logs/t48/driver_d${D}.${HOST}.$$.log"
mkdir -p logs/t48
echo "[$(date '+%F %T')] $HOST driver d=$D seeds 0,1,2 sequential gpurun='${USE_GPURUN}'" >> "$DRIVERLOG"

for SEED in 0 1 2; do
  RUNDIR="runs/t48_d${D}_transformer_seed${SEED}"
  # Idempotent: a completed arm is never rerun. `complete` in the manifest is the ONLY
  # thing that counts as done (§7, §44b) -- not the presence of a checkpoint, not an
  # EXIT=0 in a log.
  if [ -f "$RUNDIR/manifest.json" ] && grep -q '"complete": true' "$RUNDIR/manifest.json" 2>/dev/null; then
    echo "[$(date '+%F %T')] d=$D seed=$SEED already complete, skipping" >> "$DRIVERLOG"
    continue
  fi
  echo "[$(date '+%F %T')] d=$D seed=$SEED START" >> "$DRIVERLOG"
  if [ -n "$USE_GPURUN" ]; then
    scripts/gpurun bash scripts/t48_run.sh "$D" "$SEED" 0
  else
    bash scripts/t48_run.sh "$D" "$SEED" 0
  fi
  echo "[$(date '+%F %T')] d=$D seed=$SEED END rc=$?" >> "$DRIVERLOG"
done
echo "[$(date '+%F %T')] $HOST driver d=$D DONE" >> "$DRIVERLOG"
