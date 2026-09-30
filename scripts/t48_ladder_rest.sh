#!/bin/bash
# Task 48 Stage 0, remainder: everything in the per-width ladder that is NOT the T1 gate.
#
# Runs on the 20-CORE hosts. §3 bars them from TRAINING -- a 48% generation stall costs an
# hour a run -- but they are perfectly good for CPU probe work, and using them keeps the
# 40-core hosts entirely for the sweep.
#
# Dependency order, which is why this is not one flat list:
#   T3_charts, ck_untrained   -- no dependency, run now
#   T2_hi/mid/lo              -- need that width's sigma calibration (bisection on the
#                                four_fit_one diagonal), so --calibrate runs first
#   T6_random                 -- needs THAT WIDTH's trained table for its row norms, so
#                                it cannot run until the sweep lands. Deferred; the
#                                per-width build_table refuses to substitute another
#                                width's norms.
set -u
cd /bigtemp/rnx2bc/spatial-wm || exit 1
D=$1
OUT="runs/sep02/t48_ladder_d${D}"
mkdir -p "$OUT" runs/sep02/logs

# 1. sigma calibration for this width (T2 targets a four_fit_one diagonal of .9/.5/.1)
if [ ! -f "$OUT/_sigmas.json" ]; then
  source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate swm
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
  LOG="runs/sep02/logs/sigma_d${D}.$(hostname).$$.log"
  echo "[$(date '+%F %T')] $(hostname) sigma calibration d=$D" >> "$LOG"
  python -u scripts/task45_stage0.py --d "$D" --calibrate --out-dir "$OUT" >> "$LOG" 2>&1
  echo "[$(date '+%F %T')] sigma d=$D EXIT=$?" >> "$LOG"
fi

# 2. the tables that do not need a trained checkpoint
for T in T3_charts ck_untrained T2_hi T2_mid T2_lo; do
  if [ -f "$OUT/$T.json" ]; then continue; fi
  bash scripts/t48_ladder_job.sh "$D" "$T" "$OUT" "rest_d${D}_${T}" &
done
wait
echo "[$(date '+%F %T')] $(hostname) ladder remainder d=$D DONE (T6 deferred)"
