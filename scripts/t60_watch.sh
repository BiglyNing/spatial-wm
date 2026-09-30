#!/bin/bash
# Task 60 -- the detached tail of the pipeline.
#
# The two T6 arms finish ~4-5 h after launch, which is long after the dispatching
# session has exited. §45b's failure is exactly this: a gate that passes once the parent
# is gone, so the gated stage never fires and nothing notices. This watcher IS the fix,
# and `stage_check.py` registers every stage below so that "gate passed, stage never ran"
# stays visible even if the watcher itself dies.
#
#   setsid nohup bash scripts/t60_watch.sh > logs/t60/watch.log 2>&1 < /dev/null &
set -u
cd /bigtemp/rnx2bc/spatial-wm || exit 1
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate swm
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6
PY=/u/rnx2bc/.conda/envs/swm/bin/python
say () { echo "[$(date '+%F %T')] $*"; }

say "watcher up, pid $$ on $(hostname)"

# ---- 1. wait for both T6 arms ---------------------------------------------------
for ARM in frozen perm; do
  CK="runs/t60_T6${ARM}_transformer_seed0/ckpt_final.pt"
  while [ ! -f "$CK" ]; do sleep 120; done
  say "T6-$ARM checkpoint landed: $(stat -c %y "$CK")"
done

# ---- 2. collect + probe both, through the Block A path ---------------------------
for S in T6frozen_trained T6perm_trained; do
  if [ ! -f "runs/sep13/t60_acts/${S}.npz" ]; then
    say "collecting $S"
    scripts/gpurun $PY -u scripts/t60_collect.py --subject "$S" --device cuda \
      >> logs/t60/collect_${S}.log 2>&1 || say "COLLECT FAILED $S"
  fi
done
for S in T6frozen_trained T6perm_trained; do
  if ! grep -q COMPLETE "logs/t60/probe_${S}.log" 2>/dev/null; then
    say "probing $S"
    $PY -u scripts/t60_probe.py --subject "$S" > "logs/t60/probe_${S}.log" 2>&1 \
      || say "PROBE FAILED $S"
  fi
done

# ---- 3. the §13 gradient assertion, then the report (which decides the gate) ------
$PY -u scripts/t60_gradcheck.py >> logs/t60/gradcheck.log 2>&1
$PY -u scripts/t60_report.py    >> logs/t60/report.log 2>&1
DEC=$($PY -c "import json;print(json.load(open('runs/sep13/t60_report.json'))['gate']['decision'])")
say "GATE DECISION: $DEC"

# ---- 4. Block D, ONLY if the gate fired ------------------------------------------
if [ "$DEC" = "FIRE Block D" ]; then
  # L4 is the site the brief names. L1 is added because 56f/56g found the curve PEAKS
  # at L1-L2 and the calibration ladder separates at L1 while being collapsed at L4 --
  # so the intervention is run where the instrument discriminates as well as where the
  # brief pointed, and both are reported.
  for SITE in 4 1; do
    for S in model_seed0 model_seed1 model_seed2; do
      say "Block D L$SITE $S"
      scripts/gpurun $PY -u scripts/t60_blockD.py --subject "$S" --site "$SITE" \
        --windows 60 --cities-per-window 20 >> "logs/t60/blockD_L${SITE}_${S}.log" 2>&1 \
        || say "BLOCK D FAILED L$SITE $S"
    done
  done
  $PY -u scripts/t60_report.py >> logs/t60/report.log 2>&1
  say "Block D complete, report regenerated"
else
  say "Block D NOT run -- gate said: $DEC"
fi

$PY -u scripts/stage_check.py >> logs/t60/stagecheck.log 2>&1
say "watcher done"
