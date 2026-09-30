#!/bin/bash
# Task 48 §4 -- coherence length across the width sweep.
#
# Uses task46_a2_coherence.py UNCHANGED, via its --extra NAME=path hook, so the sweep
# points, fold construction, bootstrap CI and R^2=0 crossing are literally the A2
# instrument and the numbers drop into A2's column. §4 asks for "exactly the A2 sweep";
# this is that, not a re-implementation.
#
# The 10 km and 25 km points are NOT requested: A2 measured them as unreachable at
# V=9,521 (nearest-fitted distance floors near 27-58 km), so asking for them would be
# asking for a number that does not exist.
#
# References the result is read against (A2, 3 seeds):
#   baseline (d=64)      604 +/- 88 km
#   prior_injected      1007 +/- 57 km
#   shuffled_coords      633 km
#   Task 47 C1 complement 102 km at 8 free dims
#
# Run AFTER the sweep lands. Every arm contributes its step-60000 snapshot; d=64 has no
# snapshots (§44d) so it is swept from the Stage 0 tables already on disk.
set -u
cd /bigtemp/rnx2bc/spatial-wm || exit 1
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate swm
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

EXTRA=""
for D in 4 8 16 32 48; do
  for S in 0 1 2; do
    RD="runs/t48_d${D}_transformer_seed${S}"
    MAN="$RD/manifest.json"
    SNAP="$RD/emb/emb_060000.npy"
    # §7: an arm counts only if its manifest says complete. A checkpoint on disk is not
    # evidence that the run that wrote it finished (§44b).
    if [ -f "$MAN" ] && grep -q '"complete": true' "$MAN" && [ -f "$SNAP" ]; then
      EXTRA="$EXTRA d${D}s${S}=$SNAP"
    else
      echo "skipping d=$D seed=$S (no complete manifest or no step-60000 snapshot)" >&2
    fi
  done
done

if [ -z "$EXTRA" ]; then echo "no complete arms to sweep" >&2; exit 1; fi
mkdir -p runs/sep02
LOG="runs/sep02/logs/coherence.$(hostname).$$.log"
echo "[$(date '+%F %T')] $(hostname) coherence sweep over:$EXTRA" >> "$LOG"
python -u scripts/task46_a2_coherence.py \
  --extra $EXTRA \
  --out runs/sep02/t48_coherence.json >> "$LOG" 2>&1
echo "[$(date '+%F %T')] coherence EXIT=$?" >> "$LOG"
tail -30 "$LOG"
