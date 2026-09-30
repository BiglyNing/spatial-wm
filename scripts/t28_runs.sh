#!/bin/bash
# §28e/§28f — the first valid training runs at the selected operating point.
#
# CONFIGURATION: `big` — d_embed 64, d_model 256, 8 layers, 8 heads, d_ff 1024.
# This is not a free choice. §10z records that every representational result in §6–§12
# was measured on the *baseline* config, that the baseline is the weakest of the eight
# runs on its grid, and that "the embedding null, the depth curves, the transfer matrix
# and the behavioural reconstruction all require rerunning on `big` before any of them
# is defensible in a paper". §13 carries the same statement as a standing correction:
# all probe and reconstruction results are provisional pending that rerun. Running the
# depth curve on the baseline again would reproduce a provisional number on a new
# corpus and settle nothing.
#
# At V=9,521 that config is 6,945,089 parameters (the embedding table grows 133,888 ->
# 609,344 against §10z's 6,469,633 at V=2,092).
#
# Order is fixed and deliberate (and is the order the task asked for):
#   1. the pair-MLP null      -- §11's like-for-like requirement: the null must be in
#                                hand *before* the transformer's numbers are read.
#   2. the transformer x3     -- three seeds, the standard protocol.
#   3. the depth curve        -- the pre-registered prediction of §26h, run first among
#                                the analyses because it is the one recorded in advance.
#
# SEQUENTIAL. At `big` the GPU consumes 503 examples/s against generation's 1,628/s, so
# unlike the baseline config there IS slack (3.2x) and two seeds could in principle run
# concurrently. They are not, because the under-load contention between workers and
# trainers on 20 cores is real and unquantified at this config, and a starved run is
# worse than a slow one. See §28d-ii.
set -u
cd /bigtemp/rnx2bc/spatial-wm || exit 1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate swm

RUN=${RUN:-t28}
STEPS=${STEPS:-60000}
WORKERS=${WORKERS:-20}
CACHE=${CACHE:-/tmp/rnx2bc_swm/wet_50m.sqlite}
DEV=${DEV:-0}

# `big`, per §10z
ARCH_ARGS="--d-embed 64 --d-model 256 --layers 8 --heads 8 --d-ff 1024"

say() { echo "[$(date '+%F %T')] $*"; }

say "config: big (d_embed 64, 256x8, 6,945,089 params @ V=9,521), ${STEPS} steps"

say "=== 1/3  pair-MLP null ==="
CUDA_VISIBLE_DEVICES=$DEV python -u scripts/train_fresh.py \
  --run "$RUN" --arch pairmlp --seed 0 --steps "$STEPS" --workers "$WORKERS" \
  --eval-every 5000 --wet-cache "$CACHE" $ARCH_ARGS \
  > "logs/${RUN}_pairmlp_seed0.log" 2>&1 \
  || { say "ABORT: pair-MLP null failed"; exit 1; }
say "pair-MLP null done"

for SEED in 0 1 2; do
  say "=== 2/3  transformer seed ${SEED} ==="
  CUDA_VISIBLE_DEVICES=$DEV python -u scripts/train_fresh.py \
    --run "$RUN" --arch transformer --seed "$SEED" --steps "$STEPS" \
    --workers "$WORKERS" --eval-every 5000 --wet-cache "$CACHE" $ARCH_ARGS \
    > "logs/${RUN}_transformer_seed${SEED}.log" 2>&1 \
    || { say "ABORT: transformer seed ${SEED} failed"; exit 1; }
  say "transformer seed ${SEED} done"
done

say "=== 3/3  depth curve (the §26h pre-registered prediction) ==="
CUDA_VISIBLE_DEVICES=$DEV python -u scripts/probe_residual.py \
  --tag "${RUN}_seenwin" --seed 0 \
  --run-dir "runs/${RUN}_transformer_seed0" \
  --pairmlp-dir "runs/${RUN}_pairmlp_seed0" \
  > "logs/${RUN}_depthcurve.log" 2>&1 \
  || say "WARNING: depth curve failed -- runs are complete, analysis is not"
say "ALL DONE"
