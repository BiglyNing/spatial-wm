#!/bin/bash
# Task 50 §4 -- coherence length at every scored checkpoint, A2 protocol EXACTLY.
#
# Uses task46_a2_coherence.py UNCHANGED via its --extra NAME=path hook, so the sweep
# points, fold construction, bootstrap CI and R^2=0 crossing are literally the A2
# instrument and the numbers drop into A2's column. 10 km and 25 km are NOT requested:
# A2 measured them as unreachable at V=9,521 (nearest-fitted floor ~27-58 km).
#
# References: baseline d=64 604 +/- 88 km (A2, 3 seeds); prior_injected 1,007 +/- 57;
# shuffled_coords 633; Task 47 C1 complement 102 km at 8 free dims.
#
# Tables are STAGED to .npy first, because L cannot reach a 60k emb snapshot inside the
# budget and its table has to come out of ckpt_*.pt -- which is bit-identical to what the
# snapshot would have held (verified against t48_d16 seed0: max abs diff 0.0).
set -u
cd /bigtemp/rnx2bc/spatial-wm || exit 1
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate swm
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
STAGE=runs/sep03/t50_tables; mkdir -p "$STAGE" runs/sep03/logs
STEPS=${STEPS:-"30000 50000 60000 90000 120000 150000 180000"}

python - "$STAGE" $STEPS <<'PY'
import sys, json, glob
from pathlib import Path
import numpy as np, torch
stage = Path(sys.argv[1]); steps = [int(x) for x in sys.argv[2:]]
for rd in sorted(glob.glob('runs/t50_*_transformer_seed*')):
    rd = Path(rd); tag = rd.name.replace('_transformer_seed', 's').replace('t50_', '')
    for st in steps:
        out = stage / f'{tag}_{st:06d}.npy'
        if out.exists():
            continue
        emb = rd / 'emb' / f'emb_{st:06d}.npy'
        ck = rd / f'ckpt_{st:06d}.pt'
        if emb.exists():
            np.save(out, np.load(emb))
        elif ck.exists():
            b = torch.load(ck, map_location='cpu', weights_only=False)
            assert int(b['step']) == st, f'{ck} step {b["step"]} != {st}'
            np.save(out, b['model']['embed.weight'].float().numpy())
        else:
            continue
        print(f'staged {out.name}')
PY

EXTRA=""
for f in "$STAGE"/*.npy; do
  [ -e "$f" ] || continue
  n=$(basename "$f" .npy)
  EXTRA="$EXTRA ${n}=$f"
done
if [ -z "$EXTRA" ]; then echo "no staged tables" >&2; exit 1; fi
LOG="runs/sep03/logs/coherence.$(hostname).$$.log"
echo "[$(date '+%F %T')] $(hostname) coherence over:$EXTRA" >> "$LOG"
python -u scripts/task46_a2_coherence.py --extra $EXTRA \
  --out runs/sep03/t50_coherence.json >> "$LOG" 2>&1
echo "[$(date '+%F %T')] coherence EXIT=$?" >> "$LOG"
tail -20 "$LOG"
