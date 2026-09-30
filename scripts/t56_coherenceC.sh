#!/bin/bash
# Task 56 Block C -- coherence length AND local patch scale for the 72k arms.
#
# One instrument gives both: §41's A2 protocol produces the R^2-vs-nearest-fitted-city
# curve, and §50k reads its R^2=0 crossing as the patch scale (L60 260 km [209-316];
# 128x6 baseline at 60k 332 km [279-408]). `task46_a2_coherence.py` is used UNCHANGED via
# its --extra NAME=path hook so the sweep points, fold construction, bootstrap CI and
# crossing are literally A2's and the numbers drop into A2's column.
#
# Staged into a Task 56 directory rather than reusing runs/sep03/t50_tables, and by
# EXPLICIT run name rather than a runs/t50_* glob: L240 and S240 are training in that
# namespace and must not be scored (the brief says so).
set -u
cd /bigtemp/rnx2bc/spatial-wm || exit 1
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate swm
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
STAGE=runs/sep08/t56_tables; mkdir -p "$STAGE" logs/t56
STEPS=${STEPS:-"30000 60000 72000"}

python - "$STAGE" $STEPS <<'PY'
import sys, json
from pathlib import Path
import numpy as np, torch
stage = Path(sys.argv[1]); steps = [int(x) for x in sys.argv[2:]]
for name in ('t50_L72_transformer_seed0', 't50_S72_transformer_seed0'):
    rd = Path('runs')/name
    tag = name.replace('_transformer_seed', 's').replace('t50_', '')
    for st in steps:
        out = stage / f'{tag}_{st:06d}.npy'
        if out.exists():
            continue
        emb = rd/'emb'/f'emb_{st:06d}.npy'; ck = rd/f'ckpt_{st:06d}.pt'
        if emb.exists():
            np.save(out, np.load(emb))
        elif ck.exists():
            b = torch.load(ck, map_location='cpu', weights_only=False)
            assert int(b['step']) == st, f'{ck} step {b["step"]} != {st}'
            np.save(out, b['model']['embed.weight'].float().numpy())
        else:
            print(f'  no table for {tag} @ {st}'); continue
        print(f'staged {out.name}')
PY

EXTRA=""
for f in "$STAGE"/*.npy; do
  [ -e "$f" ] || continue
  n=$(basename "$f" .npy); EXTRA="$EXTRA ${n}=$f"
done
[ -z "$EXTRA" ] && { echo "no staged tables" >&2; exit 1; }
LOG="logs/t56/coherenceC.$(hostname).$$.log"
echo "[$(date '+%F %T')] $(hostname) coherence over:$EXTRA" >> "$LOG"
python -u scripts/task46_a2_coherence.py --extra $EXTRA \
  --out runs/sep08/t56_coherenceC.json >> "$LOG" 2>&1
echo "[$(date '+%F %T')] coherence EXIT=$?" >> "$LOG"
tail -5 "$LOG"
