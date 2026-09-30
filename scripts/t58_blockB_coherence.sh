#!/bin/bash
# Task 58 Block B -- the coherence sweep at every 30k checkpoint of L240 and S240.
#
# §41's A2 protocol UNCHANGED via `task46_a2_coherence.py --extra NAME=path`, so the sweep
# points, fold construction, city bootstrap, R^2=0 crossing and outside_fit_extent_frac
# are literally A2's and the numbers drop into A2's column beside 604.5 +/- 88.8.
#
# ONE INVOCATION PER (arm, step), each writing its own file: if the session dies, every
# finished point is on disk. Polls so L240's late checkpoints are picked up as they land.
#
# Reported as a DISTANCE, never as a patch count -- see Task 58 d2.
set -u
cd /bigtemp/rnx2bc/spatial-wm || exit 1
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate swm
export OMP_NUM_THREADS=${T:-4} OPENBLAS_NUM_THREADS=${T:-4} MKL_NUM_THREADS=${T:-4}
STAGE=runs/sep10/t58_tables; OUTD=runs/sep10/t58_coherence
mkdir -p "$STAGE" "$OUTD" logs/t58
STEPS="30000 60000 90000 120000 150000 180000 210000 240000"

for round in $(seq 1 60); do
for RUN in t50_L240_transformer_seed0 t50_S240_transformer_seed0; do
  TAG=$(echo "$RUN" | sed 's/_transformer_seed/s/;s/t50_//')
  for ST in $STEPS; do
    N=$(printf '%06d' "$ST")
    OUT="$OUTD/${TAG}_${N}.json"
    [ -f "$OUT" ] && continue
    LOG="logs/t58/coherence_${TAG}_${N}.$(hostname).log"
    [ -f "$LOG.claimed" ] && continue
    TBL="$STAGE/${TAG}_${N}.npy"
    if [ ! -f "$TBL" ]; then
      python - "$RUN" "$ST" "$TBL" <<'PY' || continue
import sys, numpy as np, torch
from pathlib import Path
run, st, out = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])
rd = Path('runs')/run
emb = rd/'emb'/f'emb_{st:06d}.npy'; ck = rd/f'ckpt_{st:06d}.pt'
if emb.exists():
    np.save(out, np.load(emb))
elif ck.exists():
    b = torch.load(ck, map_location='cpu', weights_only=False)
    assert int(b['step']) == st, f'{ck} step {b["step"]} != {st}'
    np.save(out, b['model']['embed.weight'].float().numpy())
else:
    raise SystemExit(1)
print('staged', out.name)
PY
    fi
    [ -f "$TBL" ] || continue
    date "+%F %T" > "$LOG.claimed"
    echo "[$(date '+%F %T')] $(hostname) coherence $TAG @ $ST" >> "$LOG"
    python -u scripts/task46_a2_coherence.py --extra "${TAG}_${N}=$TBL" \
        --out "$OUT" >> "$LOG" 2>&1
    echo "[$(date '+%F %T')] EXIT=$?" >> "$LOG"
    rm -f "$LOG.claimed"
  done
done
  n=$(ls runs/sep10/t58_coherence/*.json 2>/dev/null | wc -l)
  echo "[$(date '+%F %T')] coherence cells done: $n/16" >> logs/t58/coherence_watch.log
  [ "$n" -ge 16 ] && break
  sleep 600
done
