#!/bin/bash
# Task 56 -- wait for the NLPIN arms to finish, then run Block F. Detached, so Block F
# happens whether or not the launching session is still alive. Success is judged from the
# ARTIFACT (a complete manifest), never from a log line or a process table.
set -u
cd /bigtemp/rnx2bc/spatial-wm || exit 1
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate swm
LOG=logs/t56/waitF.$(hostname).$$.log
mkdir -p logs/t56 runs/sep08
echo "[$(date '+%F %T')] waiting for NLPIN manifests" >> "$LOG"
DEADLINE=$(( $(date +%s) + 14*3600 ))
while :; do
  N=0
  for s in 0 1 2; do
    M="runs/t56_NLPINa_transformer_seed${s}/manifest.json"
    [ -f "$M" ] && python - "$M" <<'PY' && N=$((N+1))
import json,sys
d=json.load(open(sys.argv[1]))
sys.exit(0 if d.get("complete") and d.get("exit_code")==0 else 1)
PY
  done
  echo "[$(date '+%F %T')] complete manifests: $N/3" >> "$LOG"
  [ "$N" -ge 3 ] && break
  [ "$(date +%s)" -gt "$DEADLINE" ] && { echo "[$(date '+%F %T')] DEADLINE, proceeding with $N" >> "$LOG"; break; }
  sleep 300
done
SUBJ=""
for s in 0 1 2; do
  [ -f "runs/t56_NLPINa_transformer_seed${s}/ckpt_final.pt" ] && SUBJ="$SUBJ nlpin_a_seed${s}"
done
echo "[$(date '+%F %T')] running Block F on:$SUBJ pinned_seed0 transformer_seed0" >> "$LOG"
export OMP_NUM_THREADS=4
CUDA_VISIBLE_DEVICES=${DEV:-0} python -u scripts/t56_blockF.py \
  --subjects $SUBJ pinned_seed0 transformer_seed0 \
  --windows 200 --targets 32 \
  --out runs/sep08/t56_blockF_nlpin.json >> "$LOG" 2>&1
echo "[$(date '+%F %T')] blockF EXIT=$?" >> "$LOG"

# Registration + patch scale for the NLPIN tables, from the table alone.
STAGE=runs/sep08/t56_tables_nlpin; mkdir -p "$STAGE"
python - "$STAGE" <<'PY' >> "$LOG" 2>&1
import sys; from pathlib import Path
import numpy as np, torch
stage=Path(sys.argv[1])
for s in (0,1,2):
    ck=Path(f'runs/t56_NLPINa_transformer_seed{s}/ckpt_final.pt')
    if not ck.exists(): continue
    b=torch.load(ck,map_location='cpu',weights_only=False)
    out=stage/f'NLPINa_s{s}_{int(b["step"]):06d}.npy'
    if not out.exists():
        np.save(out,b['model']['embed.weight'].float().numpy()); print('staged',out.name)
PY
EXTRA=""
for f in "$STAGE"/*.npy; do [ -e "$f" ] || continue; n=$(basename "$f" .npy); EXTRA="$EXTRA ${n}=$f"; done
if [ -n "$EXTRA" ]; then
  python -u scripts/task46_a2_coherence.py --extra $EXTRA \
    --out runs/sep08/t56_coherenceF.json >> "$LOG" 2>&1
  echo "[$(date '+%F %T')] coherenceF EXIT=$?" >> "$LOG"
fi
tail -30 "$LOG"
