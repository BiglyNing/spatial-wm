#!/bin/bash
# Fire every NLPIN-b-dependent unit the moment Block A lands, so no wall-clock is lost to
# a human noticing. Polls for ckpt_final.pt on all three seeds; runs the seed-0 units as
# soon as seed 0 is there, and the 3-seed table scorer when all three are.
set -u
cd /bigtemp/rnx2bc/spatial-wm || exit 1
source "$(conda info --base)/etc/profile.d/conda.sh"; conda activate swm
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
LOG=logs/t57/waitA.$(hostname).log
say () { echo "[$(date '+%F %T')] $*" >> "$LOG"; }
say "watcher up, pid $$"
S0=runs/t57_NLPINb_transformer_seed0/ckpt_final.pt
DONE0=0; DONEALL=0
for i in $(seq 1 2000); do
  if [ $DONE0 -eq 0 ] && [ -f "$S0" ]; then
    say "seed0 landed -- staging table, then c1/c3/D"
    mkdir -p runs/sep09/t57_tables_nlpinb
    python - <<'PY' >> "$LOG" 2>&1
from pathlib import Path
import numpy as np, torch
for s in (0,1,2):
    ck = Path(f'runs/t57_NLPINb_transformer_seed{s}/ckpt_final.pt')
    if not ck.exists(): continue
    out = Path(f'runs/sep09/t57_tables_nlpinb/NLPINb_s{s}_060000.npy')
    if out.exists(): continue
    b = torch.load(ck, map_location='cpu', weights_only=False)
    assert int(b['step']) == 60000, f"{ck} step {b['step']} != 60000"
    np.save(out, b['model']['embed.weight'].float().numpy())
    print('staged', out.name)
PY
    # c3 = Block B bearing on NLPIN-b (gradient cache + all four protocols)
    for sd in 0 1 2; do
      [ -f "runs/t57_NLPINb_transformer_seed${sd}/ckpt_final.pt" ] || continue
      python -u scripts/t57_blockB.py --subjects nlpin_b_seed${sd} --stage both \
        --device cpu --readers ridge1e3 linear krr_rbf mlp_reg \
        --out runs/sep09/t57_blockB/cells_nlpin_b_seed${sd}.jsonl >> "$LOG" 2>&1
    done
    # c1 = gradient fraction against the local tangent space (reuses those gradients)
    python -u scripts/t57_blockC.py c1 >> "$LOG" 2>&1
    # Block D on the NLPIN-b table
    python -u scripts/t57_blockD.py --tables NLPINb_seed0 --readers all \
      --out runs/sep09/t57_blockD/cells_NLPINb_seed0.jsonl >> "$LOG" 2>&1
    # c2 = the invented city on the curved frame
    python -u scripts/t57_blockC.py c2 --n-windows 10 --seed 0 --device cpu \
      --subjects nlpin_b_seed0 transformer_seed0 >> "$LOG" 2>&1
    # c4's behavioural half -- the §49/§54 set, via the instrument that produced §49.
    # `t54_reportE.py` takes NO arguments and always rebuilds from every subject under
    # runs/sep05/t53_e (§52k: it silently ignored --out and overwrote Task 54's artifact).
    # So it is run bare and its output is COPIED to a Task 57 path with provenance, which
    # is what Task 56 did for the same reason.
    for sd in 0 1 2; do
      [ -f "runs/t57_NLPINb_transformer_seed${sd}/ckpt_final.pt" ] || continue
      python -u scripts/t53_blockE.py --subject nlpin_b_seed${sd} >> "$LOG" 2>&1
    done
    python -u scripts/t54_reportE.py >> "$LOG" 2>&1
    python - <<'PY' >> "$LOG" 2>&1
import json, time, os, shutil
from pathlib import Path
src = Path('runs/sep06/t54_E.json')
if src.exists():
    d = json.loads(src.read_text())
    d['_t57_provenance'] = {
        'copied_from': str(src), 'copied_at': time.strftime('%F %T'),
        'note': ('t54_reportE.py accepts no arguments and rebuilds from every subject '
                 'under runs/sep05/t53_e; this frozen copy is what §53 cites so a later '
                 't54 re-run cannot silently change it (§52k).'),
        'host': os.uname().nodename}
    out = Path('runs/sep09/t57_c4_behavioural.json')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(d, indent=2, default=float))
    print('froze', out)
else:
    print('t54_E.json absent -- behavioural set not produced')
PY
    DONE0=1; say "seed0 units complete"
  fi
  if [ $DONEALL -eq 0 ] && [ -f runs/t57_NLPINb_transformer_seed1/ckpt_final.pt ] \
     && [ -f runs/t57_NLPINb_transformer_seed2/ckpt_final.pt ]; then
    say "all three seeds landed -- c4 table scorer"
    python -u scripts/t57_nlpinb_post.py >> "$LOG" 2>&1
    DONEALL=1
  fi
  [ $DONE0 -eq 1 ] && [ $DONEALL -eq 1 ] && break
  sleep 120
done
say "watcher done (DONE0=$DONE0 DONEALL=$DONEALL)"
