#!/usr/bin/env python3
"""
Task 65 §0 -- launch assertions for the four Block C arms, before walking away.

  * table at every snapshot so far == its SOURCE checkpoint to float32 precision
    (bound PIN_TOL = 1e-06 plus a non-accumulation test, the §60·2 standard -- the pin's
    64x64 rotation round-trip leaves a few ULPs, so bitwise equality is reported, not
    required)
  * grad_norm (history field; `grad_norm_mean` does not exist in this schema) at step 100
    non-zero, and body gradients non-zero at every diag step so far
  * config-diff guard status, read from the arm's own log

    python3 scripts/t65_launchcheck.py
"""
from __future__ import annotations

import glob, json, re, sys
from pathlib import Path

import numpy as np

ROOT = Path('/bigtemp/rnx2bc/spatial-wm')
RUNS = ROOT / 'runs'
PIN_TOL = 1e-06
ARMS = {  # run -> (source table loader description, loader)
    't65_frozenown_transformer_seed1': ('t39_d64_transformer_seed1/ckpt_final.pt', 'ckpt'),
    't65_frozenown_transformer_seed2': ('t39_d64_transformer_seed2/ckpt_final.pt', 'ckpt'),
    't65_transplant_transformer_seed1': ('t39_d64_pairmlp_seed0/embedding_table.npy', 'npy'),
    't65_transplant_transformer_seed2': ('t39_d64_pairmlp_seed0/embedding_table.npy', 'npy'),
}


def source(rel: str, kind: str) -> np.ndarray:
    if kind == 'npy':
        return np.load(RUNS / rel).astype(np.float32)
    import torch
    ck = torch.load(RUNS / rel, map_location='cpu', weights_only=False)
    assert int(ck['step']) == 60000, rel
    return ck['model']['embed.weight'].float().numpy()


def main() -> int:
    out = {}
    for run, (rel, kind) in ARMS.items():
        rd = RUNS / run
        src = source(rel, kind)
        snaps = sorted((rd / 'emb').glob('emb_*.npy'))
        per = []
        for s in snaps:
            A = np.load(s)
            per.append({'step': int(s.stem.split('_')[1]),
                        'max_abs_diff_vs_source': float(np.abs(A.astype(np.float64)
                                                               - src.astype(np.float64)).max()),
                        'bitwise_equal_source': bool(np.array_equal(A, src)),
                        'mtime': s.stat().st_mtime})
        tail = [p['max_abs_diff_vs_source'] for p in per]
        cell = {'source': rel, 'n_snapshots': len(per), 'snapshots': per,
                'frozen_to_f32_precision': bool(per) and max(tail) <= PIN_TOL,
                'residual_not_accumulating': len(tail) < 3 or tail[-1] <= max(tail[:-1]) * 1.5 + 1e-12}
        hp = rd / 'history.json'
        if hp.exists():
            h = json.loads(hp.read_text())
            rows = h if isinstance(h, list) else h.get('history', h)
            at100 = [r for r in rows if r.get('step') == 100]
            cell['grad_norm_at_step100'] = at100[0]['grad_norm'] if at100 else None
            g = [r for r in rows if r.get('grad_norm_body') is not None]
            cell['diag'] = [{'step': r['step'], 'grad_norm_embed': r['grad_norm_embed'],
                             'grad_norm_body': r['grad_norm_body']} for r in g]
            cell['body_grad_nonzero'] = bool(g) and all(r['grad_norm_body'] > 0 for r in g)
            cell['last_step'] = rows[-1]['step']
            cell['train_loss_last'] = rows[-1]['train_loss']
        else:
            cell['grad_norm_at_step100'] = None
            cell['note'] = 'history.json not yet written (first flush at diag step 1,000)'
        logs = glob.glob(str(ROOT / 'logs/t65' / f"{run.replace('_transformer_seed', '_seed')}.*.log"))
        guard = None
        for lf in logs:
            m = re.search(r'--- (\d+) real entries, (\d+) schema', Path(lf).read_text())
            if m:
                guard = {'log': Path(lf).name, 'real_entries': int(m.group(1)),
                         'allowed': 2, 'pass': int(m.group(1)) <= 2}
        cell['config_diff_guard'] = guard
        out[run] = cell
        print(f"{run}: snaps={len(per)} frozen_f32={cell['frozen_to_f32_precision']} "
              f"max|diff vs source|={max(tail) if tail else None} "
              f"bitwise@0={per[0]['bitwise_equal_source'] if per else None} "
              f"grad@100={cell.get('grad_norm_at_step100')} body_nonzero={cell.get('body_grad_nonzero')} "
              f"guard={guard and (guard['real_entries'], guard['pass'])}")
    p = RUNS / 'sep29' / 't65_launchcheck.json'
    p.write_text(json.dumps(out, indent=2))
    print('->', p)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
