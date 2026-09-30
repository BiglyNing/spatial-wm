#!/usr/bin/env python3
"""
Task 64 Block C1 -- scoring IDENTICAL-INIT TWINS: window history or leftover init?

Task 62 A3's twins ended 60k steps apart at Euclidean 0.2461 -- but they STARTED at
0.2266 from independent random init and moved only 0.0195 over the whole run. This arm
starts them BITWISE IDENTICAL, so any separation is produced by training on different
windows, with initialization removed.

  twins stay ~0      -> A3's residual was leftover init. A3's verdict WITHDRAWN; the
                        result becomes "gradient descent leaves unconstrained dimensions
                        at their initial values".
  twins drift ~0.25  -> the separation IS window history. A3's mechanism supported.
  in between         -> the fraction of A3's residual reproduced from identical rows.

Reports paired-row distance, cosine, and the unrelated-pair FLOOR at 0/15k/30k/60k beside
the same control ladder (10/50/200/600 km) as A3, plus THE STEP AT WHICH TWIN ROWS FIRST
DIFFER -- which no A3 number can give, because A3's never coincided.

  python3 scripts/t64_twinscore.py
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path

import numpy as np

ROOT = Path('/bigtemp/rnx2bc/spatial-wm'); sys.path.insert(0, str(ROOT/'src'))
import torch                                                            # noqa: E402

RUNS = ROOT/'runs'
MANIFEST = RUNS/'sep15'/'t62_dup'/'dup_manifest.json'
RUNDIR = RUNS/'t64_twininit_transformer_seed0'
A3_DIR = RUNS/'t62_dup_transformer_seed0'
OUT = RUNS/'sep25'

A3_REF = {'step0': 0.2266, 'step60k': 0.2461}
# A3's own twin/floor ratio, from runs/sep25/t64_twinscore_A3_reference.json (§60·8).
# This is the number TWIN-INIT has to be compared against, not the absolute 0.2461.
A3_OVER_FLOOR = {'0': 1.012, '15000': 0.478, '30000': 0.421, '60000': 0.410}
A3_TENKM_OVER_FLOOR = {'0': 1.016, '15000': 0.495, '30000': 0.431, '60000': 0.415}


def pair_stats(E, pairs):
    a = np.array([p[0] for p in pairs]); b = np.array([p[1] for p in pairs])
    Ea, Eb = E[a], E[b]
    cos = ((Ea*Eb).sum(1) /
           (np.linalg.norm(Ea, axis=1)*np.linalg.norm(Eb, axis=1) + 1e-12))
    euc = np.linalg.norm(Ea-Eb, axis=1)
    scale = 0.5*(np.linalg.norm(Ea, axis=1)+np.linalg.norm(Eb, axis=1))
    return {'n': len(pairs),
            'cosine_mean': float(cos.mean()), 'cosine_median': float(np.median(cos)),
            'euclidean_mean': float(euc.mean()),
            'euclidean_median': float(np.median(euc)),
            'euclidean_sd': float(euc.std()),
            'euclidean_over_rownorm_mean': float((euc/np.maximum(scale, 1e-12)).mean())}


def load_table(run_dir: Path, step: int):
    snap = run_dir/'emb'/f'emb_{step:06d}.npy'
    if snap.exists():
        return np.load(snap).astype(np.float64)
    ck = run_dir/(f'ckpt_{step:06d}.pt' if step else 'ckpt_final.pt')
    if not ck.exists():
        return None
    obj = torch.load(ck, map_location='cpu', weights_only=False)
    return obj['model']['embed.weight'].numpy().astype(np.float64)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--steps', type=int, nargs='+', default=[0, 15000, 30000, 60000])
    ap.add_argument('--run-dir', default=str(RUNDIR))
    a = ap.parse_args(argv)
    run_dir = Path(a.run_dir)

    man = json.loads(MANIFEST.read_text())
    twin_pairs = [tuple(int(x) for x in p) for p in man['duplicate_pairs']]
    controls = man['control_bands']

    # unrelated-pair floor: matched-appearance, non-co-occurring pairs. Reuse A3's own
    # floor construction by sampling unrelated real cities at random among the originals.
    rng = np.random.default_rng(909)
    V0 = man['V_before']
    firsts = np.array([p[0] for p in twin_pairs])
    partners = rng.choice(V0, size=len(firsts), replace=False)
    floor_pairs = [(int(x), int(y)) for x, y in zip(firsts, partners) if int(x) != int(y)]

    res = {'task': 64, 'block': 'C1', 'run': run_dir.name,
           'trained_on': 'fresh draws from the 8,704 DUP training centres',
           'evaluated_on': 'the embedding table itself (no exam needed)',
           'n_twin_pairs': len(twin_pairs),
           'construction': 'each twin initialized to its parent row, bitwise identical '
                           'at step 0; everything else is A3 exactly',
           'a3_reference': A3_REF, 'steps': {}}

    for st in a.steps:
        E = load_table(run_dir, st)
        if E is None:
            print(f'  step {st}: absent, skipping'); continue
        cell = {'twins': pair_stats(E, twin_pairs),
                'unrelated_floor': pair_stats(E, floor_pairs),
                'controls': {b: pair_stats(E, [tuple(int(x) for x in q)
                                               for q in c['pairs']])
                             for b, c in controls.items()},
                'row_norm_mean': float(np.linalg.norm(E, axis=1).mean())}
        t, f = cell['twins'], cell['unrelated_floor']
        cell['twin_minus_floor'] = t['euclidean_mean'] - f['euclidean_mean']
        cell['fraction_of_a3_residual'] = t['euclidean_mean']/A3_REF['step60k']
        # FLOOR-RELATIVE, the scale-free statistic. Absolute twin distance is not
        # interpretable on its own: over 60k steps the unrelated floor itself travels
        # 0.2239 -> 0.6008 in A3, so the whole table expands (§60·8). Every branch of
        # C1's pre-registration is therefore reported on BOTH scales.
        fl = f['euclidean_mean']
        cell['twin_over_floor'] = t['euclidean_mean']/fl if fl else None
        cell['controls_over_floor'] = {
            b: (v['euclidean_mean']/fl if fl else None)
            for b, v in cell['controls'].items()}
        cell['a3_reference_twin_over_floor'] = A3_OVER_FLOOR.get(str(st))
        res['steps'][str(st)] = cell
        print(f"step {st:6d}: twin euc {t['euclidean_mean']:.4f} "
              f"| floor {f['euclidean_mean']:.4f} | 10km "
              f"{cell['controls']['10km']['euclidean_mean']:.4f} "
              f"|| twin/floor {cell['twin_over_floor']:.3f} "
              f"(A3 {cell['a3_reference_twin_over_floor']}) "
              f"| 10km/floor {cell['controls_over_floor']['10km']:.3f}", flush=True)

    # ---- the step at which twin rows FIRST differ ----
    first_diff = None
    snaps = sorted((run_dir/'emb').glob('emb_*.npy'))
    for s in snaps:
        E = np.load(s).astype(np.float32)
        a_ = np.array([p[0] for p in twin_pairs]); b_ = np.array([p[1] for p in twin_pairs])
        d = float(np.abs(E[a_]-E[b_]).max())
        step = int(s.stem.split('_')[1])
        if d > 0 and first_diff is None:
            first_diff = {'step': step, 'max_abs_row_diff': d}
        if step == 0:
            res['step0_bitwise_identical'] = bool(d == 0.0)
            res['step0_max_abs_row_diff'] = d
    res['twins_first_differ_at'] = first_diff
    res['snapshots_checked'] = [int(s.stem.split('_')[1]) for s in snaps]

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/'t64_twinscore.json').write_text(json.dumps(res, indent=2, default=float))
    print(f"\nstep-0 bitwise identical: {res.get('step0_bitwise_identical')}")
    print(f"twins first differ at: {first_diff}")
    print(f"wrote {OUT/'t64_twinscore.json'}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
