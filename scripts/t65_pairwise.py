#!/usr/bin/env python3
"""
Task 65 Blocks A + D -- Task 63's PAIRWISE readout on tables Task 63 never saw.

`t63_blockA.run_subject`'s bilinear arm, unchanged: same exam pairs (t28 heldwin), same
split (seed 63: pair-holdout and city-holdout sharing one fit set), same ridge-by-GCV fit,
same city bootstrap. The only change is where the table comes from -- any subject
`t65_probe.load_subject` knows, which adds the A2 snapshots (A2_s<k>_step<n>).
The kernel arm is not run (Task 63 reported it alongside, never as the headline).

Calibration it inherits (§59b): T1 +0.7742 (pair), T6-frozen -0.0032, NLPIN-b +0.8072,
model 0.613-0.646, null +0.7469.

    python3 scripts/t65_pairwise.py --subjects model_seed0          # smoke: must give +0.6289
    python3 scripts/t65_pairwise.py --a2 --jobs 5
"""
from __future__ import annotations

import argparse, json, os, socket, sys, time
from pathlib import Path

import numpy as np

ROOT = Path('/bigtemp/rnx2bc/spatial-wm')
sys.path.insert(0, str(ROOT / 'src')); sys.path.insert(0, str(ROOT / 'scripts'))
import t63_common as T                                                  # noqa: E402
import t65_probe as P                                                   # noqa: E402

OUT = ROOT / 'runs' / 'sep29' / 't65_pairwise'


def one(name: str, n_boot: int = 300, seed: int = 63) -> dict:
    p = OUT / f'{name}.json'
    if p.exists():
        return json.loads(p.read_text())
    E, prov, trained_on = P.load_subject(name)
    tsha = T.sha16(E)
    pairs = T.load_pairs()
    splits = T.make_splits(pairs['i'], pairs['j'], seed=seed)
    i, j, y, fit = (pairs['i'].astype(np.int64), pairs['j'].astype(np.int64),
                    pairs['y'], splits['fit'])
    t0 = time.time()
    predict, diag = T.fit_bilinear(E, i[fit], j[fit], y[fit])
    cell = {'fit': diag, 'seconds': None}
    for design in ('pair_holdout', 'city_holdout'):
        ev = splits[design]
        yp = predict(i[ev], j[ev])
        r2, km = T.score(y[ev], yp)
        lo, hi, klo, khi = T.city_bootstrap(i[ev], j[ev], y[ev], yp, n_boot=n_boot, seed=seed)
        cell[design] = {'n_pairs': int(len(ev)), 'r2': r2, 'median_km_err': km,
                        'r2_ci95': [lo, hi], 'km_err_ci95': [klo, khi]}
    cell['seconds'] = round(time.time() - t0, 1)
    assert T.sha16(E) == tsha, f'{name}: table moved during scoring'
    out = {'task': 65, 'schema': 't65.pairwise.v1', 'subject': name, 'provenance': prov,
           'trained_on': trained_on, 'evaluated_on': T.EVALUATED_ON,
           'table_sha16': tsha, 'reader': 'bilinear (t63_common.fit_bilinear)',
           'bilinear': cell, 'exam': pairs['exam'],
           'splits': {k: int(len(splits[k])) for k in ('fit', 'pair_holdout', 'city_holdout')}
           | {'seed': seed, 'frac_pair': splits['frac_pair'], 'frac_city': splits['frac_city']},
           'fit_valid': bool(np.isfinite(diag['fit_r2'])),
           'host': socket.gethostname(), 'written': time.strftime('%F %T')}
    OUT.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1, default=float))
    print(f"{name:24s} fitR2 {diag['fit_r2']:+.4f} a={diag['alpha']:g} pair {cell['pair_holdout']['r2']:+.4f} "
          f"city {cell['city_holdout']['r2']:+.4f} ({cell['seconds']}s)", flush=True)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--subjects', nargs='*', default=[])
    ap.add_argument('--a2', action='store_true')
    ap.add_argument('--jobs', type=int, default=1)
    a = ap.parse_args(argv)
    names = list(a.subjects)
    if a.a2:
        names += [f'A2_s{s}_step{t}' for s in (0, 1, 2) for t in P.A2_STEPS]
    if a.jobs == 1:
        for n in names:
            one(n)
    else:
        from joblib import Parallel, delayed
        Parallel(n_jobs=a.jobs, verbose=5)(delayed(one)(n) for n in names)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
