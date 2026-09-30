#!/usr/bin/env python3
"""
Draw the finite training-distribution sample the set-blind ceiling has to be defined on.

Why this is not just "the training corpus". `SetBlindTripletOracle` is the majority
observed ordering *on the training distribution*: no set-blind method can beat it,
because it sees identical input every time a triple recurs. Under fresh-per-batch
(§28d) there is no training corpus to take a majority over -- the stream is unbounded
and every example is distinct. The ceiling is therefore a property of a **stated finite
sample** of the generator, and it necessarily rises with sample size, because more
draws mean more recurrences and a sharper majority.

So the number is only meaningful with its sample size attached, alongside the
recurrence threshold T and the triple population -- §26c's standing rule, which this
extends: no ceiling is quoted without (triple population, T, **sample size**).

Drawn from the *training* centres only. The held-out centres are not part of the
training distribution, so a ceiling fitted on them would answer a different question.
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path('/bigtemp/rnx2bc/spatial-wm'); sys.path.insert(0, str(ROOT/'src'))
from swm.generate import GenConfig                                  # noqa: E402
from swm.graph import EdgeRules                                     # noqa: E402
from swm.locks import single_writer                                 # noqa: E402
from swm.stream import (FreshBatches, StreamSpec, split_centres,    # noqa: E402
                        save_packed)

CACHE, RAW, RUNS = ROOT/'data'/'cache', ROOT/'data'/'raw', ROOT/'runs'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--examples', type=int, default=200_000)
    ap.add_argument('--workers', type=int, default=32)
    ap.add_argument('--alpha', type=float, default=19.0247)
    ap.add_argument('--n', type=int, default=250)
    ap.add_argument('--radius', type=float, default=3000.)
    ap.add_argument('--holdout-frac', type=float, default=0.10)
    ap.add_argument('--seed', type=int, default=4242)
    ap.add_argument('--wet-cache', default='/tmp/rnx2bc_swm/wet_50m.sqlite')
    ap.add_argument('--out', default=str(RUNS/'t28_shared'/'oracle_sample'))
    a = ap.parse_args()

    rules = EdgeRules(k=6, alpha=a.alpha, w_km=50., water_rule='max',
                      cap_mode='winlocal', cap_c=4, cap_f='max')
    cfg = GenConfig(n_min=a.n, n_max=a.n, pool_min=20, radius_km_lo=a.radius,
                    radius_km_hi=a.radius, detour_tau=1.3, min_reach_frac=0.5)
    cities = CACHE/'cities_cities15000_wdedup_pop50000.parquet'
    V = len(pd.read_parquet(cities, columns=['lat']))
    train_c, _ = split_centres(V, a.holdout_frac, seed=0)   # same split as training

    spec = StreamSpec(cities_path=cities, cache_dir=CACHE, raw_dir=RAW,
                      wet_cache_path=Path(a.wet_cache), rules=rules, cfg=cfg,
                      centres=train_c,
                      window_scales_stem=str(RUNS/'aug21'/f'win_pop50k_r{a.radius:.0f}_c4'),
                      batch_size=512, n_max=a.n, seed=a.seed, n_workers=a.workers)

    lock = single_writer(Path(a.out).with_suffix('.npz')); lock.__enter__()
    print(f"drawing {a.examples:,} examples from {len(train_c):,} training centres "
          f"on {a.workers} workers", flush=True)
    parts, got, t0 = [], 0, time.time()
    with FreshBatches(spec) as stream:
        for b in stream:
            parts.append({k: v for k, v in b.items() if not k.startswith('_')})
            got += len(b['n'])
            if got % 25_600 < 512:
                print(f"  {got:,}/{a.examples:,}  ({got/(time.time()-t0):.0f}/s)",
                      flush=True)
            if got >= a.examples:
                break
    merged = {k: np.concatenate([p[k] for p in parts], axis=0) for k in parts[0]}
    out = Path(a.out)
    save_packed(out.with_suffix('.npz'), merged, {
        'n_examples': int(len(merged['n'])), 'centres': 'train',
        'n_centres': int(len(train_c)), 'seed': a.seed,
        'edge_rules': rules.as_dict(), 'gen_config': cfg.as_dict(),
        'purpose': 'finite training-distribution sample for the set-blind ceiling'})
    print(f"wrote {out.with_suffix('.npz')}: {len(merged['n']):,} examples in "
          f"{time.time()-t0:.0f}s")
    lock.__exit__(None, None, None)


if __name__ == '__main__':
    main()
