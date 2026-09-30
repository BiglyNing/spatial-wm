#!/usr/bin/env python3
"""
Task 62 A1 -- the ADVERSARIAL POOL SIZE question, which needs a W=inf EXAM.

THE GAP THIS CLOSES. `t62_armscore.py` scores both arms on the frozen `t28_shared` exam,
whose labels are W=50 travel distances. That is the right call for comparing accuracy --
one exam, one set of labels, both arms answerable -- but it CANNOT answer the brief's
pool-size question, because the adversarial subset of a fixed exam is a property of that
exam, not of the model. n_adversarial is 6,239 / 5,882 for every subject by construction.

An adversarial triple is one where straight-line ordering DISAGREES with travel ordering.
Removing the water rule shortens travel distances toward great-circle, so it should shrink
the set of triples that disagree. Measuring that means REGENERATING the exam at W=inf from
the same centres with the same seed, and counting.

WHAT IS HELD FIXED: frame, V, n, r, k, alpha, cap_mode, centres, centre split, eval seed,
triple construction (min_margin, per_example). The ONLY change is w_km.

  python3 scripts/t62_winf_exam.py
"""
from __future__ import annotations

import json, sys, time
from pathlib import Path

import numpy as np

ROOT = Path('/bigtemp/rnx2bc/spatial-wm'); sys.path.insert(0, str(ROOT/'src'))
from swm.evaluate import build_triplets, TripletSet                     # noqa: E402
from swm.generate import GenConfig                                      # noqa: E402
from swm.graph import EdgeRules                                         # noqa: E402
from swm.stream import (StreamSpec, draw_frozen_eval, split_centres,    # noqa: E402
                        load_packed, corpus_from_packed)

CACHE, RAW, RUNS = ROOT/'data'/'cache', ROOT/'data'/'raw', ROOT/'runs'
FRAME = 'cities_cities15000_wdedup_pop50000.parquet'
SHARED = RUNS/'t28_shared'
OUT = RUNS/'sep15'
ALPHA = 19.0247


def build(w_km: float, tag: str, n_eval: int = 3000, seed_base: int = 90000):
    import pandas as pd
    V = len(pd.read_parquet(CACHE/FRAME, columns=['lat']))
    rules = EdgeRules(k=6, alpha=ALPHA, w_km=w_km, water_rule='max',
                      cap_mode='winlocal', cap_c=4, cap_f='max')
    cfg = GenConfig(n_min=250, n_max=250, pool_min=20, radius_km_lo=3000.,
                    radius_km_hi=3000., detour_tau=1.3, min_reach_frac=0.5)
    train_c, held_c = split_centres(V, 0.10, seed=0)
    out = {}
    for name, centres in (('seenwin', train_c), ('heldwin', held_c)):
        spec = StreamSpec(cities_path=CACHE/FRAME, cache_dir=CACHE, raw_dir=RAW,
                          wet_cache_path=Path('/tmp/rnx2bc_swm/wet_50m.sqlite'),
                          rules=rules, cfg=cfg, centres=centres,
                          window_scales_stem=str(RUNS/'aug21'/'win_pop50k_r3000_c4'),
                          batch_size=256, n_max=250, seed=0, n_workers=1)
        t0 = time.time()
        packed = draw_frozen_eval(spec, centres, n_eval,
                                  seed=seed_base + (0 if name == 'seenwin' else 1))
        corpus = corpus_from_packed(packed, {'n_cities': V})
        ts = build_triplets(corpus, np.arange(corpus.n_examples),
                            min_margin=0.10, per_example=40, seed=0)
        gc = corpus.gc_km; ld = corpus.log_dist; val = corpus.valid.astype(bool)
        ok = val & np.isfinite(gc) & (gc > 1.0)
        ratio = np.exp(ld[ok]) / gc[ok]
        out[name] = {
            'n_triples': int(len(ts)), 'n_adversarial': int(ts.adversarial.sum()),
            'adversarial_fraction': float(ts.adversarial.mean()),
            'n_examples': int(corpus.n_examples),
            'labelled_slots': int(val.sum()),
            'reachable_fraction': float(val.sum() /
                                        max(1, (corpus.city_ids >= 0).sum()
                                            - corpus.n_examples)),
            'detour_mean': float(ratio.mean()),
            'detour_median': float(np.median(ratio)),
            'frac_detour_gt_1.3': float((ratio > 1.3).mean()),
            'frac_detour_le_1.05': float((ratio <= 1.05).mean()),
            'seconds': round(time.time() - t0, 1),
        }
        print(f'  [{tag}/{name}] {len(ts):,} triples, '
              f'{int(ts.adversarial.sum()):,} adversarial '
              f'({ts.adversarial.mean():.3%}), detour mean {ratio.mean():.4f}, '
              f'>1.3x {(ratio > 1.3).mean():.3%}  [{time.time()-t0:.0f}s]', flush=True)
    return out


def main() -> int:
    print('Rebuilding the exam at W=50 (control) and W=inf, everything else frozen.',
          flush=True)
    res = {'task': 62, 'block': 'A1', 'question': 'adversarial pool size at W=inf',
           'held_fixed': 'frame, V, n, r, k, alpha, cap_mode, centres, centre split, '
                         'eval seed, triple construction (min_margin 0.10, '
                         'per_example 40, seed 0)',
           'only_change': 'stream.edge_rules.w_km',
           'arms': {}}
    res['arms']['W50'] = build(50.0, 'W50')
    res['arms']['Winf'] = build(float('inf'), 'Winf')

    # the frozen t28 exam, for reference -- it IS the W=50 exam at a different eval seed
    ref = {}
    for name in ('seenwin', 'heldwin'):
        ts = TripletSet.load(SHARED/f'triplets_{name}.npz')
        ref[name] = {'n_triples': int(len(ts)),
                     'n_adversarial': int(ts.adversarial.sum()),
                     'adversarial_fraction': float(ts.adversarial.mean())}
    res['frozen_t28_exam_reference'] = ref

    d = {}
    for name in ('seenwin', 'heldwin'):
        a, b = res['arms']['W50'][name], res['arms']['Winf'][name]
        d[name] = {
            'n_adversarial_W50': a['n_adversarial'],
            'n_adversarial_Winf': b['n_adversarial'],
            'delta': b['n_adversarial'] - a['n_adversarial'],
            'ratio': b['n_adversarial'] / max(1, a['n_adversarial']),
            'adversarial_fraction_W50': a['adversarial_fraction'],
            'adversarial_fraction_Winf': b['adversarial_fraction'],
            'detour_mean_W50': a['detour_mean'],
            'detour_mean_Winf': b['detour_mean'],
            'reachable_W50': a['reachable_fraction'],
            'reachable_Winf': b['reachable_fraction'],
        }
    res['comparison'] = d
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/'t62_winf_exam.json').write_text(json.dumps(res, indent=2, default=float))
    print('\n=== pool size: W=50 -> W=inf ===')
    for name, c in d.items():
        print(f'  {name}: {c["n_adversarial_W50"]:,} -> {c["n_adversarial_Winf"]:,} '
              f'({c["delta"]:+,}, x{c["ratio"]:.3f})   detour mean '
              f'{c["detour_mean_W50"]:.4f} -> {c["detour_mean_Winf"]:.4f}   '
              f'reach {c["reachable_W50"]:.3%} -> {c["reachable_Winf"]:.3%}')
    print(f'\nwrote {OUT/"t62_winf_exam.json"}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
