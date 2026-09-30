#!/usr/bin/env python3
"""
Task 62 Block C -- the RETRIEVAL baseline (outline §5), the memorization control.

"Nearest training example, answer copied." `swm.baselines.RetrievalBaseline` is the
reference semantics: for a query pair, copy the label of the SINGLE FIRST-SEEN training
observation of that same pair rather than averaging it. It differs from the pair-mean
lookup ONLY in aggregation, which is the entire point -- if retrieval matches the model,
the model is doing lookup.

WHY IT IS NOT DERIVABLE FROM §46a's ARTIFACTS. `t50_setblind.py` accumulates sufficient
statistics (n, sum y, sum y^2) per pair. First-seen is not a function of those, so this
has to see the stream. It reuses t50's own `t50_wanted.npz` pair set, the SAME frozen
exam, the SAME training centres and the SAME generator, so the number lands directly
beside §46a's pair-mean 0.5107 and majority-T>=20 0.4765.

Reported on seen and held windows, adversarial and overall, with coverage -- an
uncovered pair falls back to the global mean and that fraction is stated, because a
memorization control that silently answers most queries from a constant is not one.

  python3 scripts/t62_retrieval.py --target 4000000 --workers 20
"""
from __future__ import annotations

import argparse, json, socket, sys, time
from pathlib import Path

import numpy as np

ROOT = Path('/bigtemp/rnx2bc/spatial-wm'); sys.path.insert(0, str(ROOT/'src'))
from swm.stream import (FreshBatches, StreamSpec, split_centres,        # noqa: E402
                        load_packed, corpus_from_packed)
from swm.generate import GenConfig                                      # noqa: E402
from swm.graph import EdgeRules                                         # noqa: E402
from swm.evaluate import TripletSet                                     # noqa: E402

CACHE, RAW, RUNS = ROOT/'data'/'cache', ROOT/'data'/'raw', ROOT/'runs'
FRAME = 'cities_cities15000_wdedup_pop50000.parquet'
SHARED = RUNS/'t28_shared'
WANTED = RUNS/'sep03'/'t50_wanted.npz'
OUT = RUNS/'sep15'
ALPHA = 19.0247
SPLITS = ('seenwin', 'heldwin')


def build_spec(workers: int, seed: int, wet_cache: str):
    import pandas as pd
    rules = EdgeRules(k=6, alpha=ALPHA, w_km=50., water_rule='max',
                      cap_mode='winlocal', cap_c=4, cap_f='max')
    cfg = GenConfig(n_min=250, n_max=250, pool_min=20, radius_km_lo=3000.,
                    radius_km_hi=3000., detour_tau=1.3, min_reach_frac=0.5)
    cities = CACHE/FRAME
    V = len(pd.read_parquet(cities, columns=['lat']))
    train_c, _ = split_centres(V, 0.10, seed=0)
    spec = StreamSpec(cities_path=cities, cache_dir=CACHE, raw_dir=RAW,
                      wet_cache_path=Path(wet_cache), rules=rules, cfg=cfg,
                      centres=train_c,
                      window_scales_stem=str(RUNS/'aug21'/'win_pop50k_r3000_c4'),
                      batch_size=512, n_max=250, seed=seed, n_workers=workers)
    return spec, V, train_c


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--target', type=int, default=4_000_000)
    ap.add_argument('--workers', type=int, default=20)
    ap.add_argument('--seed', type=int, default=7101)
    ap.add_argument('--wet-cache', default='/tmp/rnx2bc_swm/wet_50m.sqlite')
    a = ap.parse_args(argv)

    assert abs(ALPHA - 19.0247) < 1e-9
    w = np.load(WANTED)
    V = int(w['V']); pair_key = w['pair_key']; nP = len(pair_key)
    spec, Vc, _ = build_spec(a.workers, a.seed, a.wet_cache)
    assert Vc == V, f'V mismatch {Vc} != {V}'

    # first-seen label per wanted pair; NaN == never observed
    p_first = np.full(nP, np.nan, np.float64)
    p_n = np.zeros(nP, np.int64)
    all_y_sum, all_y_n = 0.0, 0

    host = socket.gethostname()
    print(f'[{host}] retrieval tally: target {a.target:,} examples, {a.workers} workers, '
          f'{nP:,} wanted pairs', flush=True)
    got, t0 = 0, time.time()
    with FreshBatches(spec) as stream:
        for batch in stream:
            cid = batch['city_ids']; sp = batch['source_pos'].astype(np.int64)
            ld = batch['log_dist']; val = batch['valid']
            B = len(batch['n'])
            srcs = cid[np.arange(B), sp].astype(np.int64)
            ii, jj = np.nonzero(val)
            y = ld[ii, jj].astype(np.float64)
            all_y_sum += float(y.sum()); all_y_n += len(y)
            keys = srcs[ii] * V + cid[ii, jj].astype(np.int64)
            idx = np.searchsorted(pair_key, keys)
            idx[idx >= nP] = 0
            hit = pair_key[idx] == keys
            if hit.any():
                h = idx[hit]; yh = y[hit]
                np.add.at(p_n, h, 1)
                # FIRST-seen wins: only fill slots still NaN. Within a batch the first
                # occurrence in stream order is the one kept, which is what "nearest
                # training example" means for an unordered pair index.
                fresh = np.isnan(p_first[h])
                if fresh.any():
                    hf, yf = h[fresh], yh[fresh]
                    # np.add.at-style first-wins: take the lowest position per key
                    order = np.argsort(hf, kind='stable')
                    hs, ys = hf[order], yf[order]
                    keep = np.r_[True, hs[1:] != hs[:-1]]
                    p_first[hs[keep]] = ys[keep]
            got += B
            if got % 102400 < 512:
                el = time.time() - t0
                cov = float(np.isfinite(p_first).mean())
                print(f'  [{host}] {got:,}  {got/el:,.0f} ex/s  stall '
                      f'{stream.stall_fraction:.3%}  pair coverage {cov:.3%}', flush=True)
            if got >= a.target:
                break
    gen_stall = float(stream.stall_fraction)
    global_mean = all_y_sum / max(1, all_y_n)
    print(f'[{host}] tally done: {got:,} examples in {(time.time()-t0)/60:.1f} min, '
          f'coverage {np.isfinite(p_first).mean():.4%}', flush=True)

    # ---------------- score the frozen exam ----------------
    res = {}
    for split in SPLITS:
        packed = load_packed(SHARED/f'eval_{split}.npz')
        corpus = corpus_from_packed(packed, {'n_cities': V})
        ts = TripletSet.load(SHARED/f'triplets_{split}.npz')
        src = corpus.city_ids[np.arange(corpus.n_examples),
                              corpus.source_pos.astype(int)].astype(np.int64)

        def pred_for(ex, slot):
            k = src[ex] * V + corpus.city_ids[ex, slot].astype(np.int64)
            i = np.searchsorted(pair_key, k); i[i >= nP] = 0
            ok = pair_key[i] == k
            v = np.where(ok, p_first[i], np.nan)
            covered = ok & np.isfinite(v)
            return np.where(covered, v, global_mean), covered

        yb, cb = pred_for(ts.example, ts.b)
        yc, cc = pred_for(ts.example, ts.c)
        true_b = corpus.log_dist[ts.example, ts.b]
        true_c = corpus.log_dist[ts.example, ts.c]
        correct = (yb < yc) == (true_b < true_c)
        adv = ts.adversarial.astype(bool)
        both = cb & cc
        res[split] = {
            'n_triples': int(len(ts)), 'n_adversarial': int(adv.sum()),
            'adversarial_acc': float(correct[adv].mean()),
            'overall_acc': float(correct.mean()),
            'triple_coverage_both_pairs': float(both.mean()),
            'adversarial_coverage': float(both[adv].mean()),
            'adversarial_acc_covered_only': float(correct[adv & both].mean())
            if (adv & both).any() else None,
            'n_adversarial_covered': int((adv & both).sum()),
        }
        print(f'{split}: adversarial {res[split]["adversarial_acc"]:.4f}  '
              f'overall {res[split]["overall_acc"]:.4f}  '
              f'coverage {res[split]["triple_coverage_both_pairs"]:.3%}', flush=True)

    out = {
        'task': 62, 'block': 'C', 'baseline': 'retrieval',
        'semantics': 'first-seen training observation of the same (source,dest) pair, '
                     'copied; uncovered pairs fall back to the global training mean',
        'operating_point': {'frame': FRAME, 'V': V, 'alpha': ALPHA, 'n': 250,
                            'radius_km': 3000.0, 'k': 6, 'w_km': 50.0,
                            'cap_mode': 'winlocal'},
        'exam': 't28_shared (frozen)', 'trained_on': 'fresh draws from the 8,569 '
                'TRAINING centres', 'evaluated_on': 'the frozen t28 exam',
        'n_training_examples': int(got), 'gen_stall_fraction': gen_stall,
        'stream_seed': a.seed, 'wanted_pairs': int(nP),
        'pair_coverage': float(np.isfinite(p_first).mean()),
        'global_mean_log_label': global_mean,
        'mean_obs_per_covered_pair': float(p_n[p_n > 0].mean()) if (p_n > 0).any() else 0.0,
        'splits': res,
        'references_on_disk': {
            'pair_mean_lookup_32M_seen_adv': 0.5107,
            'majority_T20_32M_seen_adv': 0.4765,
            'model_t39_d64_60k_seen_adv': 0.8243,
            'graph_oracle': 1.0, 'haversine_adv': 0.0,
        },
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/'t62_retrieval.json').write_text(json.dumps(out, indent=2))
    print(f'wrote {OUT/"t62_retrieval.json"}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
