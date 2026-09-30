#!/usr/bin/env python3
"""
Task 62 Block B (second half) -- the §6.5 EXPOSURE ANALYSIS.

FINDINGS §15 lists this on the "never built" list: *"§6.5 exposure analysis (data exists;
94/800 cities had zero exposure at V=800)"*. It has never been run at V=9,521.

THE MEASURE, and why it is not appearance count. §3.4: walk the Dijkstra predecessor
array back from every reachable destination and increment a counter for each INTERMEDIATE
city on the path. A city that appears in many windows but sits off every route receives
gradient that is uninformative about its position, so raw appearance count is the wrong
covariate. `swm.graph.on_path_exposure` is the reference implementation and the generator
already tallies it into `Generator.stats.exposure` at draw time; under fresh-per-batch
training those stats are discarded per worker, so they are re-accumulated here over a
fresh sample of TRAINING windows drawn with the frozen operating point.

BOTH covariates are tallied so the contrast the brief asks for can actually be drawn:
  * `exposure`   -- on-path intermediate count (the §3.4 measure)
  * `appearance` -- number of accepted windows the city appears in at all

Per-city accuracy comes from the frozen exam: for each city, the adversarial triples in
which it is the SOURCE. Cities are then binned by exposure and the curve is read against
the brief's three branches (flat / elbow / still rising).

  python3 scripts/t62_exposure.py --examples 40000 --workers 20
"""
from __future__ import annotations

import argparse, json, socket, sys, time
from pathlib import Path

import numpy as np

ROOT = Path('/bigtemp/rnx2bc/spatial-wm'); sys.path.insert(0, str(ROOT/'src'))
import torch                                                            # noqa: E402

from swm.cities import CityIndex                                        # noqa: E402
from swm.evaluate import TripletSet, triplet_accuracy                   # noqa: E402
from swm.generate import GenConfig                                      # noqa: E402
from swm.graph import EdgeRules                                         # noqa: E402
from swm.model import ModelConfig, SetTransformer                       # noqa: E402
from swm.stream import (StreamSpec, build_generator, split_centres,     # noqa: E402
                        load_packed, corpus_from_packed)
from swm.train import predict_corpus                                    # noqa: E402

CACHE, RAW, RUNS = ROOT/'data'/'cache', ROOT/'data'/'raw', ROOT/'runs'
FRAME = 'cities_cities15000_wdedup_pop50000.parquet'
SHARED = RUNS/'t28_shared'
OUT = RUNS/'sep15'
ALPHA = 19.0247


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--examples', type=int, default=40000)
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--tag', default='t39_d64')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--stream-seed', type=int, default=7202)
    ap.add_argument('--wet-cache', default='/tmp/rnx2bc_swm/wet_50m.sqlite')
    a = ap.parse_args(argv)

    idx = CityIndex.load(CACHE/FRAME)
    V = idx.n
    rules = EdgeRules(k=6, alpha=ALPHA, w_km=50., water_rule='max',
                      cap_mode='winlocal', cap_c=4, cap_f='max')
    cfg = GenConfig(n_min=250, n_max=250, pool_min=20, radius_km_lo=3000.,
                    radius_km_hi=3000., detour_tau=1.3, min_reach_frac=0.5)
    train_c, _ = split_centres(V, 0.10, seed=0)
    spec = StreamSpec(cities_path=CACHE/FRAME, cache_dir=CACHE, raw_dir=RAW,
                      wet_cache_path=Path(a.wet_cache), rules=rules, cfg=cfg,
                      centres=train_c,
                      window_scales_stem=str(RUNS/'aug21'/'win_pop50k_r3000_c4'),
                      batch_size=256, n_max=250, seed=a.stream_seed,
                      n_workers=a.workers)

    print(f'[{socket.gethostname()}] accumulating on-path exposure over '
          f'{a.examples:,} accepted TRAINING examples ...', flush=True)
    gen = build_generator(spec, worker_id=0, centres=train_c)
    appear = np.zeros(V, np.int64)
    t0, got = time.time(), 0
    while got < a.examples:
        ex = gen.attempt()
        if ex is None:
            continue
        got += 1
        np.add.at(appear, np.asarray(ex.city_ids, dtype=np.int64), 1)
        if got % 5000 == 0:
            print(f'  {got:,}/{a.examples:,}  {got/(time.time()-t0):.0f} ex/s',
                  flush=True)
    expo = np.zeros(V, np.int64)
    for cid, c in gen.stats.exposure.items():
        expo[int(cid)] = int(c)
    print(f'  done: {got:,} accepted in {(time.time()-t0)/60:.1f} min; '
          f'{int((expo == 0).sum()):,} cities with ZERO on-path exposure, '
          f'{int((appear == 0).sum()):,} never drawn', flush=True)

    # ---- per-city adversarial accuracy on the frozen exam, source side ----
    device = a.device if torch.cuda.is_available() else 'cpu'
    per_city = {}
    for split in ('seenwin', 'heldwin'):
        packed = load_packed(SHARED/f'eval_{split}.npz')
        corpus = corpus_from_packed(packed, {'n_cities': V})
        ts = TripletSet.load(SHARED/f'triplets_{split}.npz')
        src = corpus.city_ids[np.arange(corpus.n_examples),
                              corpus.source_pos.astype(int)].astype(np.int64)
        tri_src = src[ts.example]
        adv = ts.adversarial.astype(bool)
        corr_acc = np.zeros(V); corr_n = np.zeros(V)
        for seed in a.seeds:
            run_dir = RUNS/f'{a.tag}_transformer_seed{seed}'
            ck = torch.load(run_dir/'ckpt_final.pt', map_location='cpu',
                            weights_only=False)
            cfgj = json.loads((run_dir/'config.json').read_text())
            model = SetTransformer(ModelConfig(**ck['config']))
            model.load_state_dict(ck['model']); model.eval().to(device)
            pred = predict_corpus(model, corpus, cfgj['y_mean'], cfgj['y_std'], device)
            pb = pred[ts.example, ts.b]; pc = pred[ts.example, ts.c]
            chosen = np.where(pb < pc, 0, 1)
            ok = (chosen == ts.label).astype(float)
            np.add.at(corr_acc, tri_src[adv], ok[adv])
            np.add.at(corr_n, tri_src[adv], 1.0)
        with np.errstate(invalid='ignore'):
            acc = np.where(corr_n > 0, corr_acc/np.maximum(corr_n, 1), np.nan)
        per_city[split] = {'acc': acc, 'n': corr_n}

    # ---- the curve ----
    out = {'task': 62, 'block': 'B-exposure', 'measure': 'on-path intermediate count',
           'n_examples_accumulated': int(got), 'V': int(V),
           'zero_exposure_cities': int((expo == 0).sum()),
           'never_drawn_cities': int((appear == 0).sum()),
           'exposure_quantiles': {q: float(np.quantile(expo, q/100))
                                  for q in (1, 5, 25, 50, 75, 95, 99)},
           'appearance_quantiles': {q: float(np.quantile(appear, q/100))
                                    for q in (1, 5, 25, 50, 75, 95, 99)},
           'trained_on': 'fresh draws from the 8,569 training centres',
           'evaluated_on': 'the frozen t28 exam', 'seeds': a.seeds,
           'bins': {}}

    # bin edges on exposure, equal-count where possible
    for split in ('seenwin', 'heldwin'):
        acc, n = per_city[split]['acc'], per_city[split]['n']
        have = n > 0
        e = expo[have]; ac = acc[have]; ap = appear[have]
        qs = np.quantile(e, np.linspace(0, 1, 9))
        qs = np.unique(qs)
        rows = []
        for i in range(len(qs)-1):
            lo, hi = qs[i], qs[i+1]
            m = (e >= lo) & (e < hi) if i < len(qs)-2 else (e >= lo) & (e <= hi)
            if m.sum() < 10:
                continue
            rows.append({'exposure_lo': float(lo), 'exposure_hi': float(hi),
                         'n_cities': int(m.sum()),
                         'mean_exposure': float(e[m].mean()),
                         'mean_appearance': float(ap[m].mean()),
                         'adversarial_acc': float(np.nanmean(ac[m])),
                         'n_triples': float(n[have][m].sum())})
        out['bins'][split] = rows
        print(f'\n{split}: accuracy against on-path exposure')
        print('  exposure range        | cities | mean expo | mean appear | adv acc')
        for r in rows:
            print(f'  {r["exposure_lo"]:>8.0f}-{r["exposure_hi"]:<8.0f} | '
                  f'{r["n_cities"]:>6d} | {r["mean_exposure"]:>9.0f} | '
                  f'{r["mean_appearance"]:>11.0f} | {r["adversarial_acc"]:.4f}')
        # correlation, both covariates
        good = np.isfinite(ac)
        out.setdefault('correlations', {})[split] = {
            'spearman_acc_vs_exposure': float(
                __import__('scipy.stats', fromlist=['spearmanr'])
                .spearmanr(e[good], ac[good]).statistic),
            'spearman_acc_vs_appearance': float(
                __import__('scipy.stats', fromlist=['spearmanr'])
                .spearmanr(ap[good], ac[good]).statistic),
            'n_cities': int(good.sum())}
        print(f'  spearman acc~exposure {out["correlations"][split]["spearman_acc_vs_exposure"]:+.4f}'
              f'   acc~appearance {out["correlations"][split]["spearman_acc_vs_appearance"]:+.4f}')

    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT/'t62_exposure_counts.npz', exposure=expo, appearance=appear,
             acc_seen=per_city['seenwin']['acc'], n_seen=per_city['seenwin']['n'],
             acc_held=per_city['heldwin']['acc'], n_held=per_city['heldwin']['n'])
    (OUT/'t62_exposure.json').write_text(json.dumps(out, indent=2, default=float))
    print(f'\nwrote {OUT/"t62_exposure.json"}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
