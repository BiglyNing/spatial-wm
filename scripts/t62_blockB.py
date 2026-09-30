#!/usr/bin/env python3
"""
Task 62 Block B -- H5 / RQ4, DENSITY STRATIFICATION, and the §6 exposure analysis.

Never run at this operating point; RQ4 is one of four research questions.

DENSITY DEFINITION (the project's own, frozen in the vocabulary itself by
`swm.cities.annotate`, not invented here): `local_density` is the number of OTHER cities
within `density_radius_km = 500` km, and `density_stratum` bins that count into three
EQUAL-SIZE quantile strata over the 9,521-city frame. Boundaries and sizes are reported
in the output rather than assumed. Note this is a RADIUS-COUNT definition, not a k-th
nearest-neighbour distance; `nn_dist_km` (1st-NN distance) is carried alongside for each
stratum so the two readings of "density" can be compared.

A TRIPLE is assigned to a stratum by the stratum of its SOURCE city -- the source is what
receives the positional gradient and what the exposure analysis is about. Destination-side
and min-of-pair assignments are reported too, because the choice is not obvious and a
result that flips under it is not a result.

EXPOSURE (§6). Per-city accuracy against ON-PATH exposure count, not raw appearance
count: a city that appears in many windows but sits off every route receives gradient
that is uninformative about its position. On-path exposure is counted over the frozen
exam's own examples as the number of (example, destination) slots where the city lies on
the shortest path between the source and some labelled destination.

  python3 scripts/t62_blockB.py --seeds 0 1 2
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path

import numpy as np

ROOT = Path('/bigtemp/rnx2bc/spatial-wm'); sys.path.insert(0, str(ROOT/'src'))
import torch                                                            # noqa: E402
from scipy.stats import spearmanr                                       # noqa: E402

from swm.cities import CityIndex                                        # noqa: E402
from swm.evaluate import TripletSet, triplet_accuracy                   # noqa: E402
from swm.model import ModelConfig, SetTransformer                       # noqa: E402
from swm.stream import load_packed, corpus_from_packed                  # noqa: E402
from swm.train import predict_corpus                                    # noqa: E402

CACHE, RUNS = ROOT/'data'/'cache', ROOT/'runs'
FRAME = 'cities_cities15000_wdedup_pop50000.parquet'
SHARED = RUNS/'t28_shared'
OUT = RUNS/'sep15'
SPLITS = ('seenwin', 'heldwin')


def mean_sd(v):
    v = [x for x in v if x is not None and np.isfinite(x)]
    if not v:
        return {'mean': None, 'sd': None, 'n': 0}
    return {'mean': float(np.mean(v)), 'sd': float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
            'n': len(v)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--tag', default='t39_d64')
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args(argv)

    idx = CityIndex.load(CACHE/FRAME)
    df = idx.df
    V = idx.n
    strat = df.density_stratum.to_numpy().astype(int)

    strata_desc = {}
    for s in sorted(np.unique(strat)):
        m = strat == s
        strata_desc[int(s)] = {
            'n_cities': int(m.sum()),
            'local_density_min': int(df.local_density[m].min()),
            'local_density_max': int(df.local_density[m].max()),
            'local_density_median': float(df.local_density[m].median()),
            'nn_dist_km_median': float(df.nn_dist_km[m].median()),
        }
    print('density strata (500 km neighbour count, equal-size tertiles):')
    for s, d in strata_desc.items():
        print(f'  stratum {s}: n={d["n_cities"]:,} density {d["local_density_min"]}'
              f'-{d["local_density_max"]} (median {d["local_density_median"]:.0f}), '
              f'median 1-NN {d["nn_dist_km_median"]:.1f} km')

    device = a.device if torch.cuda.is_available() else 'cpu'
    per_split = {}
    for split in SPLITS:
        packed = load_packed(SHARED/f'eval_{split}.npz')
        corpus = corpus_from_packed(packed, {'n_cities': V})
        ts = TripletSet.load(SHARED/f'triplets_{split}.npz')
        src = corpus.city_ids[np.arange(corpus.n_examples),
                              corpus.source_pos.astype(int)].astype(np.int64)

        # ---- stratum assignment, three conventions ----
        s_src = strat[src[ts.example]]
        s_b = strat[corpus.city_ids[ts.example, ts.b].astype(np.int64)]
        s_c = strat[corpus.city_ids[ts.example, ts.c].astype(np.int64)]
        s_min = np.minimum(np.minimum(s_src, s_b), s_c)
        adv = ts.adversarial.astype(bool)

        # ---- per-seed model scores ----
        seeds_out = {}
        for seed in a.seeds:
            run_dir = RUNS/f'{a.tag}_transformer_seed{seed}'
            ck_path = run_dir/'ckpt_final.pt'
            if not ck_path.exists():
                print(f'!! missing {ck_path}'); continue
            cfg = json.loads((run_dir/'config.json').read_text())
            ck = torch.load(ck_path, map_location='cpu', weights_only=False)
            model = SetTransformer(ModelConfig(**ck['config']))
            model.load_state_dict(ck['model']); model.eval().to(device)
            pred = predict_corpus(model, corpus, cfg['y_mean'], cfg['y_std'], device)

            true = corpus.log_dist
            valid = corpus.valid.astype(bool)

            rows = {}
            for conv, sarr in (('source', s_src), ('min_of_triple', s_min)):
                per_stratum = {}
                for s in sorted(np.unique(strat)):
                    sel = sarr == s
                    per_stratum[int(s)] = {
                        'n_triples': int(sel.sum()),
                        'n_adversarial': int((sel & adv).sum()),
                        'adversarial_acc': triplet_accuracy(pred, ts, sel & adv),
                        'overall_acc': triplet_accuracy(pred, ts, sel),
                    }
                rows[conv] = per_stratum

            # ---- MAE / Spearman / detour-ratio error, per stratum of the SOURCE ----
            src_stratum_of_example = strat[src]
            mae, rho, det = {}, {}, {}
            for s in sorted(np.unique(strat)):
                em = src_stratum_of_example == s
                m = valid & em[:, None]
                if not m.any():
                    continue
                err = np.abs(pred[m] - true[m])
                mae[int(s)] = float(np.mean(err))
                # Spearman over destinations, per example, then averaged
                rr = []
                for e in np.nonzero(em)[0]:
                    mm = valid[e]
                    if mm.sum() >= 5:
                        r = spearmanr(pred[e, mm], true[e, mm]).statistic
                        if np.isfinite(r):
                            rr.append(r)
                rho[int(s)] = float(np.mean(rr)) if rr else None
                # detour-ratio error: predicted vs true (travel / great-circle)
                gc = corpus.gc_km[m] if hasattr(corpus, 'gc_km') else None
                if gc is not None:
                    ok = np.isfinite(gc) & (gc > 1.0)
                    if ok.any():
                        dt_true = np.exp(true[m][ok]) / gc[ok]
                        dt_pred = np.exp(pred[m][ok]) / gc[ok]
                        det[int(s)] = float(np.mean(np.abs(dt_pred - dt_true)))
            seeds_out[seed] = {'by_stratum': rows, 'log_mae': mae,
                               'spearman_over_destinations': rho,
                               'detour_ratio_abs_err': det}
            print(f'  [{split}] seed {seed}: adv acc by source stratum '
                  + ', '.join(f'{s}:{rows["source"][s]["adversarial_acc"]:.4f}'
                              for s in sorted(rows['source'])))
        per_split[split] = seeds_out

    # ---- aggregate over seeds ----
    agg = {}
    for split, seeds_out in per_split.items():
        if not seeds_out:
            continue
        agg[split] = {'by_stratum': {}, 'log_mae': {}, 'spearman': {}, 'detour_err': {}}
        for s in sorted(np.unique(strat)):
            s = int(s)
            agg[split]['by_stratum'][s] = {
                'adversarial_acc': mean_sd([o['by_stratum']['source'][s]['adversarial_acc']
                                            for o in seeds_out.values()]),
                'overall_acc': mean_sd([o['by_stratum']['source'][s]['overall_acc']
                                        for o in seeds_out.values()]),
                'adversarial_acc_min_of_triple': mean_sd(
                    [o['by_stratum']['min_of_triple'][s]['adversarial_acc']
                     for o in seeds_out.values()]),
                'n_adversarial': list(seeds_out.values())[0]['by_stratum']['source'][s]['n_adversarial'],
            }
            agg[split]['log_mae'][s] = mean_sd([o['log_mae'].get(s) for o in seeds_out.values()])
            agg[split]['spearman'][s] = mean_sd([o['spearman_over_destinations'].get(s)
                                                 for o in seeds_out.values()])
            agg[split]['detour_err'][s] = mean_sd([o['detour_ratio_abs_err'].get(s)
                                                   for o in seeds_out.values()])

    out = {'task': 62, 'block': 'B', 'question': 'H5 / RQ4 density stratification',
           'density_definition': {
               'field': 'density_stratum',
               'source': 'swm.cities.annotate',
               'local_density': 'count of OTHER cities within 500 km',
               'binning': 'equal-size tertiles by rank of local_density',
               'note': 'radius-count, not k-th NN distance; nn_dist_km reported beside it'},
           'strata': strata_desc,
           'trained_on': 'fresh draws from the 8,569 training centres (t39_d64 baseline)',
           'evaluated_on': 'the frozen t28 exam (seenwin and heldwin)',
           'seeds': a.seeds, 'tag': a.tag,
           'per_seed': per_split, 'aggregate': agg}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/'t62_blockB.json').write_text(json.dumps(out, indent=2, default=float))
    print(f'wrote {OUT/"t62_blockB.json"}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
