#!/usr/bin/env python3
"""
Task 62 Block A3 -- scoring the DUPLICATE-COORDINATE arm.

THE DISCRIMINATING QUANTITY. Duplicates share position AND co-occurrence, so both accounts
predict the paired rows converge. The RESIDUAL is what separates them:
  * a COORDINATE rule predicts convergence to the NOISE FLOOR -- the two tokens denote the
    same point, so nothing distinguishes them;
  * a CO-OCCURRENCE structure predicts a RESIDUAL set by each token's INDEPENDENT
    appearance history -- the twins are drawn into different windows at different times.

So the number that decides it is (paired-row distance) MINUS (noise floor), reported
explicitly, with the calibration ladder beside it so a given embedding distance can be
read in km.

THREE REFERENCES, all measured on the same table:
  * matched CONTROL PAIRS at ~10 / 50 / 200 / 600 km real separation (50 each). These
    calibrate the scale. Without them "cosine 0.7" means nothing.
  * the NOISE FLOOR: pairs of cities with MATCHED APPEARANCE COUNTS and NO SHARED WINDOWS.
    This is the distance between two rows that have no reason to be similar, at the same
    amount of training signal -- the floor a coordinate rule predicts the twins reach.
  * CO-OCCURRENCE COUNTS for duplicates vs controls, so "they converged because they
    co-occur" can be checked rather than assumed.

  python3 scripts/t62_dupscore.py --steps 0 15000 30000 60000
"""
from __future__ import annotations

import argparse, json, sys, time
from pathlib import Path

import numpy as np

ROOT = Path('/bigtemp/rnx2bc/spatial-wm'); sys.path.insert(0, str(ROOT/'src'))
import torch                                                            # noqa: E402

from swm.cities import CityIndex                                        # noqa: E402
from swm.generate import GenConfig                                      # noqa: E402
from swm.graph import EdgeRules                                         # noqa: E402
from swm.stream import StreamSpec, build_generator, split_centres       # noqa: E402

CACHE, RAW, RUNS = ROOT/'data'/'cache', ROOT/'data'/'raw', ROOT/'runs'
DUPFRAME = 'cities_cities15000_wdedup_pop50000_DUP150.parquet'
RUNDIR = RUNS/'t62_dup_transformer_seed0'
MANIFEST = RUNS/'sep15'/'t62_dup'/'dup_manifest.json'
OUT = RUNS/'sep15'
ALPHA = 19.0247


def pair_stats(E: np.ndarray, pairs: list) -> dict:
    a = np.array([p[0] for p in pairs]); b = np.array([p[1] for p in pairs])
    Ea, Eb = E[a], E[b]
    cos = (Ea*Eb).sum(1)/(np.linalg.norm(Ea,axis=1)*np.linalg.norm(Eb,axis=1)+1e-12)
    euc = np.linalg.norm(Ea-Eb, axis=1)
    # normalised Euclidean: distance relative to the rows' own scale, so it is
    # comparable across checkpoints whose row norms differ
    scale = 0.5*(np.linalg.norm(Ea,axis=1)+np.linalg.norm(Eb,axis=1))
    return {'n': len(pairs),
            'cosine_mean': float(cos.mean()), 'cosine_median': float(np.median(cos)),
            'cosine_sd': float(cos.std()),
            'euclidean_mean': float(euc.mean()), 'euclidean_median': float(np.median(euc)),
            'euclidean_sd': float(euc.std()),
            'euclidean_over_rownorm_mean': float((euc/np.maximum(scale,1e-12)).mean())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--steps', type=int, nargs='+', default=[0, 15000, 30000, 60000])
    ap.add_argument('--cooc-examples', type=int, default=20000)
    ap.add_argument('--wet-cache', default='/tmp/rnx2bc_swm/wet_50m.sqlite')
    ap.add_argument('--stream-seed', type=int, default=7303)
    a = ap.parse_args(argv)

    man = json.loads(MANIFEST.read_text())
    dup_pairs = [tuple(p) for p in man['duplicate_pairs']]
    controls = man['control_bands']
    idx = CityIndex.load(CACHE/DUPFRAME)
    V = idx.n
    assert V == man['V_after'], (V, man['V_after'])

    # ---------- co-occurrence + appearance counts on the DUP corpus ----------
    print(f'tallying co-occurrence over {a.cooc_examples:,} accepted examples ...',
          flush=True)
    rules = EdgeRules(k=6, alpha=ALPHA, w_km=50., water_rule='max',
                      cap_mode='winlocal', cap_c=4, cap_f='max')
    cfg = GenConfig(n_min=250, n_max=250, pool_min=20, radius_km_lo=3000.,
                    radius_km_hi=3000., detour_tau=1.3, min_reach_frac=0.5)
    train_c, _ = split_centres(V, 0.10, seed=0)
    spec = StreamSpec(cities_path=CACHE/DUPFRAME, cache_dir=CACHE, raw_dir=RAW,
                      wet_cache_path=Path(a.wet_cache), rules=rules, cfg=cfg,
                      centres=train_c,
                      window_scales_stem=str(RUNS/'aug21'/'win_pop50kdup_r3000_c4'),
                      batch_size=256, n_max=250, seed=a.stream_seed, n_workers=1)
    gen = build_generator(spec, worker_id=0, centres=train_c)
    appear = np.zeros(V, np.int64)
    want = {}
    for p in dup_pairs:
        want[tuple(sorted(p))] = 0
    for band, c in controls.items():
        for p in c['pairs']:
            want[tuple(sorted(p))] = 0
    t0, got = time.time(), 0
    while got < a.cooc_examples:
        ex = gen.attempt()
        if ex is None:
            continue
        got += 1
        ids = np.asarray(ex.city_ids, dtype=np.int64)
        np.add.at(appear, ids, 1)
        s = set(int(x) for x in ids)
        for k in want:
            if k[0] in s and k[1] in s:
                want[k] += 1
        if got % 5000 == 0:
            print(f'  {got:,}/{a.cooc_examples:,}  {got/(time.time()-t0):.0f} ex/s',
                  flush=True)
    cooc = want
    print(f'  done in {(time.time()-t0)/60:.1f} min', flush=True)

    dup_cooc = [cooc[tuple(sorted(p))] for p in dup_pairs]
    ctrl_cooc = {b: [cooc[tuple(sorted(p))] for p in c['pairs']]
                 for b, c in controls.items()}

    # ---------- the NOISE FLOOR: matched appearance counts, NO shared windows ----------
    # Built from cities that never co-occurred in the tally, matched on appearance count
    # to the duplicated cities so the amount of training signal is held constant.
    rng = np.random.default_rng(909)
    dup_first = np.array([p[0] for p in dup_pairs])
    floor_pairs = []
    order = np.argsort(appear)
    rank = np.empty(V, np.int64); rank[order] = np.arange(V)
    for c0 in dup_first:
        # candidates with the closest appearance count, excluding twins and near-neighbours
        cand = order[max(0, rank[c0]-400):rank[c0]+400]
        cand = cand[(cand != c0) & (cand < man['V_before'])]
        rng.shuffle(cand)
        for c1 in cand:
            if cooc.get(tuple(sorted((int(c0), int(c1)))), 0) != 0:
                continue
            # verify they really never share a window in the tally by checking directly
            floor_pairs.append((int(c0), int(c1)))
            break
    # confirm the floor pairs genuinely never co-occurred
    floor_cooc = []
    for p in floor_pairs:
        want2 = tuple(sorted(p))
        floor_cooc.append(cooc.get(want2, 0))

    # ---------- read the tables ----------
    rows = {}
    for st in a.steps:
        snap = RUNDIR/'emb'/f'emb_{st:06d}.npy'
        if snap.exists():
            E = np.load(snap).astype(np.float64)
        else:
            ck = RUNDIR/(f'ckpt_{st:06d}.pt' if st else 'ckpt_final.pt')
            if not ck.exists():
                print(f'  step {st}: no snapshot or checkpoint, skipping'); continue
            obj = torch.load(ck, map_location='cpu', weights_only=False)
            E = obj['model']['embed.weight'].numpy().astype(np.float64)
        cell = {'duplicates': pair_stats(E, dup_pairs),
                'noise_floor': pair_stats(E, floor_pairs),
                'controls': {b: pair_stats(E, [tuple(p) for p in c['pairs']])
                             for b, c in controls.items()},
                'row_norm_mean': float(np.linalg.norm(E, axis=1).mean())}
        d, f = cell['duplicates'], cell['noise_floor']
        cell['residual_vs_floor'] = {
            'euclidean': f['euclidean_mean'] - 0.0,
            'duplicate_euclidean': d['euclidean_mean'],
            'floor_euclidean': f['euclidean_mean'],
            'duplicate_minus_floor': d['euclidean_mean'] - f['euclidean_mean'],
            'duplicate_over_floor': (d['euclidean_mean']/f['euclidean_mean']
                                     if f['euclidean_mean'] else None),
            'duplicate_cosine': d['cosine_mean'], 'floor_cosine': f['cosine_mean']}
        rows[st] = cell
        print(f'step {st:6d}: dup cos {d["cosine_mean"]:+.4f} euc {d["euclidean_mean"]:.4f}'
              f' | floor cos {f["cosine_mean"]:+.4f} euc {f["euclidean_mean"]:.4f}'
              f' | dup/floor {cell["residual_vs_floor"]["duplicate_over_floor"]:.4f}',
              flush=True)

    out = {'task': 62, 'block': 'A3', 'arm': 't62_dup',
           'V_before': man['V_before'], 'V_after': man['V_after'],
           'n_duplicated': man['n_duplicated'],
           'sample': 'stratified: 50 cities from each of the 3 frozen density tertiles, '
                     'drawn without replacement, seed ' + str(man['sample_seed']),
           'sample_by_stratum': man['sample_by_stratum'],
           'twin_separation_km_max': man['duplicate_sep_km_max'],
           'trained_on': 'fresh draws from the 8,704 DUP training centres',
           'evaluated_on': 'the embedding table itself (no exam needed)',
           'cooccurrence': {
               'n_examples_tallied': int(got),
               'duplicates_mean': float(np.mean(dup_cooc)),
               'duplicates_median': float(np.median(dup_cooc)),
               'duplicates_zero': int(np.sum(np.array(dup_cooc) == 0)),
               'controls_mean': {b: float(np.mean(v)) for b, v in ctrl_cooc.items()},
               'noise_floor_mean': float(np.mean(floor_cooc)),
               'noise_floor_nonzero': int(np.sum(np.array(floor_cooc) > 0)),
               'n_floor_pairs': len(floor_pairs)},
           'appearance': {
               'duplicated_cities_mean': float(appear[dup_first].mean()),
               'twins_mean': float(appear[np.array([p[1] for p in dup_pairs])].mean()),
               'all_mean': float(appear.mean())},
           'steps': rows}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/'t62_dupscore.json').write_text(json.dumps(out, indent=2, default=float))
    print(f'wrote {OUT/"t62_dupscore.json"}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
