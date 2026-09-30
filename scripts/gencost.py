#!/usr/bin/env python3
"""
Time the generator accept path at the §26h selected operating point.

pop>=50k water-aware frame (V=9,521), n=250 fixed, r=3,000 km fixed, k=6, W=50 km,
winlocal cap c=4 f=max alpha=18.9533, detour tau=1.3, min-reach 0.5.

NOTE (§28b): alpha=18.9533 is correct *for this script* and must not be "fixed" to the
production 19.0247. Alpha is code-path specific. This tool reads great-circle distances
from a dense precomputed matrix, the same path `vocab_grid.py` calibrated 18.9533 on;
`swm.generate` recomputes them per subset and calibrates to 19.0247. The training
operating point is 19.0247. Quoting either number without naming its code path is the
§26c error.

Follows swm.generate.Generator.attempt + swm.graph.build_subset_graph stage for stage,
with the winlocal cap substituted for the subset-median cap (the selected point's cap
mode, which `EdgeRules` does not yet implement) and the dense memmapped great-circle /
water matrices substituted for the per-pair haversine and the sqlite WetCache.

`--gc-mode haversine` reruns with the great-circle recomputed per subset, which is what
`build_subset_graph` does today, to price the dense-matrix dependency.
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path('/bigtemp/rnx2bc/spatial-wm')
sys.path.insert(0, str(ROOT/'src'))
RAW, CACHE, RUNS = ROOT/'data'/'raw', ROOT/'data'/'cache', ROOT/'runs'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--attempts', type=int, default=1000)
    ap.add_argument('--n', type=int, default=250)
    ap.add_argument('--radius', type=float, default=3000.)
    ap.add_argument('--k', type=int, default=6)
    ap.add_argument('--alpha', type=float, default=18.9533)  # dense-matrix path; NOT 19.0247 (§28b)
    ap.add_argument('--w-km', type=float, default=50.)
    ap.add_argument('--detour-tau', type=float, default=1.3)
    ap.add_argument('--min-reach-frac', type=float, default=0.5)
    ap.add_argument('--seed', type=int, default=220826)
    ap.add_argument('--gc-mode', choices=['dense', 'haversine'], default='dense')
    ap.add_argument('--frame', default='pop50k')
    ap.add_argument('--cap-mode', choices=['winlocal','median'], default='winlocal')
    ap.add_argument('--n-max', type=int, default=0)
    ap.add_argument('--radius-hi', type=float, default=0.)
    ap.add_argument('--out', default='')
    a = ap.parse_args()

    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra
    from swm.wetmatrix import WetMatrix
    from swm.graph import knn_union_mask, median_nn_distance, path_to
    from swm.geo import pairwise_haversine_km

    t_setup = time.perf_counter()
    FR = {'pop50k': ('cities_cities15000_wdedup_pop50000.parquet',
                     RUNS/'aug21'/'gc_pop50k.npy', RUNS/'aug19'/'wetmat_pop50k_wd.npy'),
          'pop250k': ('cities_cities15000_wdedup_pop250000.parquet',
                      None, RUNS/'aug19'/'wetmat_pop250k_wd_full.npz')}
    cf, gcp, wp = FR[a.frame]
    df = pd.read_parquet(CACHE/cf)
    V = len(df)
    latlon = df[['lat','lon']].to_numpy(np.float64)
    if gcp is not None:
        GC = np.load(gcp, mmap_mode='r')
    else:
        GC = pairwise_haversine_km(latlon).astype(np.float32)
    wmat = (np.load(wp, mmap_mode='c') if str(wp).endswith('.npy')
            else np.load(wp)['wet_max'])
    WET = WetMatrix(wmat, latlon[:,0], latlon[:,1], RAW, CACHE)
    pre = RUNS/'aug21'/f'win_{a.frame}_r3000_c4'
    POOL = np.load(str(pre)+'.pool.npy', mmap_mode='r')
    SVAL = np.load(str(pre)+'.s.npy',    mmap_mode='r')
    OFF  = np.load(str(pre)+'.offset.npy')
    from sklearn.neighbors import BallTree
    from swm.cities import _radians_latlon, EARTH_R_KM
    TREE = BallTree(_radians_latlon(df), metric='haversine') if a.radius_hi > 0 else None
    LLR = _radians_latlon(df)
    assert GC.shape == (V,V) and WET.w.shape == (V,V)
    setup_s = time.perf_counter() - t_setup

    rng = np.random.default_rng(a.seed)
    T = {kk: 0.0 for kk in ('draw','knn','capwater','dijkstra','accept','exposure','instr')}
    n_acc = 0; n_empty = 0; n_disc = 0; n_nodet = 0
    caps = []; realized = []; nlab = []; p95hop = []; maxhop = []
    nedge_cand = []; nedge_adj = []; wet_calls = []
    t_all = time.perf_counter()

    for _ in range(a.attempts):
        t0 = time.perf_counter()
        c = int(rng.integers(V))
        if a.radius_hi > 0:
            rad = float(np.exp(rng.uniform(np.log(a.radius), np.log(a.radius_hi))))
            pool = TREE.query_radius(LLR[c:c+1], r=rad/EARTH_R_KM)[0]
        else:
            pool = np.asarray(POOL[OFF[c]:OFF[c+1]])
        if len(pool) < 20:
            n_empty += 1; T['draw'] += time.perf_counter()-t0; continue
        n_t = a.n if a.n_max <= 0 else int(rng.integers(a.n, a.n_max+1))
        n = min(n_t, len(pool))
        rows = np.sort(rng.choice(pool, size=n, replace=False))
        source = int(rng.integers(n))
        T['draw'] += time.perf_counter()-t0

        t0 = time.perf_counter()
        if a.gc_mode == 'dense':
            gc = np.asarray(GC[np.ix_(rows, rows)]).astype(np.float64)
        else:
            gc = pairwise_haversine_km(latlon[rows])
        local = knn_union_mask(gc, a.k)
        np.fill_diagonal(local, False)
        med = median_nn_distance(gc)
        if a.cap_mode == 'winlocal':
            pool_s = np.asarray(SVAL[OFF[c]:OFF[c+1]])
            si = pool_s[np.searchsorted(pool, rows)].astype(np.float64)
            base = np.maximum(si[:,None], si[None,:])
        else:
            base = np.full((n, n), med)
        T['knn'] += time.perf_counter()-t0

        t0 = time.perf_counter()
        capm = a.alpha * base
        cand = local & (gc <= capm)
        np.fill_diagonal(cand, False)
        cand &= cand.T
        before = WET.lazy
        wet = WET.submatrix(rows, cand)
        wet_calls.append(WET.lazy - before)
        adj = cand & (wet <= a.w_km)
        np.fill_diagonal(adj, False)
        T['capwater'] += time.perf_counter()-t0
        t0 = time.perf_counter()
        iu, ju = np.triu_indices(n, 1)
        le = local[iu, ju]
        caps.append(float((capm[iu,ju][le]).mean()) if le.any() else np.nan)
        nedge_cand.append(int(cand.sum()//2)); nedge_adj.append(int(adj.sum()//2))
        if adj.any():
            h = gc[adj]
            p95hop.append(float(np.percentile(h,95))); maxhop.append(float(h.max()))
        T['instr'] += time.perf_counter()-t0

        t0 = time.perf_counter()
        dist, pred = dijkstra(csr_matrix(np.where(adj, gc, 0.0)), directed=False,
                              indices=source, return_predecessors=True)
        T['dijkstra'] += time.perf_counter()-t0

        t0 = time.perf_counter()
        reach = np.isfinite(dist); reach[source] = False
        ok = reach.sum() >= a.min_reach_frac*(n-1)
        if ok:
            gsrc = gc[source]
            with np.errstate(divide='ignore', invalid='ignore'):
                ratio = dist/gsrc
            ratio[source] = np.nan
            fin = ratio[np.isfinite(ratio)]
            md = float(fin.max()) if fin.size else 0.0
            ok = md >= a.detour_tau
        T['accept'] += time.perf_counter()-t0
        if not ok:
            if reach.sum() < a.min_reach_frac*(n-1): n_disc += 1
            else: n_nodet += 1
            continue

        t0 = time.perf_counter()
        counts = np.zeros(n, np.int32)
        for t in range(n):
            if t == source or not np.isfinite(dist[t]): continue
            for v in path_to(pred, source, t)[1:-1]:
                counts[v] += 1
        travel = np.where(reach, np.maximum(dist, 1.0), np.nan)
        _ = np.log(travel).astype(np.float32)
        T['exposure'] += time.perf_counter()-t0
        n_acc += 1; nlab.append(int(reach.sum()))

    wall = time.perf_counter() - t_all
    A = a.attempts
    res = dict(
        frame=a.frame, n=a.n, n_max=a.n_max, alpha=a.alpha, cap_mode=a.cap_mode,
        gc_mode=a.gc_mode, attempts=A, accepted=n_acc,
        acceptance=n_acc/A, rej_empty=n_empty, rej_disconnected=n_disc,
        rej_no_detour=n_nodet, setup_s=setup_s, wall_s=wall,
        s_per_attempt=wall/A, s_per_accepted=wall/max(1,n_acc),
        stages={kk: dict(total_s=v, s_per_attempt=v/A, pct=100*v/wall)
                for kk, v in T.items()},
        realized_cap_km_mean=float(np.nanmean(caps)),
        labels_per_accepted=float(np.mean(nlab)) if nlab else 0.,
        edges_cand_mean=float(np.mean(nedge_cand)),
        edges_adj_mean=float(np.mean(nedge_adj)),
        p95hop_mean=float(np.mean(p95hop)), maxhop_max=float(np.max(maxhop)),
        lazy_fills_total=int(WET.lazy),
        lazy_fills_per_attempt=WET.lazy/A,
        attempts_with_lazy=int(np.sum(np.array(wet_calls) > 0)),
    )
    print(json.dumps(res, indent=2))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=2))


if __name__ == '__main__':
    main()
