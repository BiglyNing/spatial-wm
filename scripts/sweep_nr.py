#!/usr/bin/env python3
"""
Tasks 10, 10a and 13 -- the (n x radius) sweep, run on the water-aware dedup frame.

  python3 scripts/sweep_nr.py --cities <parquet> --wetmat runs/aug19/wetmat_*.npz \
      --tag t10 --attempts 8000 --workers 38

Every cell draws paired: one window, one subset, one source, solved twice -- once at the
corpus water budget and once at W = infinity, with nothing else changed. That pairing is
what makes the selection metric a decomposition rather than two separate runs:

    water-attributable share = 1 - (rejections at W = inf) / (rejections at W = 50)

`n` is a fixed subset size per cell, not the 20-60 range the corpus draws from, and
`radius` is a fixed window radius, not the log-uniform 1500-6000 km range. A sweep over
distributions would confound the cell with its own spread; the corpus regime is
recovered as a mixture of cells, not as one of them.

Co-draw probability (10a) is measured, not derived. For each attempt a uniform
subsample of the pool is taken, its within-subsample pairs are histogrammed by
separation, and the same pairs are histogrammed again restricted to those that landed
in the drawn subset. The ratio estimates P(both drawn | both eligible, both in window)
without assuming the draw is exchangeable, and the subsample keeps it O(300^2) instead
of O(pool^2).
"""
from __future__ import annotations
import argparse, json, os, subprocess, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
RAW, CACHE, RUNS = ROOT/"data"/"raw", ROOT/"data"/"cache", ROOT/"runs"
OUT = RUNS/"aug19"

# separation bands, km. The first three are where co-draw actually varies; the tail is
# there so the curve is reported over the whole window rather than truncated.
BANDS = np.array([0., 25., 50., 100., 200., 400., 800., 1600., 3200., 20000.])
DETOUR_EDGES = np.array([1.0, 1.05, 1.1, 1.2, 1.3, 1.5, 2.0, 3.0, 5.0, 1e9])
STATUS = {"accept": 0, "empty_window": 1, "disconnected": 2, "no_detour": 3}


# --------------------------------------------------------------------------
def knn_union(gc, k):
    n = len(gc)
    d = gc.copy(); np.fill_diagonal(d, np.inf)
    kk = min(k, n - 1)
    idx = np.argpartition(d, kk - 1, axis=1)[:, :kk]
    m = np.zeros((n, n), bool)
    m[np.arange(n)[:, None], idx] = True
    return m | m.T


def s_local(gc, c):
    """Mean distance from each drawn point to its `c` nearest *drawn* neighbours."""
    d = gc.copy(); np.fill_diagonal(d, np.inf)
    cc = max(1, min(c, len(gc) - 1))
    return np.partition(d, cc - 1, axis=1)[:, :cc].mean(axis=1)


def s_window(pool_tree, ll_rows, c):
    """
    Mean distance from each drawn point to its `c` nearest neighbours *in the window
    pool*, not in the drawn subset.

    This is the winmed idea (§19i) applied per edge instead of per subset. Because the
    pool is fixed by (centre, radius), the statistic does not move when n changes -- so
    the cap stops tracking the subset's own density and the n-treadmill of §20c is cut
    at the source. The drawn points are themselves in the pool, so the first returned
    neighbour is self and is dropped.
    """
    from swm.cities import EARTH_R_KM
    kq = min(c + 1, pool_tree.get_arrays()[0].shape[0])
    d, _ = pool_tree.query(ll_rows, k=kq)
    return d[:, 1:].mean(axis=1) * EARTH_R_KM


def f_matrix(s, f):
    if f == "geo":
        return np.sqrt(np.outer(s, s))
    if f == "arith":
        return 0.5 * (s[:, None] + s[None, :])
    if f == "min":
        return np.minimum(s[:, None], s[None, :])
    if f == "max":
        return np.maximum(s[:, None], s[None, :])
    raise ValueError(f)


def median_nn(gc):
    d = gc.copy(); np.fill_diagonal(d, np.inf)
    return float(np.median(d.min(axis=1)))


def solve(adj, gc, source):
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra
    w = np.where(adj, gc, 0.0)
    d = dijkstra(csr_matrix(w), directed=False, indices=source)
    return d


def worker(args) -> None:
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    from sklearn.neighbors import BallTree
    from swm.cities import _radians_latlon, EARTH_R_KM
    from swm.geo import pairwise_haversine_km

    df = pd.read_parquet(args.cities)
    V = len(df)
    latlon = df[["lat", "lon"]].to_numpy(np.float64)
    ll_rad = _radians_latlon(df)
    tree = BallTree(ll_rad, metric="haversine")
    from swm.wetmatrix import WetMatrix
    WET = WetMatrix(np.load(args.wetmat)["wet_max"],
                    latlon[:, 0], latlon[:, 1], RAW, CACHE)
    GC = pairwise_haversine_km(latlon).astype(np.float32)
    assert WET.w.shape == (V, V), "wet matrix does not match the vocabulary"

    rng = np.random.default_rng(args.seed)
    N = args.attempts
    nb, nd = len(BANDS) - 1, len(DETOUR_EDGES) - 1

    R = dict(
        status_w=np.zeros(N, np.int8), status_i=np.zeros(N, np.int8),
        reach_w=np.full(N, np.nan, np.float32), reach_i=np.full(N, np.nan, np.float32),
        lcc_w=np.full(N, np.nan, np.float32), lcc_i=np.full(N, np.nan, np.float32),
        ncomp_w=np.zeros(N, np.int16), ncomp_i=np.zeros(N, np.int16),
        det_w=np.full(N, np.nan, np.float32), det_i=np.full(N, np.nan, np.float32),
        maxhop=np.full(N, np.nan, np.float32), p95hop=np.full(N, np.nan, np.float32),
        mednn=np.full(N, np.nan, np.float32), cap=np.full(N, np.nan, np.float32),
        capspread=np.full(N, np.nan, np.float32),
        pool=np.zeros(N, np.int32), nsub=np.zeros(N, np.int16),
        centre=np.zeros(N, np.int32), radius=np.full(N, np.nan, np.float32),
        nedge_cand=np.zeros(N, np.int32), nedge_w=np.zeros(N, np.int32),
        excess_w=np.full(N, np.nan, np.float64),
        excess_i=np.full(N, np.nan, np.float64),
    )
    # accumulators
    codraw_num = np.zeros(nb, np.int64)        # pairs in subsample AND both drawn
    codraw_den = np.zeros(nb, np.int64)        # pairs in subsample
    cov_lab = np.zeros(nb, np.int64)           # labelled source-target pairs, accepted
    cov_drawn = np.zeros(nb, np.int64)         # drawn source-target pairs, accepted
    cov_drawn_all = np.zeros(nb, np.int64)     # drawn source-target pairs, all attempts
    det_hist_w = np.zeros(nd, np.int64)
    det_hist_i = np.zeros(nd, np.int64)
    hop_bins = np.zeros(nb, np.int64)
    t0 = time.time()

    for a in range(N):
        c = int(rng.integers(V))
        R["centre"][a] = c
        # A cell is a fixed (n, radius) by default. The optional upper bounds exist
        # only to reproduce the corpus regime -- n uniform in [n, n_max], radius
        # log-uniform in [radius, radius_hi] -- as a validation arm.
        rad = (args.radius if args.radius_hi <= 0 else
               float(np.exp(rng.uniform(np.log(args.radius), np.log(args.radius_hi)))))
        R["radius"][a] = rad
        pool = tree.query_radius(ll_rad[c:c+1], r=rad / EARTH_R_KM)[0]
        R["pool"][a] = len(pool)
        if len(pool) < args.n_min:
            R["status_w"][a] = R["status_i"][a] = STATUS["empty_window"]
            continue
        n_t = (args.n if args.n_max <= 0 else
               int(rng.integers(args.n, args.n_max + 1)))
        n = min(n_t, len(pool))
        rows = np.sort(rng.choice(pool, size=n, replace=False))
        R["nsub"][a] = n

        # ---- 10a: co-draw, measured on an independent uniform subsample of the pool
        s = pool if len(pool) <= args.codraw_sub else \
            rng.choice(pool, size=args.codraw_sub, replace=False)
        if len(s) >= 2:
            gsub = GC[np.ix_(s, s)]
            iu, ju = np.triu_indices(len(s), 1)
            dsub = gsub[iu, ju]
            bidx = np.digitize(dsub, BANDS) - 1
            bidx = np.clip(bidx, 0, nb - 1)
            inset = np.isin(s, rows)
            both = inset[iu] & inset[ju]
            codraw_den += np.bincount(bidx, minlength=nb)
            codraw_num += np.bincount(bidx[both], minlength=nb)

        gc = GC[np.ix_(rows, rows)].astype(np.float64)
        med = median_nn(gc)
        R["mednn"][a] = med
        if args.cap_mode == "median":
            capm = np.full((n, n), args.alpha * med)
        elif args.cap_mode == "local":
            capm = args.alpha * f_matrix(s_local(gc, args.cap_c), args.cap_f)
        elif args.cap_mode == "winlocal":
            ptree = BallTree(ll_rad[pool], metric="haversine")
            capm = args.alpha * f_matrix(s_window(ptree, ll_rad[rows], args.cap_c),
                                         args.cap_f)
        else:
            raise ValueError(args.cap_mode)
        local = knn_union(gc, args.k)
        np.fill_diagonal(local, False)
        # realized cap is reported over the *locality* edges the cap adjudicates, which
        # is the only quantity comparable across cap definitions (alpha and the
        # reference statistic are confounded; see §20f)
        iu, ju = np.triu_indices(n, 1)
        le = local[iu, ju]
        R["cap"][a] = float(capm[iu, ju][le].mean()) if le.any() else np.nan
        R["capspread"][a] = (float(np.percentile(capm[iu, ju][le], 95) /
                                   max(np.percentile(capm[iu, ju][le], 5), 1e-9))
                             if le.sum() > 4 else np.nan)
        cand = local & (gc <= capm)
        np.fill_diagonal(cand, False)
        cand &= cand.T
        wet = WET.submatrix(rows, cand)
        adj_w = cand & (wet <= args.w_km)
        adj_i = cand
        R["nedge_cand"][a] = int(cand.sum() // 2)
        R["nedge_w"][a] = int(adj_w.sum() // 2)
        if adj_w.any():
            hops = gc[adj_w]
            R["maxhop"][a] = hops.max(); R["p95hop"][a] = np.percentile(hops, 95)
            hb = np.clip(np.digitize(gc[np.triu(adj_w)], BANDS) - 1, 0, nb - 1)
            hop_bins += np.bincount(hb, minlength=nb)

        # source-independent component structure
        for key, adj in (("w", adj_w), ("i", adj_i)):
            nc, comp = connected_components(csr_matrix(adj), directed=False)
            R[f"ncomp_{key}"][a] = nc
            R[f"lcc_{key}"][a] = np.bincount(comp).max() / n

        source = int(rng.integers(n))
        d_w = solve(adj_w, gc, source)
        d_i = solve(adj_i, gc, source)
        gsrc = gc[source]
        band_src = np.clip(np.digitize(gsrc, BANDS) - 1, 0, nb - 1)
        band_src[source] = -1

        for key, d in (("w", d_w), ("i", d_i)):
            rr = np.isfinite(d); rr[source] = False
            R[f"reach_{key}"][a] = rr.sum() / max(1, n - 1)
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = d / gsrc
            ratio[source] = np.nan
            fin = ratio[np.isfinite(ratio)]
            md = float(fin.max()) if fin.size else 0.0
            R[f"det_{key}"][a] = md
            ok = rr & (d >= args.min_reach_frac * 0)   # all reachable
            st = (STATUS["accept"] if (rr.sum() >= args.min_reach_frac * (n - 1)
                                       and md >= args.detour_tau)
                  else STATUS["disconnected"] if rr.sum() < args.min_reach_frac * (n - 1)
                  else STATUS["no_detour"])
            R[f"status_{key}"][a] = st

        # Task 13: detour excess that survives removing water, on the pairs both
        # solutions label. r_inf <= r_w by construction (W=inf only adds edges).
        both = np.isfinite(d_w) & np.isfinite(d_i)
        both[source] = False
        if both.any():
            ew = (d_w[both] / gsrc[both] - 1.0)
            ei = (d_i[both] / gsrc[both] - 1.0)
            R["excess_w"][a] = float(ew.sum()); R["excess_i"][a] = float(ei.sum())
            det_hist_w += np.histogram(d_w[both] / gsrc[both], DETOUR_EDGES)[0]
            det_hist_i += np.histogram(d_i[both] / gsrc[both], DETOUR_EDGES)[0]

        drawn_b = band_src[band_src >= 0]
        cov_drawn_all += np.bincount(drawn_b, minlength=nb)
        if R["status_w"][a] == STATUS["accept"]:
            rr = np.isfinite(d_w); rr[source] = False
            cov_drawn += np.bincount(drawn_b, minlength=nb)
            cov_lab += np.bincount(band_src[rr], minlength=nb)

        if a and a % 2000 == 0:
            print(f"  [w{args.worker}] {a}/{N} {a/(time.time()-t0):.0f}/s", flush=True)

    el = time.time() - t0
    np.savez_compressed(args.out, codraw_num=codraw_num, codraw_den=codraw_den,
                        cov_lab=cov_lab, cov_drawn=cov_drawn,
                        cov_drawn_all=cov_drawn_all, det_hist_w=det_hist_w,
                        det_hist_i=det_hist_i, hop_bins=hop_bins,
                        elapsed_s=np.array([el]), bands=BANDS,
                        detour_edges=DETOUR_EDGES, **R)
    print(f"  [w{args.worker}] done {el/60:.1f}m", flush=True)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cities", required=True)
    p.add_argument("--wetmat", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--radius", type=float, required=True)
    p.add_argument("--attempts", type=int, default=8000)
    p.add_argument("--workers", type=int, default=38)
    p.add_argument("--seed", type=int, default=190826)
    p.add_argument("--k", type=int, default=6)
    p.add_argument("--alpha", type=float, default=3.0)
    p.add_argument("--cap-mode", choices=["median", "local", "winlocal"],
                   default="median",
                   help="median: alpha x subset median NN (current). "
                        "local: per-edge, s from the c nearest drawn neighbours. "
                        "winlocal: per-edge, s from the c nearest neighbours in the "
                        "window pool -- independent of n by construction.")
    p.add_argument("--cap-c", type=int, default=4)
    p.add_argument("--cap-f", choices=["geo", "arith", "min", "max"], default="max")
    p.add_argument("--w-km", type=float, default=50.0)
    p.add_argument("--n-min", type=int, default=20)
    p.add_argument("--min-reach-frac", type=float, default=0.5)
    p.add_argument("--detour-tau", type=float, default=1.3)
    p.add_argument("--codraw-sub", type=int, default=300)
    p.add_argument("--n-max", type=int, default=0,
                   help="validation arm: draw n uniformly in [n, n_max]")
    p.add_argument("--radius-hi", type=float, default=0.0,
                   help="validation arm: radius log-uniform in [radius, radius_hi]")
    p.add_argument("--worker", type=int, default=None, help=argparse.SUPPRESS)
    p.add_argument("--out", default=None, help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if args.worker is not None:
        worker(args); return 0

    outdir = OUT/"sweep"; outdir.mkdir(parents=True, exist_ok=True)
    (ROOT/"logs"/"aug19").mkdir(parents=True, exist_ok=True)
    per = -(-args.attempts // args.workers)
    outs = [outdir/f"{args.tag}_w{w}.npz" for w in range(args.workers)]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    procs = []
    t0 = time.time()
    for w in range(args.workers):
        cmd = [sys.executable, "-u", str(Path(__file__).resolve()),
               "--worker", str(w), "--out", str(outs[w]), "--tag", args.tag,
               "--cities", args.cities, "--wetmat", args.wetmat,
               "--n", str(args.n), "--radius", str(args.radius),
               "--attempts", str(per), "--seed", str(args.seed + 7919*(w+1)),
               "--k", str(args.k), "--alpha", str(args.alpha),
               "--w-km", str(args.w_km), "--n-min", str(args.n_min),
               "--min-reach-frac", str(args.min_reach_frac),
               "--detour-tau", str(args.detour_tau),
               "--codraw-sub", str(args.codraw_sub), "--cap-mode", args.cap_mode,
               "--cap-c", str(args.cap_c), "--cap-f", args.cap_f,
               "--n-max", str(args.n_max), "--radius-hi", str(args.radius_hi)]
        log = open(ROOT/"logs"/"aug19"/f"sw_{args.tag}_p{w}.log", "w")
        procs.append(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                      env=env))
    bad = [w for w, pr in enumerate(procs) if pr.wait() != 0]
    if bad:
        raise SystemExit(f"workers {bad} failed -- logs/aug19/sw_{args.tag}_p*.log")
    print(f"{args.tag}: {args.attempts:,} attempts in {(time.time()-t0)/60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
