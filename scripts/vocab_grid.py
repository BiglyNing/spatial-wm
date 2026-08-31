#!/usr/bin/env python3
"""
Tasks 25 and 26 -- the (n x vocabulary) grid, structural half.

  python3 scripts/vocab_grid.py --precompute --cities <parquet> --tag pop50k --radius 3000
  python3 scripts/vocab_grid.py --tag g_n100_pop50k --cities <parquet> \
      --wetmat runs/aug19/wetmat_pop50k_wd.npy --windows runs/aug21/win_pop50k_r3000_c4 \
      --n 100 --radius 3000 --cap-mode winlocal --alphas 1.0 2.0 3.0 3.801 6.0

Why this exists rather than another `sweep_nr.py` invocation:

  1. **Cap generosity is swept inside the draw.** §23a fixed the selection metric as
     "water-attributable share subject to p95 hop <= 682 km and longest hop <= 3,192 km",
     which means the cap has to be tuned per cell until the hop budget is met -- reading
     the share off a single alpha measures the alpha, not the cell. Every alpha here sees
     the *same* window, subset and source, so the curve within a cell is paired and the
     comparison across alphas carries no draw noise.

  2. **Vocabulary size moves the `winlocal` cap.** s_i is the mean distance to the c
     nearest cities *in the window pool*, so it shrinks as ~1/sqrt(V). Holding alpha at
     the 3.801 calibrated on pop>=250k would hand a 3.3x tighter cap to pop>=15k and
     charge the difference to "vocabulary". Sweeping alpha and reporting the realized cap
     in km is the §23a-sanctioned way out; alpha is never compared across frames.

  3. **Large frames need memmapped matrices.** pop>=15k is 23,147 cities, so the
     great-circle and water matrices are 2.1 GB each; forty workers each materialising
     their own copy is 170 GB. Both are read from `.npy` via mmap, so the page cache is
     shared. The water matrix is opened copy-on-write because `WetMatrix` memoises its
     lazy tail into the array.

NOTE (provenance): like `sweep_nr.py` and `label_memorisation.py` this **reimplements**
the generator accept path (`swm.generate.Generator.attempt` + `swm.graph.build_subset_graph`)
rather than invoking the pipeline -- it needs the dense water matrix and per-attempt
bookkeeping the `Generator` does not expose. `--selfcheck` reproduces the published
corpus-regime cell (`val_wd` / `t15_k6`, §21g: acceptance 19.50%, water share 18.23%,
p95 hop 682 km, longest hop 3,192 km, largest component 0.468, realized cap 733 km).

Conventions copied exactly from `sweep_nr.py` so the numbers stay comparable:
  - p95 hop  = mean over attempts of that attempt's p95 admitted hop (all attempts with
               at least one admitted edge, not only accepted ones).
  - longest  = max over attempts of that attempt's longest admitted hop. This is an
               extreme-value statistic, so cells are run at 72,000 attempts to match the
               attempt count of the published cells the thresholds came from.
  - water share = 1 - (disconnection rejections at W=inf) / (disconnection rejections at
               W=50), on paired draws.
  - co-draw  = measured on an independent uniform subsample of each window's pool, drawn
               from a *separate* RNG stream so the main draw sequence is untouched.
"""
from __future__ import annotations
import argparse, json, os, subprocess, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
RAW, CACHE, RUNS = ROOT/"data"/"raw", ROOT/"data"/"cache", ROOT/"runs"
OUT = RUNS/"aug21"
STATUS = {"accept": 0, "empty_window": 1, "disconnected": 2, "no_detour": 3}
BANDS = np.array([0., 25., 50., 100., 200., 400., 800., 1600., 3200., 20000.])


def knn_union(gc, k):
    n = len(gc)
    d = gc.copy(); np.fill_diagonal(d, np.inf)
    kk = min(k, n - 1)
    idx = np.argpartition(d, kk - 1, axis=1)[:, :kk]
    m = np.zeros((n, n), bool)
    m[np.arange(n)[:, None], idx] = True
    return m | m.T


def median_nn(gc):
    d = gc.copy(); np.fill_diagonal(d, np.inf)
    return float(np.median(d.min(axis=1)))


# --------------------------------------------------------------------------
def load_gc(cities, gcmat):
    """Great-circle matrix, memmapped when a .npy has been built for the frame."""
    if gcmat and Path(gcmat).exists():
        return np.load(gcmat, mmap_mode="r")
    from swm.geo import pairwise_haversine_km
    df = pd.read_parquet(cities)
    return pairwise_haversine_km(df[["lat", "lon"]].to_numpy(np.float64)).astype(np.float32)


def load_wet(path):
    """`.npy` -> copy-on-write memmap (WetMatrix memoises into it); `.npz` -> in core."""
    p = Path(path)
    return np.load(p, mmap_mode="c") if p.suffix == ".npy" else np.load(p)["wet_max"]


def load_windows(prefix):
    """The per-centre pool/s table as three memmapped arrays."""
    pre = Path(prefix)
    return (np.load(pre.with_suffix(".pool.npy"), mmap_mode="r"),
            np.load(pre.with_suffix(".s.npy"), mmap_mode="r"),
            np.load(pre.with_suffix(".offset.npy")))


# --------------------------------------------------------------------------
# window precompute -- s_i depends only on (city, centre, radius, c), never on the draw
# --------------------------------------------------------------------------
def precompute_shard(args) -> None:
    from sklearn.neighbors import BallTree
    from swm.cities import _radians_latlon, EARTH_R_KM
    df = pd.read_parquet(args.cities)
    ll_rad = _radians_latlon(df)
    tree = BallTree(ll_rad, metric="haversine")
    V = len(df)
    lo = args.worker * ((V + args.workers - 1) // args.workers)
    hi = min(V, lo + (V + args.workers - 1) // args.workers)
    pools, svals, sizes = [], [], []
    t0 = time.time()
    for c in range(lo, hi):
        pool = np.sort(tree.query_radius(ll_rad[c:c+1], r=args.radius / EARTH_R_KM)[0])
        if len(pool) >= 2:
            pt = BallTree(ll_rad[pool], metric="haversine")
            kq = min(args.cap_c + 1, len(pool))
            d, _ = pt.query(ll_rad[pool], k=kq)
            s = d[:, 1:].mean(axis=1) * EARTH_R_KM
        else:
            s = np.zeros(len(pool))
        pools.append(pool.astype(np.int32)); svals.append(s.astype(np.float32))
        sizes.append(len(pool))
        if (c - lo) % 500 == 0:
            print(f"  [w{args.worker}] {c-lo}/{hi-lo} {time.time()-t0:.0f}s", flush=True)
    np.savez(args.out, pool=np.concatenate(pools) if pools else np.zeros(0, np.int32),
             s=np.concatenate(svals) if svals else np.zeros(0, np.float32),
             sizes=np.asarray(sizes, np.int64), lo=np.array([lo]), hi=np.array([hi]))


def precompute(args) -> int:
    V = len(pd.read_parquet(args.cities))
    OUT.mkdir(parents=True, exist_ok=True)
    (ROOT/"logs"/"aug22").mkdir(parents=True, exist_ok=True)
    shards = [OUT/f"_win_{args.tag}_w{w}.npz" for w in range(args.workers)]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1")
    procs = []
    t0 = time.time()
    for w in range(args.workers):
        cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "--precompute",
               "--worker", str(w), "--workers", str(args.workers),
               "--out", str(shards[w]), "--cities", args.cities,
               "--radius", str(args.radius), "--cap-c", str(args.cap_c),
               "--tag", args.tag]
        log = open(ROOT/"logs"/"aug22"/f"win_{args.tag}_p{w}.log", "w")
        procs.append(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env))
    bad = [w for w, pr in enumerate(procs) if pr.wait() != 0]
    if bad:
        raise SystemExit(f"precompute workers {bad} failed")
    pool, s, sizes = [], [], []
    for f in shards:
        z = np.load(f)
        pool.append(z["pool"]); s.append(z["s"]); sizes.append(z["sizes"])
        f.unlink()
    pool = np.concatenate(pool); s = np.concatenate(s); sizes = np.concatenate(sizes)
    assert len(sizes) == V, (len(sizes), V)
    off = np.r_[0, np.cumsum(sizes)].astype(np.int64)
    pre = OUT/f"win_{args.tag}_r{int(args.radius)}_c{args.cap_c}"
    np.save(str(pre) + ".pool.npy", pool)
    np.save(str(pre) + ".s.npy", s)
    np.save(str(pre) + ".offset.npy", off)
    print(f"wrote {pre}.*.npy  V={V:,} entries={len(pool):,} "
          f"pools: median {np.median(sizes):.0f} p95 {np.percentile(sizes,95):.0f} "
          f"max {sizes.max()}  {(time.time()-t0)/60:.1f} min")
    return 0


# --------------------------------------------------------------------------
def worker(args) -> None:
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra, connected_components
    from sklearn.neighbors import BallTree
    from swm.cities import _radians_latlon, EARTH_R_KM
    from swm.wetmatrix import WetMatrix

    df = pd.read_parquet(args.cities)
    V = len(df)
    latlon = df[["lat", "lon"]].to_numpy(np.float64)
    ll_rad = _radians_latlon(df)
    tree = BallTree(ll_rad, metric="haversine")
    WET = WetMatrix(load_wet(args.wetmat), latlon[:, 0], latlon[:, 1], RAW, CACHE)
    GC = load_gc(args.cities, args.gcmat)
    assert WET.w.shape == (V, V), (WET.w.shape, V)
    assert GC.shape == (V, V), (GC.shape, V)

    WIN = load_windows(args.windows) if args.windows else None
    alphas = np.asarray(args.alphas, np.float64)
    A = len(alphas)

    rng = np.random.default_rng(args.seed)
    rng_cd = np.random.default_rng(args.seed ^ 0x5BF03635)   # co-draw only
    N = args.attempts
    nb = len(BANDS) - 1

    R = dict(
        status_w=np.zeros((A, N), np.int8), status_i=np.zeros((A, N), np.int8),
        lcc_w=np.full((A, N), np.nan, np.float32),
        lcc_i=np.full((A, N), np.nan, np.float32),
        reach_w=np.full((A, N), np.nan, np.float32),
        p95hop=np.full((A, N), np.nan, np.float32),
        maxhop=np.full((A, N), np.nan, np.float32),
        cap=np.full((A, N), np.nan, np.float32),
        nlab=np.zeros((A, N), np.int32),          # labelled targets, accepted only
        nedge_w=np.zeros((A, N), np.int32),
        nedge_cand=np.zeros((A, N), np.int32),
        excess_w=np.full((A, N), np.nan, np.float64),
        excess_i=np.full((A, N), np.nan, np.float64),
        det_w=np.full((A, N), np.nan, np.float32),
        det_i=np.full((A, N), np.nan, np.float32),
    )
    pool_sz = np.zeros(N, np.int32); nsub = np.zeros(N, np.int16)
    mednn = np.full(N, np.nan, np.float32)
    # p95/p5 of the cap across the locality edges of one subset -- alpha-free, so it is
    # a property of the reference statistic alone. §21e reported 1.00 for the subset
    # median cap and 4-15 for `winlocal`; a denser vocabulary resolves density contrast
    # better, so this is the diagnostic for whether the cap becomes *more* locally
    # adaptive as V grows rather than merely tighter.
    capspread = np.full(N, np.nan, np.float32)
    codraw_num = np.zeros(nb, np.int64); codraw_den = np.zeros(nb, np.int64)
    n_local_edges = 0
    # Task 30: labelled-pair coverage by source-target separation band, on accepted
    # examples, at the *first* alpha only (the ladder's rungs are not separate corpora).
    cov_lab = np.zeros(nb, np.int64); cov_drawn = np.zeros(nb, np.int64)
    # Task 31: the full wet_max distribution over admitted edges, and the widest
    # admitted crossing with its endpoints, so "the loosened cap does not open the
    # ocean" is a measurement rather than an assurance.
    WET_EDGES = np.array([0., 1., 2., 5., 10., 20., 30., 40., 50., 1e9])
    wet_hist = np.zeros(len(WET_EDGES) - 1, np.int64)
    widest = [0.0, -1, -1]
    t0 = time.time()

    for a in range(N):
        c = int(rng.integers(V))
        rad = (args.radius if args.radius_hi <= 0 else
               float(np.exp(rng.uniform(np.log(args.radius), np.log(args.radius_hi)))))
        if WIN is not None and args.radius_hi <= 0:
            pool = np.asarray(WIN[0][WIN[2][c]:WIN[2][c+1]])
        else:
            pool = tree.query_radius(ll_rad[c:c+1], r=rad / EARTH_R_KM)[0]
        pool_sz[a] = len(pool)
        if len(pool) < args.n_min:
            R["status_w"][:, a] = R["status_i"][:, a] = STATUS["empty_window"]
            continue
        n_t = args.n if args.n_max <= 0 else int(rng.integers(args.n, args.n_max + 1))
        n = min(n_t, len(pool))
        rows = np.sort(rng.choice(pool, size=n, replace=False))
        nsub[a] = n
        # `--rng-compat` reproduces sweep_nr.py's draw *order* exactly -- co-draw
        # subsample from the main stream here, source after the graph build -- so the
        # two implementations can be compared attempt by attempt rather than in
        # distribution. It is a validation switch only; the grid runs without it,
        # because taking the co-draw sample off a separate stream is what lets the
        # multi-alpha loop stay paired with `label_memorisation.py`'s draws.
        if not args.rng_compat:
            source = int(rng.integers(n))

        # ---- co-draw, on an independent uniform subsample of the pool
        cdrng = rng if args.rng_compat else rng_cd
        s_ = (pool if len(pool) <= args.codraw_sub else
              cdrng.choice(pool, size=args.codraw_sub, replace=False))
        if len(s_) >= 2:
            gsub = np.asarray(GC[np.ix_(s_, s_)])
            iu, ju = np.triu_indices(len(s_), 1)
            bidx = np.clip(np.digitize(gsub[iu, ju], BANDS) - 1, 0, nb - 1)
            inset = np.isin(s_, rows)
            both = inset[iu] & inset[ju]
            codraw_den += np.bincount(bidx, minlength=nb)
            codraw_num += np.bincount(bidx[both], minlength=nb)

        gc = np.asarray(GC[np.ix_(rows, rows)]).astype(np.float64)
        local = knn_union(gc, args.k)
        np.fill_diagonal(local, False)
        iu, ju = np.triu_indices(n, 1)
        le = local[iu, ju]
        n_local_edges += int(le.sum())
        mednn[a] = med = median_nn(gc)

        if args.cap_mode == "median":
            base = np.full((n, n), med)
        elif args.cap_mode == "winlocal":
            pool_s = np.asarray(WIN[1][WIN[2][c]:WIN[2][c+1]])
            si = pool_s[np.searchsorted(pool, rows)].astype(np.float64)
            base = np.maximum(si[:, None], si[None, :])
        elif args.cap_mode == "none":
            base = np.full((n, n), np.inf)
        else:
            raise ValueError(args.cap_mode)
        base_le = base[iu, ju][le]
        base_mean = float(base_le.mean()) if le.any() else np.nan
        if le.sum() > 4 and np.isfinite(base_mean):
            capspread[a] = float(np.percentile(base_le, 95)
                                 / max(np.percentile(base_le, 5), 1e-9))

        if args.rng_compat:
            source = int(rng.integers(n))
        gsrc = gc[source]
        for ai, alpha in enumerate(alphas):
            capm = base if args.cap_mode == "none" else alpha * base
            R["cap"][ai, a] = base_mean if args.cap_mode == "none" else alpha * base_mean
            cand = local & (gc <= capm)
            np.fill_diagonal(cand, False)
            cand &= cand.T
            wet = WET.submatrix(rows, cand)
            adj_w = cand & (wet <= args.w_km)
            adj_i = cand
            R["nedge_cand"][ai, a] = int(cand.sum() // 2)
            R["nedge_w"][ai, a] = int(adj_w.sum() // 2)
            if ai == 0 and adj_w.any():
                wv = wet[np.triu(adj_w, 1)]
                wet_hist += np.histogram(wv, WET_EDGES)[0]
                if wv.size and wv.max() > widest[0]:
                    iu2, ju2 = np.where(np.triu(adj_w, 1))
                    t = int(np.argmax(wv))
                    widest = [float(wv[t]), int(rows[iu2[t]]), int(rows[ju2[t]])]
            if adj_w.any():
                h = gc[adj_w]
                R["p95hop"][ai, a] = np.percentile(h, 95)
                R["maxhop"][ai, a] = h.max()
            for key, adj in (("w", adj_w), ("i", adj_i)):
                nc, comp = connected_components(csr_matrix(adj), directed=False)
                R[f"lcc_{key}"][ai, a] = np.bincount(comp).max() / n
            d_w = dijkstra(csr_matrix(np.where(adj_w, gc, 0.0)), directed=False,
                           indices=source)
            d_i = dijkstra(csr_matrix(np.where(adj_i, gc, 0.0)), directed=False,
                           indices=source)
            for key, d in (("w", d_w), ("i", d_i)):
                rr = np.isfinite(d); rr[source] = False
                with np.errstate(divide="ignore", invalid="ignore"):
                    ratio = d / gsrc
                ratio[source] = np.nan
                fin = ratio[np.isfinite(ratio)]
                md = float(fin.max()) if fin.size else 0.0
                R[f"det_{key}"][ai, a] = md
                st = (STATUS["accept"]
                      if (rr.sum() >= args.min_reach_frac * (n - 1)
                          and md >= args.detour_tau)
                      else STATUS["disconnected"]
                      if rr.sum() < args.min_reach_frac * (n - 1)
                      else STATUS["no_detour"])
                R[f"status_{key}"][ai, a] = st
                if key == "w":
                    R["reach_w"][ai, a] = rr.sum() / max(1, n - 1)
                    if st == STATUS["accept"]:
                        R["nlab"][ai, a] = int(rr.sum())
                        if ai == 0:
                            bs = np.clip(np.digitize(gsrc, BANDS) - 1, 0, nb - 1)
                            bs[source] = -1
                            cov_drawn += np.bincount(bs[bs >= 0], minlength=nb)
                            cov_lab += np.bincount(bs[rr], minlength=nb)
            both = np.isfinite(d_w) & np.isfinite(d_i); both[source] = False
            if both.any():
                R["excess_w"][ai, a] = float((d_w[both] / gsrc[both] - 1.0).sum())
                R["excess_i"][ai, a] = float((d_i[both] / gsrc[both] - 1.0).sum())

        if a and a % 200 == 0:
            print(f"  [w{args.worker}] {a}/{N} {a/(time.time()-t0):.1f}/s", flush=True)

    np.savez_compressed(args.out, alphas=alphas, bands=BANDS,
                        codraw_num=codraw_num, codraw_den=codraw_den,
                        pool_sz=pool_sz, nsub=nsub, mednn=mednn,
                        capspread=capspread,
                        cov_lab=cov_lab, cov_drawn=cov_drawn,
                        wet_hist=wet_hist, wet_edges=WET_EDGES,
                        widest=np.asarray(widest, np.float64),
                        n_local_edges=np.array([n_local_edges]),
                        lazy=np.array([WET.lazy]),
                        elapsed_s=np.array([time.time() - t0]), **R)
    print(f"  [w{args.worker}] done {(time.time()-t0)/60:.1f}m lazy={WET.lazy}",
          flush=True)


# --------------------------------------------------------------------------
def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cities",
                   default=str(CACHE/"cities_cities15000_wdedup_pop250000.parquet"))
    p.add_argument("--wetmat", default=str(RUNS/"aug19"/"wetmat_pop250k_wd_full.npz"))
    p.add_argument("--gcmat", default="")
    p.add_argument("--windows", default="")
    p.add_argument("--precompute", action="store_true")
    p.add_argument("--tag", default="")
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--n-max", type=int, default=0)
    p.add_argument("--radius", type=float, default=3000.)
    p.add_argument("--radius-hi", type=float, default=0.)
    p.add_argument("--alphas", type=float, nargs="+", default=[3.0])
    p.add_argument("--attempts", type=int, default=72000)
    p.add_argument("--workers", type=int, default=40)
    p.add_argument("--seed", type=int, default=220826)
    p.add_argument("--k", type=int, default=6)
    p.add_argument("--cap-mode", choices=["none", "median", "winlocal"],
                   default="winlocal")
    p.add_argument("--cap-c", type=int, default=4)
    p.add_argument("--w-km", type=float, default=50.)
    p.add_argument("--n-min", type=int, default=20)
    p.add_argument("--codraw-sub", type=int, default=300)
    p.add_argument("--rng-compat", action="store_true",
                   help="validation only: consume the RNG in sweep_nr.py's order")
    p.add_argument("--min-reach-frac", type=float, default=0.5)
    p.add_argument("--detour-tau", type=float, default=1.3)
    p.add_argument("--worker", type=int, default=None, help=argparse.SUPPRESS)
    p.add_argument("--out", default=None, help=argparse.SUPPRESS)
    args = p.parse_args(argv)

    if args.precompute and args.worker is not None:
        precompute_shard(args); return 0
    if args.precompute:
        return precompute(args)
    if args.worker is not None:
        worker(args); return 0
    if not args.tag:
        raise SystemExit("--tag required")

    outdir = OUT/"grid"; outdir.mkdir(parents=True, exist_ok=True)
    (ROOT/"logs"/"aug22").mkdir(parents=True, exist_ok=True)
    per = -(-args.attempts // args.workers)
    outs = [outdir/f"{args.tag}_w{w}.npz" for w in range(args.workers)]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    procs = []
    t0 = time.time()
    for w in range(args.workers):
        cmd = [sys.executable, "-u", str(Path(__file__).resolve()),
               "--worker", str(w), "--out", str(outs[w]),
               "--cities", args.cities, "--wetmat", args.wetmat,
               "--gcmat", args.gcmat, "--windows", args.windows,
               "--n", str(args.n), "--n-max", str(args.n_max),
               "--radius", str(args.radius), "--radius-hi", str(args.radius_hi),
               "--alphas", *[str(x) for x in args.alphas],
               "--attempts", str(per), "--seed", str(args.seed + 7919*(w+1)),
               "--k", str(args.k), "--cap-mode", args.cap_mode,
               "--cap-c", str(args.cap_c), "--w-km", str(args.w_km),
               "--n-min", str(args.n_min), "--codraw-sub", str(args.codraw_sub),
               "--min-reach-frac", str(args.min_reach_frac),
               "--detour-tau", str(args.detour_tau)]
        if args.rng_compat:
            cmd.append("--rng-compat")
        log = open(ROOT/"logs"/"aug22"/f"grid_{args.tag}_p{w}.log", "w")
        procs.append(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                      env=env))
    bad = [w for w, pr in enumerate(procs) if pr.wait() != 0]
    if bad:
        raise SystemExit(f"workers {bad} failed -- logs/aug22/grid_{args.tag}_p*.log")
    print(f"{args.tag}: {args.attempts:,} attempts x {len(args.alphas)} alpha "
          f"in {(time.time()-t0)/60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
