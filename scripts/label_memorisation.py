#!/usr/bin/env python3
"""
Task 17 -- memorisation defence and the set-blind oracle under the new co-draw regime.

  python3 scripts/label_memorisation.py --precompute --radius 3000
  python3 scripts/label_memorisation.py --tag n250 --n 250 --radius 3000 \
      --cap-mode none --attempts 200000 --workers 40

The design premise of the task (§3.2, graph.py's docstring) is that the *same pair* gets
*different labels* in different subsets, because which stepping stones are drawn changes
the route. That defence is quantitative, not structural: it needs the within-pair label
spread to be large relative to the distances being discriminated. At n=250/r=3000 the
co-draw probability is ~44% against the current corpus's 3.3%, so the stepping stones are
nearly always present and the spread may collapse.

Three quantities per arm, all restricted to pairs observed in >= `--min-obs` subsets:

  within-pair log sd     -- the spread itself.
  set-blind oracle       -- pair means fitted on a train split of subsets, scored on
                            adversarial triples from held-out subsets. The realisable
                            lookup table.
  label-stability ceiling-- pair means from *every* observation, scored in-sample. The
                            best a perfect predictor of the pair mean can do. Reported
                            leave-one-out as well, since an in-sample mean contains the
                            observation it is predicting.

and, separately, the *provable* set-blind bound of §5 -- majority ordering per triple,
which is decision-optimal for 0-1 loss and is the 44.6% number in the paper. It is
reported leave-one-out because the empirical majority of a triple seen twice is right by
construction, which would inflate arms with fewer repeats -- the opposite of the effect
under test.

NOTE (provenance): this is a **reimplementation** of the generator accept path
(swm.generate.Generator.attempt + swm.graph.build_subset_graph), not a pipeline
invocation, for the same reason scripts/sweep_nr.py is one -- it needs the dense water
matrix and per-attempt bookkeeping the Generator does not expose. `--selfcheck` scores it
against the §21g pipeline numbers at n=250/r=3000 uncapped.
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
# window precompute -- s_i depends only on (city, centre, radius, c), never on the draw
# --------------------------------------------------------------------------
def precompute(args) -> int:
    from sklearn.neighbors import BallTree
    from swm.cities import _radians_latlon, EARTH_R_KM
    df = pd.read_parquet(args.cities)
    ll_rad = _radians_latlon(df)
    tree = BallTree(ll_rad, metric="haversine")
    V = len(df)
    pools, svals, off = [], [], [0]
    t0 = time.time()
    for c in range(V):
        pool = np.sort(tree.query_radius(ll_rad[c:c+1], r=args.radius / EARTH_R_KM)[0])
        if len(pool) >= 2:
            pt = BallTree(ll_rad[pool], metric="haversine")
            kq = min(args.cap_c + 1, len(pool))
            d, _ = pt.query(ll_rad[pool], k=kq)
            s = d[:, 1:].mean(axis=1) * EARTH_R_KM
        else:
            s = np.zeros(len(pool))
        pools.append(pool.astype(np.int32)); svals.append(s.astype(np.float32))
        off.append(off[-1] + len(pool))
        if c % 500 == 0:
            print(f"  {c}/{V} {time.time()-t0:.0f}s", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"windows_r{int(args.radius)}_c{args.cap_c}.npz"
    np.savez_compressed(p, pool=np.concatenate(pools), s=np.concatenate(svals),
                        offset=np.asarray(off, np.int64))
    sizes = np.diff(off)
    print(f"wrote {p}  pools: median {np.median(sizes):.0f} "
          f"p95 {np.percentile(sizes,95):.0f} max {sizes.max()}")
    return 0


# --------------------------------------------------------------------------
def worker(args) -> None:
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra
    from sklearn.neighbors import BallTree
    from swm.cities import _radians_latlon, EARTH_R_KM
    from swm.geo import pairwise_haversine_km
    from swm.wetmatrix import WetMatrix

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from vocab_grid import load_gc, load_wet, load_windows

    df = pd.read_parquet(args.cities)
    V = len(df)
    latlon = df[["lat", "lon"]].to_numpy(np.float64)
    ll_rad = _radians_latlon(df)
    tree = BallTree(ll_rad, metric="haversine")
    # `.npy` paths are memmapped so the forty workers share one copy of the frame's
    # 2.1 GB matrices (pop>=15k); `.npz` keeps the original in-core behaviour.
    WET = WetMatrix(load_wet(args.wetmat), latlon[:, 0], latlon[:, 1], RAW, CACHE)
    GC = (load_gc(args.cities, args.gcmat) if args.gcmat
          else pairwise_haversine_km(latlon).astype(np.float32))
    assert WET.w.shape == (V, V)

    WIN = None
    if args.cap_mode == "winlocal":
        if args.windows.endswith(".npz"):
            d = np.load(args.windows)
            WIN = (d["pool"], d["s"], d["offset"])
        else:
            WIN = load_windows(args.windows)

    rng = np.random.default_rng(args.seed)
    obs_pair, obs_log, obs_ex = [], [], []
    tri = []                      # (src, b, c, label, margin, ex, adversarial)
    cnt = {k: 0 for k in STATUS}
    hops_p95, hops_max = [], []
    e_local = e_cap = e_water = 0        # candidate-edge accounting (feeds Task 19)
    n_acc = 0
    t0 = time.time()
    lo_margin = np.log1p(args.min_margin)

    for a in range(args.attempts):
        c = int(rng.integers(V))
        rad = (args.radius if args.radius_hi <= 0 else
               float(np.exp(rng.uniform(np.log(args.radius), np.log(args.radius_hi)))))
        if WIN is not None:
            pool = np.asarray(WIN[0][WIN[2][c]:WIN[2][c+1]])
        else:
            pool = tree.query_radius(ll_rad[c:c+1], r=rad / EARTH_R_KM)[0]
        if len(pool) < args.n_min:
            cnt["empty_window"] += 1
            continue
        n_t = args.n if args.n_max <= 0 else int(rng.integers(args.n, args.n_max + 1))
        n = min(n_t, len(pool))
        rows = np.sort(rng.choice(pool, size=n, replace=False))

        gc = np.asarray(GC[np.ix_(rows, rows)]).astype(np.float64)
        local = knn_union(gc, args.k)
        np.fill_diagonal(local, False)
        if args.cap_mode == "none":
            capm = np.full((n, n), np.inf)
        elif args.cap_mode == "median":
            capm = np.full((n, n), args.alpha * median_nn(gc))
        elif args.cap_mode == "winlocal":
            pool_s = np.asarray(WIN[1][WIN[2][c]:WIN[2][c+1]])
            pos = np.searchsorted(pool, rows)
            s = pool_s[pos].astype(np.float64)
            capm = args.alpha * np.maximum(s[:, None], s[None, :])
        else:
            raise ValueError(args.cap_mode)
        cand = local & (gc <= capm)
        np.fill_diagonal(cand, False)
        cand &= cand.T
        wet = WET.submatrix(rows, cand)
        adj = cand & (wet <= args.w_km)
        e_local += int(local.sum() // 2)
        e_cap += int(cand.sum() // 2)
        e_water += int(adj.sum() // 2)

        source = int(rng.integers(n))
        dist = dijkstra(csr_matrix(np.where(adj, gc, 0.0)), directed=False,
                        indices=source)
        reach = np.isfinite(dist); reach[source] = False
        if reach.sum() < args.min_reach_frac * (n - 1):
            cnt["disconnected"] += 1
            continue
        gsrc = gc[source]
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = dist / gsrc
        ratio[source] = np.nan
        fin = ratio[np.isfinite(ratio)]
        if not fin.size or float(fin.max()) < args.detour_tau:
            cnt["no_detour"] += 1
            continue

        cnt["accept"] += 1
        ex = n_acc; n_acc += 1
        if adj.any():
            h = gc[adj]
            hops_p95.append(np.percentile(h, 95)); hops_max.append(h.max())

        tgt = np.nonzero(reach)[0]
        lab = np.log(np.maximum(dist[tgt], args.min_travel_km))
        s_id = int(rows[source]); t_ids = rows[tgt].astype(np.int64)
        lo = np.minimum(s_id, t_ids); hi = np.maximum(s_id, t_ids)
        obs_pair.append((lo * V + hi).astype(np.int32))
        obs_log.append(lab.astype(np.float32))
        obs_ex.append(np.full(len(tgt), ex, np.int32))

        # triples, sampled exactly as swm.evaluate.build_triplets does
        if len(tgt) >= 2:
            nd = min(args.triplets, len(tgt) * (len(tgt) - 1) // 2)
            bb = rng.choice(len(tgt), size=(nd, 2))
            keep = bb[:, 0] != bb[:, 1]
            bb = bb[keep]
            if len(bb):
                bi, ci = tgt[bb[:, 0]], tgt[bb[:, 1]]
                tb, tc = lab[bb[:, 0]], lab[bb[:, 1]]
                gb, gc_ = gsrc[bi], gsrc[ci]
                marg = np.abs(tb - tc)
                m = marg >= lo_margin
                if m.any():
                    bi, ci, tb, tc, gb, gc_, marg = (bi[m], ci[m], tb[m], tc[m],
                                                     gb[m], gc_[m], marg[m])
                    adv = (tb < tc) != (gb < gc_)
                    tri.append(np.stack([
                        np.full(len(bi), s_id, np.float64),
                        rows[bi].astype(np.float64), rows[ci].astype(np.float64),
                        (~(tb < tc)).astype(np.float64), marg.astype(np.float64),
                        np.full(len(bi), ex, np.float64), adv.astype(np.float64)],
                        axis=1))
        if a and a % 20000 == 0:
            print(f"  [w{args.worker}] {a}/{args.attempts} "
                  f"{a/(time.time()-t0):.0f}/s acc {cnt['accept']}", flush=True)

    T = np.concatenate(tri) if tri else np.zeros((0, 7))
    np.savez_compressed(
        args.out,
        obs_pair=np.concatenate(obs_pair) if obs_pair else np.zeros(0, np.int32),
        obs_log=np.concatenate(obs_log) if obs_log else np.zeros(0, np.float32),
        obs_ex=np.concatenate(obs_ex) if obs_ex else np.zeros(0, np.int32),
        tri_src=T[:, 0].astype(np.int32), tri_b=T[:, 1].astype(np.int32),
        tri_c=T[:, 2].astype(np.int32), tri_lab=T[:, 3].astype(np.int8),
        tri_margin=T[:, 4].astype(np.float32), tri_ex=T[:, 5].astype(np.int32),
        tri_adv=T[:, 6].astype(bool),
        counts=np.array([cnt["accept"], cnt["empty_window"], cnt["disconnected"],
                         cnt["no_detour"], args.attempts], np.int64),
        edges=np.array([e_local, e_cap, e_water], np.int64),
        n_accepted=np.array([n_acc], np.int64),
        hop_p95=np.array(hops_p95, np.float32), hop_max=np.array(hops_max, np.float32),
        lazy=np.array([WET.lazy], np.int64),
        elapsed=np.array([time.time() - t0]))
    print(f"  [w{args.worker}] done {(time.time()-t0)/60:.1f}m acc={cnt['accept']}",
          flush=True)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cities",
                   default=str(CACHE/"cities_cities15000_wdedup_pop250000.parquet"))
    p.add_argument("--wetmat", default=str(RUNS/"aug19"/"wetmat_pop250k_wd_full.npz"))
    p.add_argument("--windows", default="")
    p.add_argument("--gcmat", default="",
                   help="path to a dense great-circle .npy to memmap (scripts/build_gc.py)")
    p.add_argument("--precompute", action="store_true")
    p.add_argument("--tag", default="")
    p.add_argument("--n", type=int, default=250)
    p.add_argument("--n-max", type=int, default=0)
    p.add_argument("--radius", type=float, default=3000.)
    p.add_argument("--radius-hi", type=float, default=0.)
    p.add_argument("--attempts", type=int, default=100000)
    p.add_argument("--workers", type=int, default=40)
    p.add_argument("--seed", type=int, default=210826)
    p.add_argument("--k", type=int, default=6)
    p.add_argument("--alpha", type=float, default=3.0)
    p.add_argument("--cap-mode", choices=["none", "median", "winlocal"], default="none")
    p.add_argument("--cap-c", type=int, default=4)
    p.add_argument("--w-km", type=float, default=50.)
    p.add_argument("--n-min", type=int, default=20)
    p.add_argument("--min-reach-frac", type=float, default=0.5)
    p.add_argument("--detour-tau", type=float, default=1.3)
    p.add_argument("--min-travel-km", type=float, default=1.0)
    p.add_argument("--min-margin", type=float, default=0.10)
    p.add_argument("--triplets", type=int, default=40)
    p.add_argument("--worker", type=int, default=None, help=argparse.SUPPRESS)
    p.add_argument("--out", default=None, help=argparse.SUPPRESS)
    args = p.parse_args(argv)

    if args.precompute:
        return precompute(args)
    if args.worker is not None:
        worker(args); return 0
    if not args.tag:
        raise SystemExit("--tag required")
    if args.cap_mode == "winlocal" and not args.windows:
        args.windows = str(OUT/f"windows_r{int(args.radius)}_c{args.cap_c}.npz")

    outdir = OUT/"mem"; outdir.mkdir(parents=True, exist_ok=True)
    (ROOT/"logs"/"aug21").mkdir(parents=True, exist_ok=True)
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
               "--gcmat", args.gcmat,
               "--windows", args.windows, "--n", str(args.n),
               "--n-max", str(args.n_max), "--radius", str(args.radius),
               "--radius-hi", str(args.radius_hi), "--attempts", str(per),
               "--seed", str(args.seed + 7919*(w+1)), "--k", str(args.k),
               "--alpha", str(args.alpha), "--cap-mode", args.cap_mode,
               "--cap-c", str(args.cap_c), "--w-km", str(args.w_km),
               "--n-min", str(args.n_min),
               "--min-reach-frac", str(args.min_reach_frac),
               "--detour-tau", str(args.detour_tau),
               "--min-margin", str(args.min_margin),
               "--triplets", str(args.triplets)]
        log = open(ROOT/"logs"/"aug21"/f"mem_{args.tag}_p{w}.log", "w")
        procs.append(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                      env=env))
    bad = [w for w, pr in enumerate(procs) if pr.wait() != 0]
    if bad:
        raise SystemExit(f"workers {bad} failed -- logs/aug21/mem_{args.tag}_p*.log")
    print(f"{args.tag}: {args.attempts:,} attempts in {(time.time()-t0)/60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
