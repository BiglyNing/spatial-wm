#!/usr/bin/env python3
"""
Task 16 -- per-edge length cap, and the inertness check that gates it.

  python3 scripts/cap_local.py --stage inert  --cities <parquet> --wetmat <npz>
  python3 scripts/cap_local.py --stage sweep  ...

Stage `inert` answers the question that has to be answered first: of the k-NN candidate
edges the locality rule offers, what fraction does the cap actually reject? The cap is
applied *after* locality, so it can only prune. If it prunes nothing the cap is not a
design lever at all, k carries the whole structural burden, and the rest of the sweep is
measuring a rule that never fires.

Stage `sweep` replaces the subset-wide statistic with one local to the edge:

    admit (i, j)  iff  gc(i, j) <= alpha * f(s_i, s_j)

where s_i is the mean distance from i to its `c` nearest *drawn* neighbours and f is one
of {geometric mean, arithmetic mean, min, max}. c = 1 is the first-NN distance the
current arm already aggregates. f can only matter where the two endpoints disagree about
density, so the fraction of edges whose s values differ by more than 3x is reported
alongside: if that is negligible, the four f's are the same rule.

Everything is plotted against the realized cap in km, never against (c, f, alpha),
because those knobs are confounded -- min at alpha=4 and max at alpha=3 can land on the
same cap.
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

ALPHAS = [2.0, 3.0, 4.0, 6.0]
STATS = ["median", "p75", "p90"]
REF_ALPHAS = [6.0, 11.0, 17.0, 23.0, 34.0]
ABS_CAPS = [350.0, 550.0, 700.0, 900.0, 1400.0]
CS = [1, 2, 3, 4, 6, 8]
FS = ["geo", "arith", "min", "max"]
# The per-edge statistic is a mean over c neighbours, so it sits above the subset's
# *median* first-NN distance and needs its own alpha grid to reach the same realized
# caps in km as the existing arms.
LOCAL_ALPHAS = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0]
BANDS = np.array([0., 25., 50., 100., 200., 400., 800., 1600., 3200., 20000.])


def nn_stat(gc, which):
    d = gc.copy(); np.fill_diagonal(d, np.inf)
    nn = d.min(axis=1)
    return {"median": np.median, "p75": lambda v: np.quantile(v, .75),
            "p90": lambda v: np.quantile(v, .90)}[which](nn)


def knn_union(gc, k):
    n = len(gc)
    d = gc.copy(); np.fill_diagonal(d, np.inf)
    kk = min(k, n - 1)
    idx = np.argpartition(d, kk - 1, axis=1)[:, :kk]
    m = np.zeros((n, n), bool)
    m[np.arange(n)[:, None], idx] = True
    m = m | m.T
    np.fill_diagonal(m, False)
    return m


def s_of(gc, c):
    """Mean distance from each point to its `c` nearest drawn neighbours."""
    d = gc.copy(); np.fill_diagonal(d, np.inf)
    cc = min(c, len(gc) - 1)
    part = np.partition(d, cc - 1, axis=1)[:, :cc]
    return part.mean(axis=1)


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


def arms():
    out = [(f"{s}_a{a:g}", ("subset", s, a)) for s in STATS for a in ALPHAS]
    out += [(f"abs_{c:g}", ("abs", None, c)) for c in ABS_CAPS]
    out += [(f"winmed_a{a:g}", ("winmed", None, a)) for a in REF_ALPHAS]
    out += [(f"c{c}_{f}_a{a:g}", ("local", (c, f), a))
            for c in CS for f in FS for a in LOCAL_ALPHAS]
    return out


def worker(args) -> None:
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components, dijkstra
    from sklearn.neighbors import BallTree
    from swm.cities import _radians_latlon, EARTH_R_KM
    from swm.geo import pairwise_haversine_km

    df = pd.read_parquet(args.cities)
    V = len(df)
    latlon = df[["lat", "lon"]].to_numpy(np.float64)
    ll = _radians_latlon(df)
    tree = BallTree(ll, metric="haversine")
    GC = pairwise_haversine_km(latlon).astype(np.float32)
    from swm.wetmatrix import WetMatrix
    WETM = WetMatrix(np.load(args.wetmat)["wet_max"], latlon[:, 0], latlon[:, 1],
                     RAW, CACHE)
    rng = np.random.default_rng(args.seed)
    A = arms()
    nb = len(BANDS) - 1
    acc = {name: dict(n=0, rej=0, cand=0, cap_sum=0.0, accept=0, attempts=0,
                      lcc=0.0, reach=0.0, maxhop=0.0, p95hop=0.0,
                      lab=np.zeros(nb, np.int64), drawn=np.zeros(nb, np.int64),
                      s_split=0, s_edges=0)
           for name, _ in A}
    subset_in_knn = [0, 0]          # c-nearest inside the k-nearest, at the smallest k
    subset_in_knn_by_c = {c: [0, 0] for c in CS}
    t0 = time.time()

    for a in range(args.attempts):
        c0 = int(rng.integers(V))
        rad = float(np.exp(rng.uniform(np.log(args.radius_lo), np.log(args.radius_hi))))
        pool = tree.query_radius(ll[c0:c0+1], r=rad / EARTH_R_KM)[0]
        if len(pool) < args.n_min:
            continue
        n = min(int(rng.integers(args.n_min, args.n_max + 1)), len(pool))
        rows = np.sort(rng.choice(pool, size=n, replace=False))
        gc = GC[np.ix_(rows, rows)].astype(np.float64)
        local = knn_union(gc, args.k)
        # arms disagree about the cap, so water is resolved for every locality edge --
        # the union of what any arm can admit
        wet = WETM.submatrix(rows, local)
        iu, ju = np.triu_indices(n, 1)
        le = local[iu, ju]
        cand_len = gc[iu, ju][le]
        source = int(rng.integers(n))
        gsrc = gc[source]
        band_src = np.clip(np.digitize(gsrc, BANDS) - 1, 0, nb - 1)

        # window-level reference statistic (deterministic given centre+radius)
        if len(pool) >= 2:
            _t = BallTree(ll[pool], metric="haversine")
            _d, _ = _t.query(ll[pool], k=2)
            winmed = float(np.median(_d[:, 1]) * EARTH_R_KM)
        else:
            winmed = float(nn_stat(gc, "median"))

        svals = {c: s_of(gc, c) for c in CS}
        # how often the c nearest are a subset of the k nearest, at the smallest k
        d0 = gc.copy(); np.fill_diagonal(d0, np.inf)
        order = np.argsort(d0, axis=1)
        kset = order[:, :args.k]
        for c in CS:
            cs = order[:, :min(c, n - 1)]
            inside = np.array([np.isin(cs[i], kset[i]).all() for i in range(n)])
            subset_in_knn_by_c[c][0] += int(inside.sum())
            subset_in_knn_by_c[c][1] += n

        for name, (kind, spec, al) in A:
            if kind == "subset":
                capm = np.full((n, n), al * nn_stat(gc, spec))
            elif kind == "abs":
                capm = np.full((n, n), al)
            elif kind == "winmed":
                capm = np.full((n, n), al * winmed)
            else:
                cc, ff = spec
                s = svals[cc]
                capm = al * f_matrix(s, ff)
                if name.endswith(f"a{LOCAL_ALPHAS[0]:g}"):
                    r = np.maximum(s[:, None] / s[None, :], s[None, :] / s[:, None])
                    acc[name]["s_split"] += int((r[iu, ju][le] > 3.0).sum())
                    acc[name]["s_edges"] += int(le.sum())
            adm = local & (gc <= capm)
            adm &= adm.T
            np.fill_diagonal(adm, False)
            e = acc[name]
            e["cand"] += int(le.sum())
            e["rej"] += int(le.sum() - adm[iu, ju][le].sum())
            e["cap_sum"] += float(capm[iu, ju][le].mean()) if le.any() else 0.0
            e["attempts"] += 1
            adj = adm & (wet <= args.w_km)
            nc, comp = connected_components(csr_matrix(adj), directed=False)
            e["lcc"] += float(np.bincount(comp).max() / n)
            d = dijkstra(csr_matrix(np.where(adj, gc, 0.0)), directed=False,
                         indices=source)
            rr = np.isfinite(d); rr[source] = False
            e["reach"] += rr.sum() / max(1, n - 1)
            if adj.any():
                h = gc[adj]
                e["maxhop"] = max(e["maxhop"], float(h.max()))
                e["p95hop"] += float(np.percentile(h, 95))
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = d / gsrc
            ratio[source] = np.nan
            fin = ratio[np.isfinite(ratio)]
            ok = (rr.sum() >= args.min_reach_frac * (n - 1) and
                  fin.size and fin.max() >= args.detour_tau)
            if ok:
                e["accept"] += 1
                bs = band_src.copy(); bs[source] = -1
                e["drawn"] += np.bincount(bs[bs >= 0], minlength=nb)
                e["lab"] += np.bincount(band_src[rr], minlength=nb)
        if a and a % 200 == 0:
            print(f"  [w{args.worker}] {a}/{args.attempts} "
                  f"{a/(time.time()-t0):.1f}/s", flush=True)

    np.savez_compressed(
        args.out,
        names=np.array([n for n, _ in A]),
        cand=np.array([acc[n]["cand"] for n, _ in A]),
        rej=np.array([acc[n]["rej"] for n, _ in A]),
        cap_sum=np.array([acc[n]["cap_sum"] for n, _ in A]),
        attempts=np.array([acc[n]["attempts"] for n, _ in A]),
        accept=np.array([acc[n]["accept"] for n, _ in A]),
        lcc=np.array([acc[n]["lcc"] for n, _ in A]),
        reach=np.array([acc[n]["reach"] for n, _ in A]),
        maxhop=np.array([acc[n]["maxhop"] for n, _ in A]),
        p95hop=np.array([acc[n]["p95hop"] for n, _ in A]),
        s_split=np.array([acc[n]["s_split"] for n, _ in A]),
        s_edges=np.array([acc[n]["s_edges"] for n, _ in A]),
        lab=np.stack([acc[n]["lab"] for n, _ in A]),
        drawn=np.stack([acc[n]["drawn"] for n, _ in A]),
        cnest=np.array([[subset_in_knn_by_c[c][0], subset_in_knn_by_c[c][1]]
                        for c in CS]),
        cs=np.array(CS), bands=BANDS)
    print(f"  [w{args.worker}] done {(time.time()-t0)/60:.1f}m", flush=True)


def spread(args) -> None:
    """Within-window spread of the realized cap: p95/p5 over 40 resamples per centre."""
    from sklearn.neighbors import BallTree
    from swm.cities import _radians_latlon, EARTH_R_KM
    from swm.geo import pairwise_haversine_km
    df = pd.read_parquet(args.cities)
    latlon = df[["lat", "lon"]].to_numpy(np.float64)
    ll = _radians_latlon(df)
    tree = BallTree(ll, metric="haversine")
    GC = pairwise_haversine_km(latlon).astype(np.float32)
    rng = np.random.default_rng(args.seed)
    A = arms()
    per = {name: [] for name, _ in A}
    done = 0
    while done < args.centres:
        c0 = int(rng.integers(len(df)))
        rad = float(np.exp(rng.uniform(np.log(args.radius_lo), np.log(args.radius_hi))))
        pool = tree.query_radius(ll[c0:c0+1], r=rad / EARTH_R_KM)[0]
        if len(pool) < args.n_min:
            continue
        _t = BallTree(ll[pool], metric="haversine")
        _d, _ = _t.query(ll[pool], k=2)
        winmed = float(np.median(_d[:, 1]) * EARTH_R_KM)
        vals = {name: [] for name, _ in A}
        for _ in range(args.resamples):
            n = min(int(rng.integers(args.n_min, args.n_max + 1)), len(pool))
            rows = rng.choice(pool, size=n, replace=False)
            gc = GC[np.ix_(rows, rows)].astype(np.float64)
            local = knn_union(gc, args.k)
            iu, ju = np.triu_indices(n, 1)
            le = local[iu, ju]
            for name, (kind, spec, al) in A:
                if kind == "subset":
                    v = al * nn_stat(gc, spec)
                elif kind == "abs":
                    v = al
                elif kind == "winmed":
                    v = al * winmed
                else:
                    cc, ff = spec
                    m = al * f_matrix(s_of(gc, cc), ff)
                    v = float(m[iu, ju][le].mean()) if le.any() else np.nan
                vals[name].append(float(v))
        for name in vals:
            v = np.asarray(vals[name])
            per[name].append(float(np.percentile(v, 95) / max(np.percentile(v, 5), 1e-9)))
        done += 1
    out = {name: dict(spread_p95_p5=float(np.mean(per[name]))) for name, _ in A}
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"wrote {args.out}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=["inert", "spread"], default="inert")
    p.add_argument("--cities", required=True)
    p.add_argument("--wetmat", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--attempts", type=int, default=4000)
    p.add_argument("--workers", type=int, default=38)
    p.add_argument("--centres", type=int, default=300)
    p.add_argument("--resamples", type=int, default=40)
    p.add_argument("--seed", type=int, default=51119)
    p.add_argument("--k", type=int, default=6)
    p.add_argument("--w-km", type=float, default=50.0)
    p.add_argument("--n-min", type=int, default=20)
    p.add_argument("--n-max", type=int, default=50)
    p.add_argument("--radius-lo", type=float, default=1500.0)
    p.add_argument("--radius-hi", type=float, default=6000.0)
    p.add_argument("--min-reach-frac", type=float, default=0.5)
    p.add_argument("--detour-tau", type=float, default=1.3)
    p.add_argument("--worker", type=int, default=None, help=argparse.SUPPRESS)
    p.add_argument("--out", default=None, help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if args.worker is not None:
        worker(args); return 0
    if args.stage == "spread":
        args.out = str(OUT/f"cap_local_spread_{args.tag}.json")
        spread(args); return 0

    outdir = OUT/"caplocal"; outdir.mkdir(parents=True, exist_ok=True)
    (ROOT/"logs"/"aug19").mkdir(parents=True, exist_ok=True)
    per = -(-args.attempts // args.workers)
    outs = [outdir/f"{args.tag}_w{w}.npz" for w in range(args.workers)]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1")
    procs = []
    t0 = time.time()
    for w in range(args.workers):
        cmd = [sys.executable, "-u", str(Path(__file__).resolve()),
               "--worker", str(w), "--out", str(outs[w]), "--tag", args.tag,
               "--cities", args.cities, "--wetmat", args.wetmat,
               "--attempts", str(per), "--seed", str(args.seed + 3607*(w+1)),
               "--k", str(args.k), "--w-km", str(args.w_km),
               "--n-min", str(args.n_min), "--n-max", str(args.n_max),
               "--radius-lo", str(args.radius_lo), "--radius-hi", str(args.radius_hi),
               "--min-reach-frac", str(args.min_reach_frac),
               "--detour-tau", str(args.detour_tau)]
        log = open(ROOT/"logs"/"aug19"/f"cl_{args.tag}_p{w}.log", "w")
        procs.append(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                      env=env))
    bad = [w for w, pr in enumerate(procs) if pr.wait() != 0]
    if bad:
        raise SystemExit(f"workers {bad} failed -- logs/aug19/cl_{args.tag}_p*.log")
    print(f"{args.tag}: {args.attempts:,} attempts in {(time.time()-t0)/60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
