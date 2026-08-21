#!/usr/bin/env python3
"""
Task 12 -- the U-shaped acceptance dip, as a paired per-example flip analysis.

  python3 scripts/flip_analysis.py --tag t12 --attempts 60000 --workers 38

The MST bottleneck cannot adjudicate this. It is the cap at which a subset becomes
*fully* connected; the filter asks about the largest component share at a *fixed* cap.
A vocabulary can leave the bottleneck untouched and still move the number of nodes that
fall outside the giant component, so the two quantities are free to disagree, and §19c's
"the subsets are geometrically indistinguishable" was measured on the wrong statistic to
settle it.

What is paired here: window centre (a city present in both vocabularies), window radius,
subset size, and source *position*. What cannot be paired is the subset itself -- the
pools differ by construction, which is the whole intervention -- so the draw is taken
from the same RNG stream at the same point in each arm.

Per flipped example the analysis records which vocabulary broke, what broke (largest
component share, orphan count), where (country, coast distance), and how much of the
subset carries an administrative population rather than a settlement one.
"""
from __future__ import annotations
import argparse, json, os, subprocess, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
RAW, CACHE, RUNS = ROOT/"data"/"raw", ROOT/"data"/"cache", ROOT/"runs"
OUT = RUNS/"aug19"


def knn_union(gc, k):
    n = len(gc)
    d = gc.copy(); np.fill_diagonal(d, np.inf)
    kk = min(k, n - 1)
    idx = np.argpartition(d, kk - 1, axis=1)[:, :kk]
    m = np.zeros((n, n), bool)
    m[np.arange(n)[:, None], idx] = True
    m = m | m.T; np.fill_diagonal(m, False)
    return m


def arm(GC, WET, ll, tree, centre, rad, n_t, src_frac, rng_rows, args, admin,
        is_new=None, pop=None, coast=None):
    """Solve one vocabulary's version of a matched attempt."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components, dijkstra
    from swm.cities import EARTH_R_KM
    pool = tree.query_radius(ll[centre:centre+1], r=rad / EARTH_R_KM)[0]
    if len(pool) < args.n_min:
        return dict(status=1, pool=len(pool))
    n = min(n_t, len(pool))
    rows = np.sort(rng_rows.choice(pool, size=n, replace=False))
    gc = GC[np.ix_(rows, rows)].astype(np.float64)
    d0 = gc.copy(); np.fill_diagonal(d0, np.inf)
    med = float(np.median(d0.min(axis=1)))
    cand = knn_union(gc, args.k) & (gc <= args.alpha * med)
    wet = WET.submatrix(rows, cand)
    adj = cand & (wet <= args.w_km)
    adj &= adj.T; np.fill_diagonal(adj, False)
    nc, comp = connected_components(csr_matrix(adj), directed=False)
    lcc = float(np.bincount(comp).max() / n)
    source = min(int(src_frac * n), n - 1)
    d = dijkstra(csr_matrix(np.where(adj, gc, 0.0)), directed=False, indices=source)
    rr = np.isfinite(d); rr[source] = False
    reach = rr.sum() / max(1, n - 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = d / gc[source]
    ratio[source] = np.nan
    fin = ratio[np.isfinite(ratio)]
    md = float(fin.max()) if fin.size else 0.0
    st = (2 if reach < args.min_reach_frac else (3 if md < args.detour_tau else 0))
    orph = np.where(~rr)[0]
    orph = orph[orph != source]
    o = rows[orph]
    return dict(status=st, pool=int(len(pool)), n=int(n), rows=rows, med=med,
                lcc=lcc, ncomp=int(nc), reach=float(reach), detour=md,
                source=int(source), orphans=orph, comp=comp,
                admin_frac=float(admin[rows].mean()),
                admin_orphan=float(admin[rows[orph]].mean()) if len(orph) else np.nan,
                # who the orphans are: places this vocabulary added vs places both
                # vocabularies already had, plus their size and coastality
                new_frac=(float(is_new[rows].mean()) if is_new is not None else np.nan),
                new_orphan=(float(is_new[o].mean())
                            if is_new is not None and len(o) else np.nan),
                pop_orphan=(float(np.median(pop[o]))
                            if pop is not None and len(o) else np.nan),
                pop_subset=(float(np.median(pop[rows])) if pop is not None else np.nan),
                coast_orphan=(float(np.median(coast[o]))
                              if coast is not None and len(o) else np.nan),
                coast_subset=(float(np.median(coast[rows]))
                              if coast is not None else np.nan))


def worker(args) -> None:
    from sklearn.neighbors import BallTree
    from swm.cities import _radians_latlon
    from swm.geo import pairwise_haversine_km
    from swm.wetmatrix import WetMatrix

    A = {}
    for tag, cities, wetmat, aflag in (("a", args.cities_a, args.wetmat_a, args.admin_a),
                                       ("b", args.cities_b, args.wetmat_b, args.admin_b)):
        df = pd.read_parquet(cities)
        ll = _radians_latlon(df)
        A[tag] = dict(df=df, ll=ll, tree=BallTree(ll, metric="haversine"),
                      GC=pairwise_haversine_km(
                          df[["lat", "lon"]].to_numpy(np.float64)).astype(np.float32),
                      WET=WetMatrix(np.load(wetmat)["wet_max"],
                                    df.lat.to_numpy(float), df.lon.to_numpy(float),
                                    RAW, CACHE),
                      admin=np.load(aflag)["admin"],
                      pop=df.population.to_numpy(float),
                      coast=np.load(args.coast)["d_coast_km"][
                          df.global_id.to_numpy() if "global_id" in df.columns
                          else df.city_id.to_numpy()])
    # centres are the cities present in both vocabularies, addressed in each frame
    ga = A["a"]["df"].geonameid.to_numpy(); gb = A["b"]["df"].geonameid.to_numpy()
    # "new" = present in arm b's vocabulary but not arm a's. In the same-vocabulary null
    # this is empty by construction, which is the point: it makes the null's new_orphan
    # undefined rather than silently zero.
    seta = set(int(g) for g in ga)
    A["b"]["is_new"] = np.array([int(g) not in seta for g in gb])
    A["a"]["is_new"] = np.zeros(len(ga), bool)
    pos_b = {int(g): i for i, g in enumerate(gb)}
    shared = np.array([(i, pos_b[int(g)]) for i, g in enumerate(ga) if int(g) in pos_b])
    rng = np.random.default_rng(args.seed)
    N = args.attempts
    R = {f"{k}_{t}": np.full(N, np.nan, np.float32)
         for t in ("a", "b") for k in ("lcc", "reach", "detour", "med", "adminf",
                                       "adminorph", "newf", "neworph", "poporph",
                                       "popsub", "coastorph", "coastsub")}
    R.update({f"status_{t}": np.zeros(N, np.int8) for t in ("a", "b")})
    R.update({f"pool_{t}": np.zeros(N, np.int32) for t in ("a", "b")})
    R.update({f"ncomp_{t}": np.zeros(N, np.int16) for t in ("a", "b")})
    R["radius"] = np.zeros(N, np.float32); R["nt"] = np.zeros(N, np.int16)
    R["centre_a"] = np.zeros(N, np.int32)
    cases = []
    t0 = time.time()

    for a in range(N):
        s = shared[rng.integers(len(shared))]
        rad = float(np.exp(rng.uniform(np.log(args.radius_lo), np.log(args.radius_hi))))
        n_t = int(rng.integers(args.n_min, args.n_max + 1))
        src_frac = float(rng.random())
        seed_row = int(rng.integers(1 << 62))
        # The two arms cannot share a subset -- the pools differ, which is the whole
        # intervention -- so a "flip" carries resampling noise as well as vocabulary
        # effect. Pointing both arms at the same vocabulary with `--seed-b-offset`
        # measures that noise floor directly: everything that flips there flipped
        # because the draw moved, not because the vocabulary did.
        seed_b = seed_row ^ args.seed_b_offset if args.seed_b_offset else seed_row
        R["radius"][a] = rad; R["nt"][a] = n_t; R["centre_a"][a] = int(s[0])
        res = {}
        for t, c in (("a", int(s[0])), ("b", int(s[1]))):
            res[t] = arm(A[t]["GC"], A[t]["WET"], A[t]["ll"], A[t]["tree"], c, rad,
                         n_t, src_frac,
                         np.random.default_rng(seed_row if t == "a" else seed_b),
                         args, A[t]["admin"], A[t]["is_new"], A[t]["pop"],
                         A[t]["coast"])
            R[f"status_{t}"][a] = res[t]["status"]
            R[f"pool_{t}"][a] = res[t]["pool"]
            if res[t]["status"] != 1:
                for k, kk in (("lcc", "lcc"), ("reach", "reach"), ("detour", "detour"),
                              ("med", "med"), ("adminf", "admin_frac"),
                              ("adminorph", "admin_orphan"), ("newf", "new_frac"),
                              ("neworph", "new_orphan"), ("poporph", "pop_orphan"),
                              ("popsub", "pop_subset"), ("coastorph", "coast_orphan"),
                              ("coastsub", "coast_subset")):
                    R[f"{k}_{t}"][a] = res[t][kk]
                R[f"ncomp_{t}"][a] = res[t]["ncomp"]

        # accept in the coarser vocabulary, reject in the finer one
        if (res["a"].get("status") == 0 and res["b"].get("status") == 2
                and len(cases) < args.dump):
            db = A["b"]["df"]
            orph = res["b"]["orphans"][:15]
            rows_b = res["b"]["rows"]
            cases.append(dict(
                worker=int(args.worker), attempt=int(a), radius_km=rad, n=int(n_t),
                centre=str(A["a"]["df"].name.iloc[int(s[0])]),
                centre_cc=str(A["a"]["df"].country.iloc[int(s[0])]),
                lcc_a=res["a"]["lcc"], lcc_b=res["b"]["lcc"],
                reach_a=res["a"]["reach"], reach_b=res["b"]["reach"],
                ncomp_a=res["a"]["ncomp"], ncomp_b=res["b"]["ncomp"],
                med_a=res["a"]["med"], med_b=res["b"]["med"],
                admin_frac_a=res["a"]["admin_frac"],
                admin_frac_b=res["b"]["admin_frac"],
                admin_frac_orphan_b=res["b"]["admin_orphan"],
                source_b=str(db.name.iloc[rows_b[res["b"]["source"]]]),
                orphans_b=[dict(name=str(db.name.iloc[rows_b[o]]),
                                cc=str(db.country.iloc[rows_b[o]]),
                                pop=int(db.population.iloc[rows_b[o]]),
                                admin=bool(A["b"]["admin"][rows_b[o]]))
                           for o in orph]))
        if a and a % 1000 == 0:
            print(f"  [w{args.worker}] {a}/{N} {a/(time.time()-t0):.0f}/s", flush=True)

    np.savez_compressed(args.out, **R)
    Path(str(args.out).replace(".npz", "_cases.json")).write_text(
        json.dumps(cases, indent=2, default=float))
    print(f"  [w{args.worker}] done {(time.time()-t0)/60:.1f}m", flush=True)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cities-a", default=str(CACHE/"cities_cities15000_wdedup_pop250000.parquet"))
    p.add_argument("--cities-b", default=str(CACHE/"cities_cities15000_wdedup_pop100000.parquet"))
    p.add_argument("--wetmat-a", default=str(OUT/"wetmat_pop250k_wd.npz"))
    p.add_argument("--wetmat-b", default=str(OUT/"wetmat_pop100k_wd.npz"))
    p.add_argument("--admin-a", default=str(OUT/"adminflag_wd250000.npz"))
    p.add_argument("--admin-b", default=str(OUT/"adminflag_wd100000.npz"))
    p.add_argument("--tag", required=True)
    p.add_argument("--attempts", type=int, default=60000)
    p.add_argument("--workers", type=int, default=38)
    p.add_argument("--seed", type=int, default=1219)
    p.add_argument("--k", type=int, default=6)
    p.add_argument("--alpha", type=float, default=3.0)
    p.add_argument("--w-km", type=float, default=50.0)
    p.add_argument("--n-min", type=int, default=20)
    p.add_argument("--n-max", type=int, default=50)
    p.add_argument("--radius-lo", type=float, default=1500.0)
    p.add_argument("--radius-hi", type=float, default=6000.0)
    p.add_argument("--min-reach-frac", type=float, default=0.5)
    p.add_argument("--detour-tau", type=float, default=1.3)
    p.add_argument("--dump", type=int, default=12)
    p.add_argument("--coast", default=str(CACHE/"city_coast_dist_wd.npz"))
    p.add_argument("--seed-b-offset", type=int, default=0,
                   help="perturb arm b's draw; with identical vocabularies this is the "
                        "same-vocabulary null for the flip rate")
    p.add_argument("--worker", type=int, default=None, help=argparse.SUPPRESS)
    p.add_argument("--out", default=None, help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if args.worker is not None:
        worker(args); return 0

    outdir = OUT/"flip"; outdir.mkdir(parents=True, exist_ok=True)
    (ROOT/"logs"/"aug19").mkdir(parents=True, exist_ok=True)
    per = -(-args.attempts // args.workers)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1")
    procs = []
    t0 = time.time()
    for w in range(args.workers):
        cmd = [sys.executable, "-u", str(Path(__file__).resolve()),
               "--worker", str(w), "--tag", args.tag,
               "--out", str(outdir/f"{args.tag}_w{w}.npz"),
               "--cities-a", args.cities_a, "--cities-b", args.cities_b,
               "--wetmat-a", args.wetmat_a, "--wetmat-b", args.wetmat_b,
               "--admin-a", args.admin_a, "--admin-b", args.admin_b,
               "--attempts", str(per), "--seed", str(args.seed + 4441*(w+1)),
               "--k", str(args.k), "--alpha", str(args.alpha), "--w-km", str(args.w_km),
               "--n-min", str(args.n_min), "--n-max", str(args.n_max),
               "--radius-lo", str(args.radius_lo), "--radius-hi", str(args.radius_hi),
               "--min-reach-frac", str(args.min_reach_frac),
               "--detour-tau", str(args.detour_tau), "--dump", str(args.dump),
               "--seed-b-offset", str(args.seed_b_offset), "--coast", args.coast]
        log = open(ROOT/"logs"/"aug19"/f"flip_{args.tag}_p{w}.log", "w")
        procs.append(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                      env=env))
    bad = [w for w, pr in enumerate(procs) if pr.wait() != 0]
    if bad:
        raise SystemExit(f"workers {bad} failed -- logs/aug19/flip_{args.tag}_p*.log")
    print(f"{args.tag}: {args.attempts:,} attempts in {(time.time()-t0)/60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
