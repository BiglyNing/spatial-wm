#!/usr/bin/env python3
"""
What the 50% reachability filter is actually selecting against (Task 5).

  python3 scripts/filter_forensics.py --cities <parquet> --tag pop250k

For every attempt this records the reachable fraction twice on the *identical* subset:
once under the corpus water budget, once with W = infinity. Nothing else differs, so the
comparison attributes each rejection cleanly:

  water        -- fails at W = 50, passes at W = inf. The water rule cut it.
  vocabulary   -- fails at both. No water budget rescues it; the k-NN graph under the
                  length cap has no path, which is a statement about the point set.

That attribution is the difference between "island group orphaned" and "sparse interior,
no path", and it is measured per example rather than inferred from where the window sat.

For a stratified sample of rejections it also dumps the component structure: how the
subset breaks up, how big the orphaned pieces are, whether they sit on a different
landmass from the source, and how many of the orphans have no admissible edge at all
versus edges that water blocked.
"""
from __future__ import annotations
import argparse, json, os, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
RAW, CACHE, RUNS = ROOT/"data"/"raw", ROOT/"data"/"cache", ROOT/"runs"


def worker(args) -> None:
    from scipy.sparse.csgraph import connected_components
    from swm.cities import CityIndex, EARTH_R_KM
    from swm.geo import WaterMask, WetCache, pairwise_haversine_km
    from swm.graph import (EdgeRules, candidate_mask, median_nn_distance,
                           shortest_paths, SubsetGraph, detour_ratios)
    from scipy.sparse import csr_matrix

    idx = CityIndex.load(Path(args.cities))
    gid = (idx.df.global_id.to_numpy() if "global_id" in idx.df.columns
           else idx.df.city_id.to_numpy()).astype(np.int64)
    full = CityIndex.load(CACHE / "cities_cities15000.parquet")
    water = WaterMask.load_or_build(RAW, CACHE, "50m")
    cache = WetCache(Path(args.wet_cache), water,
                     full.df.lat.to_numpy(), full.df.lon.to_numpy())
    coast_d = np.load(CACHE / "city_coast_dist.npz")["d_coast_km"][gid]
    landmass = np.load(CACHE / "city_landmass_full.npz")["landmass"][gid]
    rules = EdgeRules(k=args.k, alpha=args.alpha, w_km=args.w_km, water_rule="max")
    tree = idx.tree()
    latlon = idx.df[["lat", "lon"]].to_numpy(dtype=np.float64)
    latlon_rad = idx.latlon_rad
    names = idx.df.name.to_numpy().astype(str)
    ccs = idx.df.country.to_numpy().astype(str)
    rng = np.random.default_rng(args.seed)
    V = idx.n

    N = args.attempts
    rec = dict(centre=np.zeros(N, np.int32), centre_coast=np.zeros(N, np.float32),
               radius=np.zeros(N, np.float32), nsub=np.zeros(N, np.int16),
               reach_w=np.full(N, np.nan, np.float32),
               reach_inf=np.full(N, np.nan, np.float32),
               detour_w=np.full(N, np.nan, np.float32),
               status=np.zeros(N, np.int8), pool=np.zeros(N, np.int32),
               mednn=np.full(N, np.nan, np.float32),
               n_iso_nowater=np.zeros(N, np.int16),
               n_iso_water=np.zeros(N, np.int16),
               src_coast=np.full(N, np.nan, np.float32))
    # per-city, over every attempt with a graph: how often it is drawn and how often
    # the source reaches it. The ratio separates "this city is a bad node" from
    # "these windows are bad", which is what the threshold decision turns on.
    appear_all = np.zeros(idx.n, np.int64)
    reach_all = np.zeros(idx.n, np.int64)
    dumps = []
    t0 = time.time()

    for a in range(N):
        c = int(rng.integers(V))
        r = float(np.exp(rng.uniform(np.log(args.radius_lo), np.log(args.radius_hi))))
        rec["centre"][a] = c; rec["radius"][a] = r
        rec["centre_coast"][a] = coast_d[c]
        pool = tree.query_radius(latlon_rad[c:c+1], r=r / EARTH_R_KM)[0]
        rec["pool"][a] = len(pool)
        if len(pool) < args.n_min:
            rec["status"][a] = 1
            continue
        n = min(int(rng.integers(args.n_min, args.n_max + 1)), len(pool))
        rows = np.sort(rng.choice(pool, size=n, replace=False))
        gc = pairwise_haversine_km(latlon[rows])
        med = median_nn_distance(gc)
        cand = candidate_mask(gc, rules, med)
        wet = np.zeros_like(gc)
        ii, jj = np.triu_indices(n, 1)
        keep = cand[ii, jj]
        for u, v in zip(ii[keep], jj[keep]):
            wet[u, v] = wet[v, u] = cache.get(int(gid[rows[u]]), int(gid[rows[v]]))[2]
        adj_w = cand & (wet <= rules.w_km); np.fill_diagonal(adj_w, False)
        adj_i = cand.copy(); np.fill_diagonal(adj_i, False)
        source = int(rng.integers(n))
        rec["nsub"][a] = n; rec["mednn"][a] = med
        rec["src_coast"][a] = coast_d[rows[source]]

        out = {}
        for key, adj in (("w", adj_w), ("inf", adj_i)):
            g = SubsetGraph(city_ids=rows, gc=gc, wet=wet, adj=adj, median_nn_km=med)
            d, _ = shortest_paths(g, source)
            rr = np.isfinite(d); rr[source] = False
            out[key] = (rr, g, d)
            rec[f"reach_{key}"][a] = rr.sum() / max(1, n - 1)

        rr, g, d = out["w"]
        appear_all[rows] += 1
        reach_all[rows[rr]] += 1
        # how the orphans are blocked: no candidate edge at all vs candidates all wet
        orphan = ~rr; orphan[source] = False
        rec["n_iso_nowater"][a] = int((orphan & ~cand.any(axis=1)).sum())
        rec["n_iso_water"][a] = int((orphan & cand.any(axis=1) &
                                     ~adj_w.any(axis=1)).sum())
        if rr.sum() < args.min_reach_frac * (n - 1):
            rec["status"][a] = 2
        else:
            ratios = detour_ratios(g, source, d)
            fin = ratios[np.isfinite(ratios)]
            md = float(fin.max()) if fin.size else 0.0
            rec["detour_w"][a] = md
            rec["status"][a] = 0 if md >= args.detour_tau else 3

        if rec["status"][a] == 2 and len(dumps) < args.dump:
            ncomp, comp = connected_components(
                csr_matrix(np.where(adj_w, gc, 0.0)), directed=False)
            sizes = np.bincount(comp)
            src_comp = comp[source]
            orph = np.where(comp != src_comp)[0]
            same_land = landmass[rows[orph]] == landmass[rows[source]]
            dumps.append(dict(
                attempt=int(a), worker=int(args.worker),
                centre=dict(name=names[c], country=ccs[c],
                            lat=float(latlon[c, 0]), lon=float(latlon[c, 1]),
                            coast_km=float(coast_d[c])),
                radius_km=r, n=int(n), pool=int(len(pool)),
                source=dict(name=names[rows[source]], country=ccs[rows[source]],
                            coast_km=float(coast_d[rows[source]])),
                reach_w=float(rec["reach_w"][a]), reach_inf=float(rec["reach_inf"][a]),
                median_nn_km=float(med), cap_km=float(rules.alpha * med),
                n_components=int(ncomp),
                component_sizes=sorted(sizes.tolist(), reverse=True)[:8],
                source_component_size=int(sizes[src_comp]),
                n_orphan=int(len(orph)),
                orphan_same_landmass=int(same_land.sum()),
                orphan_other_landmass=int((~same_land).sum()),
                orphan_no_candidate_edge=int(rec["n_iso_nowater"][a]),
                orphan_water_blocked=int(rec["n_iso_water"][a]),
                orphans=[dict(name=names[rows[o]], country=ccs[rows[o]],
                              coast_km=float(coast_d[rows[o]]),
                              same_landmass=bool(landmass[rows[o]] ==
                                                 landmass[rows[source]]))
                         for o in orph[:12]]))
        if a and a % 2000 == 0:
            el = time.time() - t0
            print(f"  [w{args.worker}] {a}/{N} {a/el:.0f}/s hit {cache.hit_rate:.0%}",
                  flush=True)
    cache.commit()
    np.savez_compressed(args.out, appear_all=appear_all, reach_all=reach_all,
                        **rec)
    Path(str(args.out).replace(".npz", "_dumps.json")).write_text(
        json.dumps(dumps, indent=2, default=float))
    print(f"  [w{args.worker}] done {(time.time()-t0)/60:.1f}m", flush=True)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cities", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--wet-cache", default=str(CACHE/"wet_50m.sqlite"))
    p.add_argument("--attempts", type=int, default=72_000)
    p.add_argument("--workers", type=int, default=36)
    p.add_argument("--seed", type=int, default=770818)
    p.add_argument("--k", type=int, default=6)
    p.add_argument("--alpha", type=float, default=3.0)
    p.add_argument("--w-km", type=float, default=50.0)
    p.add_argument("--n-min", type=int, default=20)
    p.add_argument("--n-max", type=int, default=50)
    p.add_argument("--radius-lo", type=float, default=1500.0)
    p.add_argument("--radius-hi", type=float, default=6000.0)
    p.add_argument("--min-reach-frac", type=float, default=0.5)
    p.add_argument("--detour-tau", type=float, default=1.3)
    p.add_argument("--dump", type=int, default=8)
    p.add_argument("--scratch", default=None)
    p.add_argument("--worker", type=int, default=None, help=argparse.SUPPRESS)
    p.add_argument("--out", default=None, help=argparse.SUPPRESS)
    args = p.parse_args(argv)

    if args.worker is not None:
        worker(args); return 0

    scratch = Path(args.scratch or "/tmp"); scratch.mkdir(parents=True, exist_ok=True)
    outdir = RUNS/"aug18"/"forensics"; outdir.mkdir(parents=True, exist_ok=True)
    per = -(-args.attempts // args.workers)
    outs = [outdir/f"{args.tag}_w{w}.npz" for w in range(args.workers)]
    caches = [scratch/f"wetf_{args.tag}_{w}.sqlite" for w in range(args.workers)]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    print(f"{args.tag}: {args.attempts:,} attempts over {args.workers} workers")
    procs = []
    t0 = time.time()
    for w in range(args.workers):
        shutil.copy(args.wet_cache, caches[w])
        cmd = [sys.executable, "-u", str(Path(__file__).resolve()),
               "--worker", str(w), "--tag", args.tag, "--cities", args.cities,
               "--attempts", str(per), "--seed", str(args.seed + 977*(w+1)),
               "--wet-cache", str(caches[w]), "--out", str(outs[w]),
               "--k", str(args.k), "--alpha", str(args.alpha), "--w-km", str(args.w_km),
               "--n-min", str(args.n_min), "--n-max", str(args.n_max),
               "--radius-lo", str(args.radius_lo), "--radius-hi", str(args.radius_hi),
               "--min-reach-frac", str(args.min_reach_frac),
               "--detour-tau", str(args.detour_tau), "--dump", str(args.dump)]
        log = open(ROOT/"logs"/"aug18"/f"for_{args.tag}_p{w}.log", "w")
        procs.append(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env))
        time.sleep(0.1)
    bad = [w for w, pr in enumerate(procs) if pr.wait() != 0]
    if bad:
        raise SystemExit(f"workers {bad} failed -- logs/aug18/for_{args.tag}_p*.log")
    print(f"done in {(time.time()-t0)/60:.1f} min")
    sys.path.insert(0, str(ROOT/'scripts'))
    from attempt_log import merge_back
    added = merge_back(Path(args.wet_cache), caches)
    print(f'merged {added:,} new wet rows')
    for c in caches:
        c.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
