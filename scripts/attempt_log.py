#!/usr/bin/env python3
"""
Log every generation attempt, accepted or rejected, with the covariates the filter and
threshold diagnostics need (Tasks 2 and 5).

  python3 scripts/attempt_log.py --cities <parquet> --attempts 200000 --workers 36

This reproduces `Generator.attempt` exactly -- same RNG consumption order, same edge
rules, same rejection tests -- but records the intermediate quantities the generator
throws away: the window centre, the reachable fraction *before* the 0.5 test, the
per-attempt realized cap, and the rejection reason. Nothing here changes generation;
it is the same draws with the instrumentation left in.
"""
from __future__ import annotations
import argparse, json, os, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
RAW, CACHE, RUNS = ROOT/"data"/"raw", ROOT/"data"/"cache", ROOT/"runs"

STATUS = {"accept": 0, "empty_window": 1, "disconnected": 2, "no_detour": 3}


def worker(args) -> None:
    from swm.cities import CityIndex, EARTH_R_KM
    from swm.geo import WaterMask, WetCache, pairwise_haversine_km
    from swm.graph import (EdgeRules, build_subset_graph, detour_ratios,
                           shortest_paths)

    idx = CityIndex.load(Path(args.cities))
    water = WaterMask.load_or_build(RAW, CACHE, "50m")
    # The wet cache is keyed on the row index of the *full* 22,879-city frame. For a
    # vocabulary that is a population prefix of that frame the two coincide, which is
    # why every run so far could pass local indices. An augmented vocabulary is not a
    # prefix, so it carries `global_id` and that is what the cache must be given --
    # passing local indices there would return another city pair's water silently.
    gid = (idx.df.global_id.to_numpy() if "global_id" in idx.df.columns
           else idx.df.city_id.to_numpy()).astype(np.int64)
    full = CityIndex.load(CACHE / "cities_cities15000.parquet")
    cache = WetCache(Path(args.wet_cache), water,
                     full.df.lat.to_numpy(), full.df.lon.to_numpy())
    rules = EdgeRules(k=args.k, alpha=args.alpha, w_km=args.w_km,
                      water_rule=args.water_rule)
    tree = idx.tree()
    latlon = idx.df[["lat", "lon"]].to_numpy(dtype=np.float64)
    latlon_rad = idx.latlon_rad
    rng = np.random.default_rng(args.seed)
    V = idx.n

    N = args.attempts
    centre = np.zeros(N, np.int32); radius = np.zeros(N, np.float32)
    pool_sz = np.zeros(N, np.int32); nsub = np.zeros(N, np.int16)
    src_id = np.full(N, -1, np.int32); reach = np.full(N, np.nan, np.float32)
    detour = np.full(N, np.nan, np.float32); status = np.zeros(N, np.int8)
    mednn = np.full(N, np.nan, np.float32); extent = np.full(N, np.nan, np.float32)
    nvalid = np.zeros(N, np.int16); nedge = np.zeros(N, np.int32)
    maxhop = np.full(N, np.nan, np.float32)
    appear = np.zeros(V, np.int64)      # times a city sits in an accepted subset
    labelled = np.zeros(V, np.int64)    # times it carries a finite label
    t0 = time.time()

    for a in range(N):
        c = int(rng.integers(V))
        r = float(np.exp(rng.uniform(np.log(args.radius_lo), np.log(args.radius_hi))))
        centre[a] = c; radius[a] = r
        pool = tree.query_radius(latlon_rad[c:c+1], r=r / EARTH_R_KM)[0]
        pool_sz[a] = len(pool)
        if len(pool) < args.n_min:
            status[a] = STATUS["empty_window"]
            continue
        n = int(rng.integers(args.n_min, args.n_max + 1))
        n = min(n, len(pool))
        rows = np.sort(rng.choice(pool, size=n, replace=False))
        g = build_subset_graph(rows, latlon[rows],
                               lambda i, j: cache.get(int(gid[i]), int(gid[j]))[1:],
                               rules)
        source = int(rng.integers(n))
        d, pred = shortest_paths(g, source)
        rr = np.isfinite(d); rr[source] = False
        nsub[a] = n; src_id[a] = int(rows[source])
        mednn[a] = g.median_nn_km; extent[a] = float(g.gc.max())
        nedge[a] = int(g.adj.sum() // 2)
        maxhop[a] = float(g.gc[g.adj].max()) if g.adj.any() else 0.0
        reach[a] = rr.sum() / max(1, n - 1)
        if rr.sum() < args.min_reach_frac * (n - 1):
            status[a] = STATUS["disconnected"]
            continue
        ratios = detour_ratios(g, source, d)
        fin = ratios[np.isfinite(ratios)]
        md = float(fin.max()) if fin.size else 0.0
        detour[a] = md
        if md < args.detour_tau:
            status[a] = STATUS["no_detour"]
            continue
        status[a] = STATUS["accept"]
        nvalid[a] = int(rr.sum())
        appear[rows] += 1
        labelled[rows[rr]] += 1
        if a and a % 2000 == 0:
            el = time.time() - t0
            print(f"  [w{args.worker}] {a}/{N} {a/el:.0f}/s eta {(N-a)/(a/el)/60:.1f}m "
                  f"hit {cache.hit_rate:.1%}", flush=True)
    cache.commit()
    np.savez_compressed(args.out, centre=centre, radius=radius, pool_sz=pool_sz,
                        nsub=nsub, src_id=src_id, reach=reach, detour=detour,
                        status=status, mednn=mednn, extent=extent, nvalid=nvalid,
                        nedge=nedge, maxhop=maxhop, appear=appear, labelled=labelled)
    print(f"  [w{args.worker}] done {(time.time()-t0)/60:.1f}m", flush=True)


def merge_back(master: Path, shards: list[Path], attempts: int = 20) -> int:
    """
    Fold worker-computed wet rows into the shared cache so later tasks reuse them.

    Retried per shard with a long busy timeout: any other process reading the cache --
    an audit, a probe -- takes a lock, and a bare merge loses a couple of thousand CPU
    minutes of geometry to `database is locked`. Shards are left on disk by the caller
    until this returns, so a failure here is recoverable.
    """
    import sqlite3, time as _t
    added = 0
    for s in shards:
        if not s.exists():
            continue
        for a in range(attempts):
            try:
                con = sqlite3.connect(master, timeout=300.0)
                con.execute("PRAGMA busy_timeout=300000")
                con.execute("PRAGMA journal_mode=WAL")
                con.execute("ATTACH DATABASE ? AS src", (str(s),))
                before = con.execute("SELECT COUNT(*) FROM wet").fetchone()[0]
                con.execute("INSERT OR IGNORE INTO wet SELECT * FROM src.wet")
                con.commit()
                added += con.execute("SELECT COUNT(*) FROM wet").fetchone()[0] - before
                con.execute("DETACH DATABASE src")
                con.close()
                break
            except sqlite3.OperationalError as e:
                try:
                    con.close()
                except Exception:
                    pass
                if a == attempts - 1:
                    print(f"  merge of {s.name} failed after {attempts} tries: {e}")
                else:
                    _t.sleep(5 * (a + 1))
    return added


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cities", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--wet-cache", default=str(CACHE/"wet_50m.sqlite"))
    p.add_argument("--attempts", type=int, default=200_000)
    p.add_argument("--workers", type=int, default=36)
    p.add_argument("--seed", type=int, default=20260818)
    p.add_argument("--k", type=int, default=6)
    p.add_argument("--alpha", type=float, default=3.0)
    p.add_argument("--w-km", type=float, default=50.0)
    p.add_argument("--water-rule", default="max")
    p.add_argument("--n-min", type=int, default=20)
    p.add_argument("--n-max", type=int, default=50)
    p.add_argument("--radius-lo", type=float, default=1500.0)
    p.add_argument("--radius-hi", type=float, default=6000.0)
    p.add_argument("--min-reach-frac", type=float, default=0.5)
    p.add_argument("--detour-tau", type=float, default=1.3)
    p.add_argument("--scratch", default=None)
    p.add_argument("--keep-shards", action="store_true")
    p.add_argument("--worker", type=int, default=None, help=argparse.SUPPRESS)
    p.add_argument("--out", default=None, help=argparse.SUPPRESS)
    args = p.parse_args(argv)

    if args.worker is not None:
        worker(args); return 0

    scratch = Path(args.scratch or os.environ.get("SCRATCH", "/tmp"))
    scratch.mkdir(parents=True, exist_ok=True)
    outdir = RUNS / "aug18" / "attempts"; outdir.mkdir(parents=True, exist_ok=True)
    per = -(-args.attempts // args.workers)
    outs = [outdir / f"{args.tag}_w{w}.npz" for w in range(args.workers)]
    caches = [scratch / f"wet_{args.tag}_{w}.sqlite" for w in range(args.workers)]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    print(f"{args.tag}: {args.attempts:,} attempts over {args.workers} workers "
          f"({per:,} each)")
    procs = []
    t0 = time.time()
    for w in range(args.workers):
        shutil.copy(args.wet_cache, caches[w])
        cmd = [sys.executable, "-u", str(Path(__file__).resolve()),
               "--worker", str(w), "--tag", args.tag, "--cities", args.cities,
               "--attempts", str(per), "--seed", str(args.seed + 1000*(w+1)),
               "--wet-cache", str(caches[w]), "--out", str(outs[w]),
               "--k", str(args.k), "--alpha", str(args.alpha),
               "--w-km", str(args.w_km), "--water-rule", args.water_rule,
               "--n-min", str(args.n_min), "--n-max", str(args.n_max),
               "--radius-lo", str(args.radius_lo), "--radius-hi", str(args.radius_hi),
               "--min-reach-frac", str(args.min_reach_frac),
               "--detour-tau", str(args.detour_tau)]
        log = open(ROOT/"logs"/"aug18"/f"att_{args.tag}_p{w}.log", "w")
        procs.append(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env))
        time.sleep(0.1)
    bad = [w for w, pr in enumerate(procs) if pr.wait() != 0]
    if bad:
        raise SystemExit(f"workers {bad} failed -- see logs/aug18/att_{args.tag}_p*.log")
    print(f"attempts done in {(time.time()-t0)/60:.1f} min")
    added = merge_back(Path(args.wet_cache), caches)
    print(f"merged {added:,} new wet rows into {args.wet_cache}")
    for c in caches:
        c.unlink(missing_ok=True)
    (RUNS/"aug18"/f"attempt_meta_{args.tag}.json").write_text(json.dumps(vars(args),
                                                                        indent=2,
                                                                        default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
