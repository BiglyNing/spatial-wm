#!/usr/bin/env python3
"""
Precompute a dense longest-single-crossing matrix for one vocabulary.

  python3 scripts/wetmat.py --cities <parquet> --tag pop250k_wd --max-km 3000

Every sweep in this batch resolves the same vocabulary's pairs tens of millions of times.
Going through `WetCache` per pair costs an sqlite round trip and, on a miss, a shapely
intersection; at n=500 subsets that is the whole run time. Computing the pairs once into
a dense [V, V] float32 array makes every later subset a numpy slice.

Pairs longer than `--max-km` are left at -1 ("not computed") rather than 0 or inf, since
either constant would silently decide admissibility for a pair nobody measured. No
candidate edge in this batch approaches 3,000 km -- the realized cap is ~700 km -- but
the sweep asserts on -1 rather than trusting that.

Rows already in `wet_50m.sqlite` are reused; only genuinely new pairs are computed, and
they are merged back so the next run is cheaper. The cache is keyed on `global_id`
(the water-aware frame's `wet_key`), never on the vocabulary row index.
"""
from __future__ import annotations
import argparse, os, subprocess, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
RAW, CACHE, RUNS = ROOT/"data"/"raw", ROOT/"data"/"cache", ROOT/"runs"
OUT = RUNS/"aug19"


def pair_list(df, max_km):
    from sklearn.neighbors import BallTree
    from swm.cities import _radians_latlon, EARTH_R_KM
    ll = _radians_latlon(df)
    tree = BallTree(ll, metric="haversine")
    nb = tree.query_radius(ll, r=max_km / EARTH_R_KM)
    ii, jj = [], []
    for i, row in enumerate(nb):
        r = row[row > i]
        ii.append(np.full(len(r), i, np.int32)); jj.append(r.astype(np.int32))
    return np.concatenate(ii), np.concatenate(jj)


def worker(args):
    from swm.geo import WaterMask
    z = np.load(args.pairs)
    lat, lon, ii, jj, todo = z["lat"], z["lon"], z["ii"], z["jj"], z["todo"]
    mine = todo[args.worker::args.workers]
    water = WaterMask.load_or_build(RAW, CACHE, "50m")
    wm = np.zeros(len(mine)); ws = np.zeros(len(mine))
    t0 = time.time()
    for n, p in enumerate(mine):
        a, b = int(ii[p]), int(jj[p])
        s, m = water.wet_profile(lat[a], lon[a], lat[b], lon[b])
        ws[n] = s; wm[n] = m
        if n and n % 5000 == 0:
            print(f"  [w{args.worker}] {n}/{len(mine)} {n/(time.time()-t0):.0f}/s",
                  flush=True)
    np.savez_compressed(args.out, idx=mine, wet_sum=ws, wet_max=wm)
    print(f"  [w{args.worker}] done {(time.time()-t0)/60:.1f}m", flush=True)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cities", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--max-km", type=float, default=3000.0)
    p.add_argument("--workers", type=int, default=38)
    p.add_argument("--wet-cache", default=str(CACHE/"wet_50m.sqlite"))
    p.add_argument("--worker", type=int, default=None, help=argparse.SUPPRESS)
    p.add_argument("--pairs", default=None, help=argparse.SUPPRESS)
    p.add_argument("--out", default=None, help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if args.worker is not None:
        worker(args); return 0

    import sqlite3
    OUT.mkdir(parents=True, exist_ok=True)
    (ROOT/"logs"/"aug19").mkdir(parents=True, exist_ok=True)
    dst = OUT / f"wetmat_{args.tag}.npz"

    df = pd.read_parquet(args.cities)
    V = len(df)
    gid = (df.global_id.to_numpy() if "global_id" in df.columns
           else df.city_id.to_numpy()).astype(np.int64)
    lat = df.lat.to_numpy(np.float64); lon = df.lon.to_numpy(np.float64)
    ii, jj = pair_list(df, args.max_km)
    print(f"{args.tag}: {V:,} cities, {len(ii):,} pairs within {args.max_km:g} km")

    wet = np.full((V, V), -1.0, dtype=np.float32)
    np.fill_diagonal(wet, 0.0)

    # -- reuse what the shared cache already holds --------------------------
    con = sqlite3.connect(args.wet_cache, timeout=300.0)
    con.execute("PRAGMA busy_timeout=300000")
    con.execute("CREATE TEMP TABLE v(id INTEGER PRIMARY KEY)")
    con.executemany("INSERT OR IGNORE INTO v VALUES(?)", [(int(x),) for x in gid])
    row_of = {int(g): i for i, g in enumerate(gid)}
    got = 0
    for a, b, wmx in con.execute(
            "SELECT i, j, wet_max_km FROM wet WHERE wet_max_km IS NOT NULL "
            "AND i IN (SELECT id FROM v) AND j IN (SELECT id FROM v)"):
        u, v = row_of.get(a), row_of.get(b)
        if u is None or v is None:
            continue
        wet[u, v] = wet[v, u] = wmx
        got += 1
    con.close()
    print(f"  {got:,} pairs from the shared cache")

    todo = np.where(wet[ii, jj] < 0)[0]
    print(f"  {len(todo):,} pairs need geometry")

    if len(todo):
        pairs_path = OUT/f"wetpairs_{args.tag}.npz"
        np.savez(pairs_path, lat=lat, lon=lon, ii=ii, jj=jj, todo=todo)
        env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                   MKL_NUM_THREADS="1")
        shards = [OUT/f"wm_{args.tag}_w{w}.npz" for w in range(args.workers)]
        procs = []
        t0 = time.time()
        for w in range(args.workers):
            cmd = [sys.executable, "-u", str(Path(__file__).resolve()),
                   "--worker", str(w), "--workers", str(args.workers),
                   "--cities", args.cities, "--tag", args.tag,
                   "--pairs", str(pairs_path), "--out", str(shards[w])]
            log = open(ROOT/"logs"/"aug19"/f"wm_{args.tag}_p{w}.log", "w")
            procs.append(subprocess.Popen(cmd, stdout=log,
                                          stderr=subprocess.STDOUT, env=env))
        bad = [w for w, pr in enumerate(procs) if pr.wait() != 0]
        if bad:
            raise SystemExit(f"workers {bad} failed -- logs/aug19/wm_{args.tag}_p*.log")
        print(f"  geometry done in {(time.time()-t0)/60:.1f} min")
        rows = []
        for s in shards:
            z = np.load(s)
            a, b = ii[z["idx"]], jj[z["idx"]]
            wet[a, b] = z["wet_max"]; wet[b, a] = z["wet_max"]
            rows.append((gid[a], gid[b], z["wet_sum"], z["wet_max"]))
            s.unlink(missing_ok=True)
        pairs_path.unlink(missing_ok=True)
        # merge back so the next vocabulary and every later task reuse them
        from swm.geo import haversine_km
        con = sqlite3.connect(args.wet_cache, timeout=300.0)
        con.execute("PRAGMA busy_timeout=300000"); con.execute("PRAGMA journal_mode=WAL")
        ins = 0
        for ga, gb, ws, wmx in rows:
            lo, hi = np.minimum(ga, gb), np.maximum(ga, gb)
            la = np.where(ga <= gb, lat[row_of_arr(row_of, ga)], lat[row_of_arr(row_of, gb)])
            gcv = haversine_km(lat[[row_of[int(x)] for x in ga]],
                               lon[[row_of[int(x)] for x in ga]],
                               lat[[row_of[int(x)] for x in gb]],
                               lon[[row_of[int(x)] for x in gb]])
            con.executemany("INSERT OR IGNORE INTO wet VALUES (?,?,?,?,?)",
                            list(zip(lo.tolist(), hi.tolist(), gcv.tolist(),
                                     ws.tolist(), wmx.tolist())))
            ins += len(lo)
        con.commit(); con.close()
        print(f"  merged {ins:,} rows back into the shared cache")

    np.savez_compressed(dst, wet_max=wet, global_id=gid, max_km=args.max_km)
    print(f"wrote {dst}")
    return 0


def row_of_arr(row_of, g):
    return [row_of[int(x)] for x in g]


if __name__ == "__main__":
    sys.exit(main())
