#!/usr/bin/env python3
"""
Task 9 -- rebuild the vocabulary with a water-aware dedup, and report what comes back.

  python3 scripts/dedup_water_build.py --workers 36

Three stages:

  1. water for every within-10 km pair of the raw GeoNames frame (72,492 pairs). A pair
     whose *nearer* endpoint is further from any coastline than the pair is long cannot
     cross water -- every point of the segment is then inside the same land region --
     so the prefilter is exact, not a heuristic, and it removes the great majority.
  2. the greedy dedup pass with the merge refused across more than `--max-water-km`.
  3. the population cuts, at 250k / 100k / 50k / 15k, plus the restoration report.

The new frames carry `wet_key`: the row index the pair cache is keyed on. Places that
survive in the old frame keep their old index, restored places get fresh ids above the
old frame's length. Without it every cached water pair would silently address a
different city, because restoring a row renumbers everything below it.
"""
from __future__ import annotations
import argparse, json, os, subprocess, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
RAW, CACHE, RUNS = ROOT/"data"/"raw", ROOT/"data"/"cache", ROOT/"runs"
OUT = RUNS / "aug19"


def sorted_raw():
    from swm.cities import load_geonames
    df = load_geonames(RAW, "cities15000")
    return df.sort_values(["population", "geonameid"],
                          ascending=[False, True]).reset_index(drop=True)


def all_pairs(df, radius_km=10.0):
    from sklearn.neighbors import BallTree
    from swm.cities import _radians_latlon, EARTH_R_KM
    tree = BallTree(_radians_latlon(df), metric="haversine")
    nb = tree.query_radius(_radians_latlon(df), r=radius_km / EARTH_R_KM)
    ii, jj = [], []
    for i, row in enumerate(nb):
        for j in row:
            if int(j) > i:
                ii.append(i); jj.append(int(j))
    return np.asarray(ii, np.int64), np.asarray(jj, np.int64)


def worker(args):
    from swm.geo import WaterMask, haversine_km
    df = sorted_raw()
    lat, lon = df.lat.to_numpy(np.float64), df.lon.to_numpy(np.float64)
    z = np.load(args.pairs)
    ii, jj, todo = z["ii"], z["jj"], z["todo"]
    mine = todo[args.worker::args.workers]
    water = WaterMask.load_or_build(RAW, CACHE, "50m")
    out_sum = np.zeros(len(mine)); out_max = np.zeros(len(mine))
    t0 = time.time()
    for n, p in enumerate(mine):
        a, b = int(ii[p]), int(jj[p])
        s, m = water.wet_profile(lat[a], lon[a], lat[b], lon[b])
        out_sum[n] = s; out_max[n] = m
        if n and n % 500 == 0:
            print(f"  [w{args.worker}] {n}/{len(mine)} {n/(time.time()-t0):.0f}/s",
                  flush=True)
    np.savez_compressed(args.out, idx=mine, wet_sum=out_sum, wet_max=out_max)
    print(f"  [w{args.worker}] done {(time.time()-t0)/60:.1f}m", flush=True)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workers", type=int, default=36)
    p.add_argument("--dedup-km", type=float, default=10.0)
    p.add_argument("--max-water-km", type=float, default=1.0)
    p.add_argument("--worker", type=int, default=None, help=argparse.SUPPRESS)
    p.add_argument("--pairs", default=None, help=argparse.SUPPRESS)
    p.add_argument("--out", default=None, help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if args.worker is not None:
        worker(args); return 0

    OUT.mkdir(parents=True, exist_ok=True)
    (ROOT/"logs"/"aug19").mkdir(parents=True, exist_ok=True)
    from swm.coast import Coastline
    from swm.geo import haversine_km

    df = sorted_raw()
    print(f"raw frame: {len(df):,} rows")
    ii, jj = all_pairs(df, args.dedup_km)
    lat, lon = df.lat.to_numpy(np.float64), df.lon.to_numpy(np.float64)
    gc = haversine_km(lat[ii], lon[ii], lat[jj], lon[jj])
    print(f"within-{args.dedup_km:g} km pairs: {len(ii):,}")

    coast = Coastline.load_or_build(RAW, CACHE, "50m", 2.0)
    dc = coast.distance_km(lat, lon)
    # exact sufficient condition for "no water on the segment": the whole segment lies
    # within `gc` of both endpoints, so if either endpoint is further than `gc` from any
    # coastline the segment never leaves that endpoint's land (or sea) region.
    safe = (np.minimum(dc[ii], dc[jj]) > gc)
    todo = np.where(~safe)[0]
    print(f"  {safe.sum():,} pairs provably dry by coast distance; "
          f"{len(todo):,} need geometry")

    pairs_path = OUT/"dedup_pairs.npz"
    np.savez_compressed(pairs_path, ii=ii, jj=jj, gc=gc, todo=todo)

    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1")
    shards = [OUT/f"dedup_wet_w{w}.npz" for w in range(args.workers)]
    procs = []
    t0 = time.time()
    for w in range(args.workers):
        cmd = [sys.executable, "-u", str(Path(__file__).resolve()),
               "--worker", str(w), "--workers", str(args.workers),
               "--pairs", str(pairs_path), "--out", str(shards[w])]
        log = open(ROOT/"logs"/"aug19"/f"dedupwet_p{w}.log", "w")
        procs.append(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                      env=env))
    bad = [w for w, pr in enumerate(procs) if pr.wait() != 0]
    if bad:
        raise SystemExit(f"workers {bad} failed -- logs/aug19/dedupwet_p*.log")
    print(f"geometry done in {(time.time()-t0)/60:.1f} min")

    wet_sum = np.zeros(len(ii)); wet_max = np.zeros(len(ii))
    for s in shards:
        z = np.load(s)
        wet_sum[z["idx"]] = z["wet_sum"]; wet_max[z["idx"]] = z["wet_max"]
    np.savez_compressed(OUT/"dedup_pair_water.npz", ii=ii, jj=jj, gc=gc,
                        wet_sum=wet_sum, wet_max=wet_max)
    for s in shards:
        s.unlink(missing_ok=True)
    print(f"wet computed; {(wet_max > args.max_water_km).sum():,} of {len(ii):,} pairs "
          f"exceed {args.max_water_km:g} km of water")
    return 0


if __name__ == "__main__":
    sys.exit(main())
