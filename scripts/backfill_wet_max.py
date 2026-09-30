#!/usr/bin/env python3
"""
Fill `wet_max_km` -- the longest single over-water crossing -- for every pair already
in the wet cache.

  python3 scripts/backfill_wet_max.py --workers 32

The cache was written when the water budget was cumulative, so it stores only the sum.
The max rule cannot be derived from a sum, so the geometry has to be re-traversed; this
is that batch job. Without it generation still works (WetCache recomputes NULL rows on
demand) but every rule-relevant pair becomes a cache miss and generation slows by
roughly the miss cost, ~8 ms a pair.

Rows with `wet_km = 0` are filled analytically: no water anywhere means no crossing, so
the max is 0. Only the rest are re-traversed.

Coordinates come from the *full* deduped index, not a vocabulary prefix: the cache is
keyed on global `city_id` and holds rows from every corpus ever generated, including
ids well past 2,092.

Workers are processes with private read-only views; each writes its results to a .npy
in scratch and the parent applies them in one transaction. Nothing writes sqlite
concurrently -- /bigtemp is NFS and WAL needs shared memory it does not have (§2.3).
"""

from __future__ import annotations

import argparse
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

RAW = ROOT / "data" / "raw"
CACHE = ROOT / "data" / "cache"


def worker(shard: int, n_shards: int, db: Path, out: Path, cities: Path,
           resolution: str) -> None:
    """Recompute the longest crossing for this worker's slice of the wet rows."""
    from swm.cities import CityIndex
    from swm.geo import WaterMask

    idx = CityIndex.load(cities)
    lat = idx.df["lat"].to_numpy(dtype=np.float64)
    lon = idx.df["lon"].to_numpy(dtype=np.float64)
    water = WaterMask.load_or_build(RAW, CACHE, resolution=resolution)

    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=120.0)
    rows = con.execute(
        "SELECT i, j FROM wet WHERE wet_max_km IS NULL AND wet_km > 0 "
        "ORDER BY i, j").fetchall()
    con.close()
    mine = rows[shard::n_shards]

    res = np.zeros((len(mine), 3), dtype=np.float64)
    t0 = time.time()
    for r, (i, j) in enumerate(mine):
        _, mx = water.wet_profile(lat[i], lon[i], lat[j], lon[j])
        res[r] = (i, j, mx)
        if r and r % 2000 == 0:
            rate = r / (time.time() - t0)
            print(f"  [w{shard}] {r}/{len(mine)}  {rate:.0f} pair/s "
                  f"eta {(len(mine) - r) / rate / 60:.1f} min", flush=True)
    np.save(out, res)
    print(f"  [w{shard}] done {len(mine)} pairs in {(time.time() - t0) / 60:.1f} min",
           flush=True)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--db", default=str(CACHE / "wet_50m.sqlite"))
    p.add_argument("--cities", default=str(CACHE / "cities_cities15000.parquet"),
                   help="full deduped index; the cache is keyed on global city_id")
    p.add_argument("--resolution", default="50m")
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--scratch", default="/tmp")
    p.add_argument("--worker", type=int, default=None, help=argparse.SUPPRESS)
    p.add_argument("--out", default=None, help=argparse.SUPPRESS)
    args = p.parse_args(argv)

    db = Path(args.db)
    if args.worker is not None:
        worker(args.worker, args.workers, db, Path(args.out), Path(args.cities),
               args.resolution)
        return 0

    from swm.geo import WetCache
    WetCache(db)                      # ensure the column exists before anything reads it

    con = sqlite3.connect(db, timeout=120.0)
    total = con.execute("SELECT COUNT(*) FROM wet").fetchone()[0]
    n_dry = con.execute(
        "SELECT COUNT(*) FROM wet WHERE wet_max_km IS NULL AND wet_km = 0").fetchone()[0]
    n_wet = con.execute(
        "SELECT COUNT(*) FROM wet WHERE wet_max_km IS NULL AND wet_km > 0").fetchone()[0]
    print(f"{total:,} cached pairs; {n_dry:,} dry (max = 0 by definition), "
          f"{n_wet:,} to re-traverse")

    if n_dry:
        con.execute("UPDATE wet SET wet_max_km = 0.0 "
                    "WHERE wet_max_km IS NULL AND wet_km = 0")
        con.commit()
        print(f"filled {n_dry:,} dry rows analytically")
    if not n_wet:
        print("nothing to recompute")
        return 0
    con.close()

    scratch = Path(args.scratch)
    t0 = time.time()
    procs = []
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    outs = []
    for w in range(args.workers):
        out = scratch / f"swm_wetmax_{w}.npy"
        outs.append(out)
        cmd = [sys.executable, "-u", str(Path(__file__).resolve()),
               "--db", str(db), "--cities", args.cities, "--resolution", args.resolution,
               "--workers", str(args.workers), "--worker", str(w), "--out", str(out)]
        log = open(ROOT / "logs" / f"backfill_wetmax_p{w}.log", "w")
        procs.append(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                      env=env))
        time.sleep(0.2)
    failed = [w for w, pr in enumerate(procs) if pr.wait() != 0]
    if failed:
        print(f"!! workers {failed} failed -- see logs/backfill_wetmax_p*.log")
        return 1
    print(f"workers done in {(time.time() - t0) / 60:.1f} min")

    res = np.concatenate([np.load(o) for o in outs], axis=0)
    con = sqlite3.connect(db, timeout=300.0)
    con.executemany("UPDATE wet SET wet_max_km = ? WHERE i = ? AND j = ?",
                    [(float(m), int(i), int(j)) for i, j, m in res])
    con.commit()
    left = con.execute("SELECT COUNT(*) FROM wet WHERE wet_max_km IS NULL").fetchone()[0]

    # A sanity assertion the rule change depends on: the longest single crossing can
    # never exceed the cumulative length, and must be positive wherever water was found.
    bad = con.execute("SELECT COUNT(*) FROM wet WHERE wet_max_km > wet_km + 1e-6 "
                      "OR (wet_km > 0 AND wet_max_km <= 0)").fetchone()[0]
    rescued = con.execute("SELECT COUNT(*) FROM wet "
                          "WHERE wet_km > 50 AND wet_max_km <= 50").fetchone()[0]
    print(f"updated {len(res):,} rows; {left:,} still NULL; {bad} inconsistent")
    print(f"pairs that the max rule admits at W=50 but the sum rule rejected: "
          f"{rescued:,}")
    con.close()
    for o in outs:
        o.unlink(missing_ok=True)
    if bad:
        print("!! inconsistent rows present -- do not generate on this cache")
        return 1
    print(f"TOTAL {(time.time() - t0) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
