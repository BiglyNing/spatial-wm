#!/usr/bin/env python3
"""
Parallel corpus generation (§2.3) -- the CPU job the plan always called for.

  python3 scripts/generate_parallel.py --tag main2k --examples 470000 --workers 32 \
      --min-population 250000 --radius-lo 1500 --radius-hi 6000

Generation is embarrassingly parallel: every example is an independent draw. It was
nevertheless running single-threaded on a 40-core machine, which is where the 19-hour
estimate came from.

The one thing that is NOT safely shared is the wet cache. `/bigtemp` is NFS, and
SQLite's WAL mode needs shared memory that NFS does not provide, so concurrent writers
to one file risk lock errors at best and corruption at worst -- observed directly: a
second process against the live cache fails with "database is locked". So each worker
gets a private copy on node-local disk, and the newly computed pairs are merged back
into the shared cache at the end. Nothing is lost and nothing is contended.

Workers use different seeds, so their draws are independent; shards are renumbered into
one directory afterwards and the exposure tallies are summed.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "data" / "examples"
CACHE = ROOT / "data" / "cache"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tag", required=True)
    p.add_argument("--examples", type=int, required=True)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--scratch", default="/tmp", help="node-local dir for worker caches")
    p.add_argument("--shard-size", type=int, default=10_000)
    # passed straight through to build_dataset
    p.add_argument("--min-population", type=int, default=None)
    p.add_argument("--max-cities", type=int, default=None)
    p.add_argument("--radius-lo", type=float, default=1500.0)
    p.add_argument("--radius-hi", type=float, default=6000.0)
    p.add_argument("--n-min", type=int, default=20)
    p.add_argument("--n-max", type=int, default=50)
    p.add_argument("--w-km", type=float, default=50.0)
    p.add_argument("--water-rule", default="max", choices=["max", "sum"])
    p.add_argument("--merge-only", action="store_true",
                   help="skip generation and merge worker directories that already "
                        "exist. Recovers the output of a run where some workers died.")
    args = p.parse_args(argv)

    master = CACHE / "wet_50m.sqlite"
    scratch = Path(args.scratch)
    # Force the schema migration on the master *before* the workers copy it, so every
    # copy has the wet_max_km column and the merge below is column-for-column.
    sys.path.insert(0, str(ROOT / "src"))
    from swm.geo import WetCache  # noqa: E402
    WetCache(master)
    per = -(-args.examples // args.workers)          # ceil
    t0 = time.time()
    print(f"{args.examples:,} examples over {args.workers} workers "
          f"({per:,} each); master cache {master.stat().st_size / 1e6:.0f} MB")

    procs = []
    if args.merge_only:
        found = sorted(int(d.name.rsplit("_p", 1)[1])
                       for d in EXAMPLES.glob(f"{args.tag}_p*")
                       if (d / "generation_summary.json").exists())
        print(f"merge-only: {len(found)} worker directories with completed output")
        procs = [(i, None, scratch / f"swm_wet_{args.tag}_{i}.sqlite") for i in found]
    for i in ([] if args.merge_only else range(args.workers)):
        wet = scratch / f"swm_wet_{args.tag}_{i}.sqlite"
        shutil.copy(master, wet)                     # private, writable copy
        cmd = [sys.executable, "-u", str(ROOT / "scripts" / "build_dataset.py"),
               "--tag", f"{args.tag}_p{i}", "--seed", str(args.seed + 1000 * (i + 1)),
               "--examples", str(per), "--shard-size", str(args.shard_size),
               "--wet-cache", str(wet), "--radius-lo", str(args.radius_lo),
               "--radius-hi", str(args.radius_hi), "--n-min", str(args.n_min),
               "--n-max", str(args.n_max), "--w-km", str(args.w_km),
               "--water-rule", args.water_rule]
        if args.min_population:
            cmd += ["--min-population", str(args.min_population)]
        if args.max_cities:
            cmd += ["--max-cities", str(args.max_cities)]
        log = open(ROOT / "logs" / f"gen_{args.tag}_p{i}.log", "w")
        # One BLAS thread per worker. Unset, numpy spawns one per core (40), so 32
        # workers ask for ~1280 threads against a 2000 ulimit -- four died at startup
        # with "Resource temporarily unavailable". The matrices here are 50x50, so
        # threaded BLAS buys nothing and the oversubscription cost throughput too.
        env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                   MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
        procs.append((i, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                          env=env), wet))
        time.sleep(0.3)                              # stagger the city-index reads

    failed = [i for i, pr, _ in procs if pr is not None and pr.wait() != 0]
    if failed:
        print(f"!! workers {failed} failed -- see logs/gen_{args.tag}_p*.log")
        return 1
    print(f"all workers done in {(time.time() - t0) / 60:.1f} min")

    # -- merge shards ---------------------------------------------------
    out = EXAMPLES / args.tag
    out.mkdir(parents=True, exist_ok=True)
    n_shard = 0
    total = 0
    exposure: Counter = Counter()
    reject: Counter = Counter()
    attempted = 0
    for i, _, _ in procs:
        d = EXAMPLES / f"{args.tag}_p{i}"
        for sh in sorted(d.glob("shard_*.npz")):
            shutil.move(str(sh), out / f"shard_{n_shard:05d}.npz")
            shutil.move(str(sh.with_suffix(".meta.json")),
                        out / f"shard_{n_shard:05d}.meta.json")
            n_shard += 1
        ep = d / "exposure.npz"
        if ep.exists():
            z = np.load(ep)
            for c, v in zip(z["city_id"], z["on_path_count"]):
                exposure[int(c)] += int(v)
        sp = d / "generation_summary.json"
        if sp.exists():
            s = json.loads(sp.read_text())
            total += s.get("n_examples", 0)
            attempted += s.get("attempted", 0)
            reject.update(s.get("rejections", {}))
            summary = s
        shutil.rmtree(d, ignore_errors=True)

    ids = np.array(sorted(exposure), dtype=np.int32)
    np.savez_compressed(out / "exposure.npz", city_id=ids,
                        on_path_count=np.array([exposure[int(i)] for i in ids],
                                               dtype=np.int32))
    summary.update({"n_examples": total, "attempted": attempted,
                    "acceptance_rate": total / max(1, attempted),
                    "rejections": dict(reject), "workers": args.workers,
                    "seconds": time.time() - t0})
    (out / "generation_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"merged {n_shard} shards, {total:,} examples -> {out}")

    # -- merge the caches back ------------------------------------------
    con = sqlite3.connect(master, timeout=120.0)
    before = con.execute("SELECT COUNT(*) FROM wet").fetchone()[0]
    for _, _, wet in procs:
        if not wet.exists():
            continue
        con.execute("ATTACH DATABASE ? AS w", (str(wet),))
        con.execute("INSERT OR IGNORE INTO wet (i, j, gc_km, wet_km, wet_max_km) "
                    "SELECT i, j, gc_km, wet_km, wet_max_km FROM w.wet")
        # A master row predating the max rule keeps its NULL under OR IGNORE; if a
        # worker computed the longest crossing for that pair, take it.
        con.execute("UPDATE wet SET wet_max_km = ("
                    " SELECT w.wet.wet_max_km FROM w.wet"
                    " WHERE w.wet.i = wet.i AND w.wet.j = wet.j)"
                    " WHERE wet_max_km IS NULL")
        con.commit()
        con.execute("DETACH DATABASE w")
        wet.unlink(missing_ok=True)
    after = con.execute("SELECT COUNT(*) FROM wet").fetchone()[0]
    con.close()
    print(f"wet cache {before:,} -> {after:,} pairs (+{after - before:,})")
    print(f"TOTAL {(time.time() - t0) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
