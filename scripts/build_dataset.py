#!/usr/bin/env python3
"""
Phase 2-4: city index -> water mask -> example shards.

  python3 scripts/build_dataset.py --smoke                 # 200 examples, fast sanity
  python3 scripts/build_dataset.py --examples 50000 --shard-size 10000
  python3 scripts/build_dataset.py --w-km inf --tag winf   # the H4 control corpus

Run `pytest tests/test_water.py` (Gate G1) before trusting anything this produces.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from swm.cities import CityIndex, build as build_cities  # noqa: E402
from swm.generate import GenConfig, Generator, write_shard  # noqa: E402
from swm.geo import WaterMask, WetCache  # noqa: E402
from swm.graph import EdgeRules  # noqa: E402

RAW = ROOT / "data" / "raw"
CACHE = ROOT / "data" / "cache"
EXAMPLES = ROOT / "data" / "examples"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cities", default="cities15000")
    p.add_argument("--min-population", type=int, default=None,
                   help="keep every city at or above this population (§3.1's "
                        "threshold X, stated directly; preferred over --max-cities)")
    p.add_argument("--max-cities", type=int, default=None,
                   help="keep only the top-N cities by population -- the vocabulary "
                        "size knob; see §3.7, it controls whether pairs recur at all")
    p.add_argument("--resolution", default="50m", choices=["50m", "10m"])
    p.add_argument("--examples", type=int, default=50_000)
    p.add_argument("--shard-size", type=int, default=10_000)
    p.add_argument("--smoke", action="store_true",
                   help="200 examples into a scratch tag; for pipeline sanity only")
    p.add_argument("--tag", default="main", help="subdirectory under data/examples/")
    p.add_argument("--seed", type=int, default=0)
    # edge rules
    p.add_argument("--k", type=int, default=6)
    p.add_argument("--alpha", type=float, default=3.0)
    p.add_argument("--w-km", type=float, default=50.0,
                   help="water budget; 0 = land only, inf = no barriers (H4 control)")
    p.add_argument("--water-rule", default="max", choices=["max", "sum"],
                   help="what the water budget is applied to: 'max' = the longest "
                        "single crossing on the edge (the design intent), 'sum' = "
                        "cumulative over-water length (the pre-2026-08-16 rule, kept "
                        "as an ablation)")
    # generation
    p.add_argument("--n-min", type=int, default=20)
    p.add_argument("--n-max", type=int, default=60)
    p.add_argument("--radius-lo", type=float, default=300.0)
    p.add_argument("--radius-hi", type=float, default=3000.0)
    p.add_argument("--detour-tau", type=float, default=1.3)
    p.add_argument("--min-reach-frac", type=float, default=0.5)
    p.add_argument("--rebuild-cities", action="store_true")
    p.add_argument("--wet-cache", default=None,
                   help="override the wet-cache path. Parallel workers each need their "
                        "own: /bigtemp is NFS, and SQLite's WAL mode needs shared memory "
                        "that NFS does not provide, so concurrent writers to one file "
                        "risk corruption. Workers copy the shared cache, write to the "
                        "copy, and the new rows are merged back afterwards (§2.3).")
    args = p.parse_args(argv)

    if args.smoke:
        args.examples, args.shard_size, args.tag = 200, 200, "smoke"
        args.max_cities = args.max_cities or 1500

    # -- city index --------------------------------------------------
    suffix = (f"_pop{args.min_population}" if args.min_population
              else f"_{args.max_cities}" if args.max_cities else "")
    cities_path = CACHE / f"cities_{args.cities}{suffix}.parquet"
    if args.rebuild_cities or not cities_path.exists():
        print(f"[1/4] building city index ({args.cities})")
        index = build_cities(RAW, cities_path, name=args.cities,
                             max_cities=args.max_cities,
                             min_population=args.min_population)
    else:
        print(f"[1/4] loading city index {cities_path.name}")
        index = CityIndex.load(cities_path)
    print(f"      {index.n:,} cities, sha256 {index.hash()[:16]}…")

    # -- water mask --------------------------------------------------
    print(f"[2/4] water mask (Natural Earth {args.resolution})")
    t0 = time.time()
    water = WaterMask.load_or_build(RAW, CACHE, resolution=args.resolution)
    print(f"      ready in {time.time() - t0:.1f}s, sha256 {water.hash[:16]}…")

    # -- generator ---------------------------------------------------
    lat = index.df["lat"].to_numpy()
    lon = index.df["lon"].to_numpy()
    wet_path = (Path(args.wet_cache) if args.wet_cache
                else CACHE / f"wet_{args.resolution}.sqlite")
    cache = WetCache(wet_path, water, lat, lon)
    print(f"[3/4] wet cache: {len(cache):,} pairs already stored")

    rules = EdgeRules(k=args.k, alpha=args.alpha, w_km=args.w_km,
                      water_rule=args.water_rule)
    cfg = GenConfig(n_min=args.n_min, n_max=args.n_max,
                    radius_km_lo=args.radius_lo, radius_km_hi=args.radius_hi,
                    detour_tau=args.detour_tau, min_reach_frac=args.min_reach_frac)
    gen = Generator(index, cache, rules, cfg, seed=args.seed)

    out_dir = EXAMPLES / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    meta_base = {
        "city_index": str(cities_path.name),
        "city_index_sha256": index.hash(),
        "n_cities": index.n,
        "water_resolution": args.resolution,
        "water_sha256": water.hash,
        "edge_rules": rules.as_dict(),
        "gen_config": cfg.as_dict(),
        "seed": args.seed,
    }

    print(f"[4/4] generating {args.examples:,} examples -> {out_dir}")
    t0 = time.time()
    buf, shard_i, total = [], 0, 0
    for ex in gen.generate(args.examples):
        buf.append(ex)
        if len(buf) >= args.shard_size:
            path = out_dir / f"shard_{shard_i:05d}.npz"
            write_shard(path, buf, {**meta_base, "shard": shard_i, "n_examples": len(buf)})
            print(f"      wrote {path.name} ({len(buf)} examples)")
            total += len(buf)
            buf, shard_i = [], shard_i + 1
    if buf:
        path = out_dir / f"shard_{shard_i:05d}.npz"
        write_shard(path, buf, {**meta_base, "shard": shard_i, "n_examples": len(buf)})
        print(f"      wrote {path.name} ({len(buf)} examples)")
        total += len(buf)

    elapsed = time.time() - t0
    summary = {
        **meta_base,
        "n_examples": total,
        "attempted": gen.stats.attempted,
        "acceptance_rate": gen.stats.acceptance_rate,
        "rejections": dict(gen.stats.rejected),
        "wet_cache_pairs": len(cache),
        "wet_cache_hit_rate": cache.hit_rate,
        "seconds": elapsed,
        "examples_per_second": total / elapsed if elapsed else 0.0,
    }
    (out_dir / "generation_summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\ndone: {total:,} examples in {elapsed:.1f}s "
          f"({summary['examples_per_second']:.1f}/s)")
    print(f"  acceptance rate : {gen.stats.acceptance_rate:.1%}")
    print(f"  rejections      : {dict(gen.stats.rejected)}")
    print(f"  wet cache       : {len(cache):,} pairs, hit rate {cache.hit_rate:.1%}")
    print(f"\nNext: python3 scripts/diagnose.py --tag {args.tag}   (Gate G2)")

    # exposure tallies feed the §6 analysis; keep them next to the shards
    import numpy as np
    if gen.stats.exposure:
        ids = np.array(sorted(gen.stats.exposure), dtype=np.int32)
        counts = np.array([gen.stats.exposure[int(i)] for i in ids], dtype=np.int32)
        np.savez_compressed(out_dir / "exposure.npz", city_id=ids, on_path_count=counts)
    return 0


if __name__ == "__main__":
    sys.exit(main())
