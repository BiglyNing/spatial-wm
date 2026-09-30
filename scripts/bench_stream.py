#!/usr/bin/env python3
"""
Measure fresh-per-batch generation throughput at the selected operating point.

The question this answers is not "how fast is the generator" but "does it keep ahead
of the GPU". §27e answered that with an estimate on both sides -- 1,717 examples/s from
38 workers against a *projected* GPU demand of 614/s, for 2.8x headroom. Both halves
have now been measured instead, and the second one moved a lot (§28c), so the ratio is
re-derived here from the measurement rather than carried over.

  python scripts/bench_stream.py --workers 20 --batches 200
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from swm.generate import GenConfig                     # noqa: E402
from swm.graph import EdgeRules                        # noqa: E402
from swm.stream import FreshBatches, StreamSpec, split_centres  # noqa: E402

CACHE, RAW, RUNS = ROOT / "data" / "cache", ROOT / "data" / "raw", ROOT / "runs"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--batches", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--alpha", type=float, default=19.0247)
    p.add_argument("--n", type=int, default=250)
    p.add_argument("--radius", type=float, default=3000.0)
    p.add_argument("--holdout-frac", type=float, default=0.1)
    p.add_argument("--wet-cache", default=str(CACHE / "wet_50m.sqlite"))
    p.add_argument("--gpu-s-per-step", type=float, default=None,
                   help="measured GPU step time, to report the real headroom")
    p.add_argument("--out", default="")
    a = p.parse_args(argv)

    rules = EdgeRules(k=6, alpha=a.alpha, w_km=50.0, water_rule="max",
                      cap_mode="winlocal", cap_c=4, cap_f="max")
    cfg = GenConfig(n_min=a.n, n_max=a.n, pool_min=20,
                    radius_km_lo=a.radius, radius_km_hi=a.radius,
                    detour_tau=1.3, min_reach_frac=0.5)
    import pandas as pd
    cities = CACHE / "cities_cities15000_wdedup_pop50000.parquet"
    V = len(pd.read_parquet(cities, columns=["lat"]))
    train_c, held_c = split_centres(V, a.holdout_frac, seed=0)
    print(f"V={V:,}  train centres {len(train_c):,}  held out {len(held_c):,}")

    spec = StreamSpec(
        cities_path=cities, cache_dir=CACHE, raw_dir=RAW,
        wet_cache_path=Path(a.wet_cache), rules=rules, cfg=cfg, centres=train_c,
        window_scales_stem=str(RUNS / "aug21" / f"win_pop50k_r{a.radius:.0f}_c4"),
        batch_size=a.batch_size, n_max=a.n, seed=0, n_workers=a.workers)

    # The queue holds `queue_batches * n_workers` batches, all of them filled during
    # worker startup while nothing is consuming. Timing fewer batches than that measures
    # the buffer draining, not the generator: it returns absurd rates (99,457 ex/s
    # observed) and, worse, plausible-but-wrong ones when the buffer is only partly
    # full. Discard a full buffer's worth before timing anything.
    warm = spec.queue_batches * spec.n_workers
    if a.batches < 2 * warm:
        raise SystemExit(f"--batches {a.batches} is not enough: the queue buffers "
                         f"{warm} batches, so use at least {2 * warm}.")
    print(f"starting {a.workers} workers, discarding {warm} buffered batches ...",
          flush=True)
    with FreshBatches(spec) as stream:
        it = iter(stream)
        for _ in range(warm):
            next(it)                          # drain the startup buffer
        t0 = time.perf_counter()
        got, attempted, accepted = 0, 0, 0
        per_worker = {}
        for b in it:
            got += 1
            per_worker[b["_worker"]] = (b["_attempted"], b["_accepted"])
            if got >= a.batches:
                break
        wall = time.perf_counter() - t0
        stall = stream.stall_fraction

    ex = got * a.batch_size
    rate = ex / wall
    attempted = sum(v[0] for v in per_worker.values())
    accepted = sum(v[1] for v in per_worker.values())
    res = {
        "workers": a.workers, "batch_size": a.batch_size, "batches": got,
        "examples": ex, "wall_s": wall,
        "examples_per_s": rate,
        "examples_per_s_per_worker": rate / a.workers,
        "acceptance_rate": accepted / attempted if attempted else None,
        "consumer_stall_fraction": stall,
        "spec": spec.as_dict(),
    }
    if a.gpu_s_per_step:
        demand = a.batch_size / a.gpu_s_per_step
        res["gpu_demand_examples_per_s"] = demand
        res["headroom"] = rate / demand
        res["gpu_s_per_step"] = a.gpu_s_per_step
    print(json.dumps(res, indent=2))
    print(f"\n{rate:,.0f} examples/s from {a.workers} workers "
          f"({rate/a.workers:,.0f}/s each)")
    if a.gpu_s_per_step:
        print(f"GPU demand {res['gpu_demand_examples_per_s']:,.0f}/s at "
              f"{a.gpu_s_per_step*1000:.0f} ms/step  ->  headroom "
              f"{res['headroom']:.2f}x")
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
