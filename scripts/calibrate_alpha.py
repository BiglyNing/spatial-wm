#!/usr/bin/env python3
"""
Calibrate the length-cap alpha to a target *realized cap* in km, through the
production generator.

Why this is not a constant. Alpha is a multiplier on a reference statistic, and the
statistic depends on the frame: under `winlocal`, s_i is the mean distance to the c
nearest cities in the window pool, which shrinks roughly as 1/sqrt(V). The same alpha
therefore means a different admitted edge length in every vocabulary, and alpha is never
comparable across frames (§23a). The realized cap in km is, so that is what is held
fixed and alpha is solved for.

Nor is it transferable across *code paths*. §26h's alpha=18.9533 was calibrated inside
`scripts/vocab_grid.py`, which reads great-circle distances from a dense precomputed
matrix; `swm.generate` recomputes them per subset with `pairwise_haversine_km`. The two
disagree slightly, which moves the locality edge set slightly, which moves the mean the
cap is averaged over. Recalibrating here is what makes the number the *generator's*.

Alpha enters the cap linearly and the locality mask does not depend on it, so the
realized cap is exactly linear in alpha: one pass at alpha=1 fixes it.

  python3 scripts/calibrate_alpha.py --frame pop50k --n 250 --radius 3000 \
      --target-cap 1600 --attempts 20000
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

from swm.cities import CityIndex          # noqa: E402
from swm.generate import GenConfig, Generator, WindowScales  # noqa: E402
from swm.geo import WaterMask, WetCache   # noqa: E402
from swm.graph import EdgeRules           # noqa: E402
from swm.locks import single_writer, write_json_guarded  # noqa: E402

RAW, CACHE = ROOT / "data" / "raw", ROOT / "data" / "cache"
RUNS = ROOT / "runs"

FRAMES = {
    "pop250k": "cities_cities15000_wdedup_pop250000.parquet",
    "pop100k": "cities_cities15000_wdedup_pop100000.parquet",
    "pop50k":  "cities_cities15000_wdedup_pop50000.parquet",
    "pop15k":  "cities_cities15000_wdedup_pop15000.parquet",
}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--frame", default="pop50k", choices=sorted(FRAMES))
    p.add_argument("--n", type=int, default=250)
    p.add_argument("--radius", type=float, default=3000.0)
    p.add_argument("--k", type=int, default=6)
    p.add_argument("--cap-c", type=int, default=4)
    p.add_argument("--cap-f", default="max", choices=["max", "min", "arith", "geo"])
    p.add_argument("--target-cap", type=float, default=1600.0,
                   help="realized cap in km to solve alpha for (§26h's ladder top)")
    p.add_argument("--pool-min", type=int, default=20,
                   help="window floor, kept separate from n (§28a). 20 is what "
                        "vocab_grid.py/sweep_nr.py used, so it is what the operating "
                        "point's published numbers were measured under.")
    p.add_argument("--attempts", type=int, default=20_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--window-scales", default=None,
                   help="precomputed table stem; default is the frame's r/c table")
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)

    cities_path = CACHE / FRAMES[a.frame]
    index = CityIndex.load(cities_path)
    print(f"frame {a.frame}: V={index.n:,} cities  ({cities_path.name})")

    stem = a.window_scales or str(
        RUNS / "aug21" / f"win_{a.frame}_r{a.radius:.0f}_c{a.cap_c}")
    wscales = WindowScales.load(stem, a.radius, a.cap_c)
    rs = np.random.default_rng(0)
    wscales.verify(index.latlon_rad, rs.integers(wscales.n_centres, size=32))
    print(f"window scales: {wscales.n_centres:,} centres, verified on 32")

    # alpha=1: the cap admits almost nothing, so no water lookup is ever reached and
    # the pass costs only the k-NN. The realized cap is measured over *locality*
    # edges, which do not depend on alpha, so this measures the base cleanly.
    water = WaterMask.load_or_build(RAW, CACHE, resolution="50m")
    cache = WetCache.for_frame(CACHE / "wet_50m.sqlite", water, index, CACHE)

    rules = EdgeRules(k=a.k, alpha=1.0, w_km=50.0, water_rule="max",
                      cap_mode="winlocal", cap_c=a.cap_c, cap_f=a.cap_f)
    cfg = GenConfig(n_min=a.n, n_max=a.n, pool_min=a.pool_min,
                    radius_km_lo=a.radius, radius_km_hi=a.radius,
                    detour_tau=1.3, min_reach_frac=0.5)
    gen = Generator(index, cache, rules, cfg, seed=a.seed, window_scales=wscales)

    print(f"measuring base cap over {a.attempts:,} attempts at alpha=1 ...")
    t0 = time.time()
    per = []
    for i in range(a.attempts):
        before = gen.stats.cap_n
        gen.attempt()
        if gen.stats.cap_n > before:
            per.append(gen.stats.cap_sum)
        if (i + 1) % 5000 == 0:
            print(f"  {i+1:,}/{a.attempts:,}  base {gen.stats.realized_cap_km:.4f} km "
                  f"({time.time()-t0:.0f}s)", flush=True)

    base = gen.stats.realized_cap_km
    # per-attempt values, for a standard error on the mean
    vals = np.diff(np.concatenate([[0.0], np.asarray(per)]))
    se = float(vals.std(ddof=1) / np.sqrt(len(vals)))
    alpha = a.target_cap / base

    res = {
        "frame": a.frame, "V": int(index.n), "n": a.n, "radius_km": a.radius,
        "k": a.k, "cap_mode": "winlocal", "cap_c": a.cap_c, "cap_f": a.cap_f,
        "attempts": a.attempts, "graphs": int(gen.stats.cap_n),
        "pool_min": a.pool_min,
        "base_cap_km_at_alpha1": base,
        "base_cap_se_km": se,
        "target_cap_km": a.target_cap,
        "alpha": alpha,
        "alpha_se": a.target_cap * se / base**2,
        "seconds": time.time() - t0,
    }
    print(json.dumps(res, indent=2))
    print(f"\nbase cap {base:.5f} +/- {se:.5f} km at alpha=1 over "
          f"{gen.stats.cap_n:,} graphs")
    print(f"alpha = {a.target_cap:g} / {base:.5f} = {alpha:.4f}  "
          f"(+/- {res['alpha_se']:.4f})")
    if a.out:
        with single_writer(a.out):
            write_json_guarded(a.out, res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
