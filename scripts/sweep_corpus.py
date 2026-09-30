#!/usr/bin/env python3
"""
Find a corpus configuration that clears Gate G2.

The first smoke run exposed a structural problem: with 22,879 cities, a labelled pair
essentially never recurs across subsets, so

  * the set-blind oracle achieves ~0 error (it has one observation per pair and simply
    reproduces it), making the proposal's headline "model beats the oracle" gap
    unmeasurable; and
  * the §10 memorization defence -- "the same pair receives different labels in
    different examples" -- is never actually exercised.

Both are controlled by the size of the *co-occurring pair space* relative to the number
of labelled observations. That space shrinks with vocabulary size V and with window
radius. This script sweeps (V, radius, n) and reports the G2 quantities for each, in
memory, without writing shards.

  python3 scripts/sweep_corpus.py --examples 400
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from swm.cities import CityIndex, build as build_cities  # noqa: E402
from swm.generate import GenConfig, Generator  # noqa: E402
from swm.geo import WaterMask, WetCache  # noqa: E402
from swm.graph import EdgeRules  # noqa: E402

RAW = ROOT / "data" / "raw"
CACHE = ROOT / "data" / "cache"

# (label, max_cities, radius_lo, radius_hi, n_min, n_max)
# Window radius has to grow as V shrinks, or the window contains fewer than n_min
# cities: for V cities spread over Earth, a radius R holds roughly V*pi*R^2/510e6 of
# them, so R must scale like 1/sqrt(V) to hold a fixed n.
GRID = [
    ("V=22879 r300-3000  (as proposed)", None, 300.0, 3000.0, 20, 60),
    ("V=4000  r600-4000",                4000,  600.0, 4000.0, 20, 60),
    ("V=1500  r1000-5000",               1500, 1000.0, 5000.0, 20, 60),
    ("V=1500  r1000-5000 n15-35",        1500, 1000.0, 5000.0, 15, 35),
    ("V=800   r1500-6000",                800, 1500.0, 6000.0, 20, 50),
    ("V=800   r1500-6000 n15-30",         800, 1500.0, 6000.0, 15, 30),
    ("V=400   r2000-8000 n12-28",         400, 2000.0, 8000.0, 12, 28),
]


def g2_metrics(examples) -> dict:
    """The Gate G2 quantities, computed on in-memory examples."""
    pair_vals: dict[tuple[int, int], list[float]] = defaultdict(list)
    ratios: list[float] = []

    for ex in examples:
        s_id = int(ex.city_ids[ex.source_pos])
        travel = np.exp(ex.log_dist)
        for t in range(len(ex.city_ids)):
            if not ex.valid[t]:
                continue
            t_id = int(ex.city_ids[t])
            key = (s_id, t_id) if s_id < t_id else (t_id, s_id)
            pair_vals[key].append(float(ex.log_dist[t]))
            ratios.append(float(travel[t] / ex.gc_km[t]))

    ratios = np.asarray(ratios)
    counts = np.array([len(v) for v in pair_vals.values()])
    repeated = [v for v in pair_vals.values() if len(v) > 1]
    stds = np.array([float(np.std(v)) for v in repeated]) if repeated else np.array([])

    # set-blind oracle vs the spread it is trying to predict
    all_y = np.array([x for v in pair_vals.values() for x in v])
    se_oracle = sum(float(np.sum((np.asarray(v) - np.mean(v)) ** 2))
                    for v in pair_vals.values())
    mse_oracle = se_oracle / len(all_y)
    mse_global = float(np.mean((all_y - all_y.mean()) ** 2))

    return {
        "median_subset_nn_km": float(np.median([e.median_nn_km for e in examples])),
        "reach_frac": float(np.mean([e.valid.sum() / max(1, len(e.city_ids) - 1)
                                     for e in examples])),
        "n_obs": int(len(all_y)),
        "n_pairs": int(len(pair_vals)),
        "repeat_frac": float(len(repeated) / max(1, len(pair_vals))),
        "obs_per_pair": float(counts.mean()),
        "median_within_pair_std": float(np.median(stds)) if stds.size else 0.0,
        "detour_ge_1.3": float((ratios >= 1.3).mean()),
        "detour_mean": float(ratios.mean()),
        "oracle_mse": mse_oracle,
        "global_mse": mse_global,
        "oracle_headroom": mse_oracle / mse_global if mse_global else 0.0,
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--examples", type=int, default=400,
                   help="examples per configuration (default 400)")
    p.add_argument("--config", action="append", default=None,
                   help="sweep point as label:vocab:radius_lo:radius_hi:n_min:n_max, "
                        "repeatable. `vocab` is an integer (top-N by population), "
                        "popN (every city of population >= N), or '-' for all. "
                        "Overrides the built-in grid.")
    p.add_argument("--w-km", type=float, nargs="+", default=[50.0],
                   help="water budgets to sweep. W is calibrated against the SUBSET "
                        "nearest-neighbour spacing, so it must be re-checked whenever "
                        "the vocabulary changes: a budget larger than a typical hop "
                        "cannot block anything. inf = no barriers at all (reference).")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=str(ROOT / "runs" / "corpus_sweep.json"))
    args = p.parse_args(argv)

    water = WaterMask.load_or_build(RAW, CACHE)
    print(f"water mask {water.hash[:12]}…  |  {args.examples} examples per config\n")

    hdr = (f"{'config':34s} {'subNN':>7} {'reach':>6} {'det>=1.3':>8} {'det mean':>7} "
           f"{'repeat':>7} {'std':>7} {'accept':>7}")
    print(hdr)
    print("-" * len(hdr))

    grid = GRID
    if args.config:
        grid = []
        for spec in args.config:
            lab, vocab, rlo, rhi, nmin, nmax = spec.split(":")
            grid.append((lab, vocab, float(rlo), float(rhi), int(nmin), int(nmax)))

    results = []
    for label, vocab, rlo, rhi, nmin, nmax in grid:
        maxc = minpop = None
        if isinstance(vocab, str) and vocab.startswith("pop"):
            minpop = int(vocab[3:])
            suffix = f"_pop{minpop}"
        elif vocab not in (None, "-"):
            maxc = int(vocab)
            suffix = f"_{maxc}"
        else:
            suffix = ""
        cpath = CACHE / f"cities_cities15000{suffix}.parquet"
        if not cpath.exists():
            build_cities(RAW, cpath, name="cities15000", max_cities=maxc,
                         min_population=minpop, verbose=False)
        index = CityIndex.load(cpath)

        for w in args.w_km:
            cache = WetCache(CACHE / "wet_50m.sqlite", water,
                             index.df["lat"].to_numpy(), index.df["lon"].to_numpy())
            gen = Generator(index, cache,
                            EdgeRules(k=6, alpha=3.0, w_km=w),
                            GenConfig(n_min=nmin, n_max=nmax,
                                      radius_km_lo=rlo, radius_km_hi=rhi),
                            seed=args.seed)
            exs = list(gen.generate(args.examples, progress=False))
            wlab = f"{label} W={'inf' if not np.isfinite(w) else int(w)}"
            if not exs:
                print(f"{wlab:34s}  no examples accepted")
                continue

            m = g2_metrics(exs)
            m["config"] = {"label": label, "max_cities": maxc,
                           "min_population": minpop, "n_cities": index.n,
                           "radius_km": [rlo, rhi], "n": [nmin, nmax], "w_km": w}
            m["acceptance_rate"] = gen.stats.acceptance_rate
            m["rejections"] = dict(gen.stats.rejected)
            results.append(m)

            print(f"{wlab:34s} {m['median_subset_nn_km']:7.0f} "
                  f"{m['reach_frac']:6.1%} {m['detour_ge_1.3']:8.1%} "
                  f"{m['detour_mean']:7.3f} {m['repeat_frac']:7.1%} "
                  f"{m['median_within_pair_std']:7.4f} "
                  f"{gen.stats.acceptance_rate:7.1%}", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2))
    print(f"\nwrote {args.out}")
    print("\nReading the table:")
    print("  repeat  -- share of pairs labelled in >1 subset. Near 0 => the set-blind")
    print("             oracle is degenerate and the §10 defence is untested.")
    print("  std     -- median within-pair spread of log distance. This *is* the")
    print("             signal the model must use set membership to capture.")
    print("  oracle/global -- oracle MSE as a fraction of the variance. Near 0 means")
    print("             the oracle already explains everything; there is no gap to win.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
