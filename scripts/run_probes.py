#!/usr/bin/env python3
"""
§7.2 stage 1 -- probes on the embedding table (the context-independent site).

  python3 scripts/run_probes.py --tag main

Asks whether a city's position can be read out of the 16 numbers the model invented for
it, having only ever been supervised on distances.

Every number here is reported for three models through one identical pipeline:

  transformer  -- sees the whole set; the model the paper is about
  pair MLP     -- sees two cities at a time and nothing else; CANNOT have a world model,
                  yet was fitted to the same real-world distances
  untrained    -- the floor

The pair MLP is the load-bearing control. It was trained on millions of real distances
with 16 numbers per city, and the cheapest way to satisfy a pile of real distances is to
arrange those numbers roughly where the cities are. If it decodes position as well as the
transformer, then "we read positions out of the embedding" supports only "fitting
distances yields coordinates", which is not the paper's claim -- and it is far better to
learn that here, in seconds, than after building the residual-stream harness.

`detour_coupling` is the measurement designed to separate them even if both decode well:
a set-blind model holds one distance per pair, so its map must bake in the average
detour, and its positional error should track how much routes bend. A model that has
separated position from routing should show no such coupling.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

from swm.cities import load_for_corpus  # noqa: E402
from swm.dataset import load_corpus  # noqa: E402
from swm.geo import landmass_labels  # noqa: E402
from swm.model import ModelConfig, SetTransformer  # noqa: E402
from swm.probes import (blocked_folds, city_folds, co_occurrence_matrix,  # noqa: E402
                        detour_coupling, locality_curve, run_probe,
                        same_landmass_pairs)

EXAMPLES = ROOT / "data" / "examples"
CACHE = ROOT / "data" / "cache"
RAW = ROOT / "data" / "raw"
RUNS = ROOT / "runs"


def per_city_mean_detour(corpus) -> np.ndarray:
    """Mean travel/straight-line ratio over every labelled observation in which the city
    is the destination. The covariate for `detour_coupling`."""
    n_cities = corpus.n_cities
    tot = np.zeros(n_cities)
    cnt = np.zeros(n_cities)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.exp(corpus.log_dist) / corpus.gc_km
    e, t = np.nonzero(corpus.valid & np.isfinite(ratio))
    np.add.at(tot, corpus.city_ids[e, t], ratio[e, t])
    np.add.at(cnt, corpus.city_ids[e, t], 1.0)
    return np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)


def load_tables(tag: str, run: str, n_cities: int, seeds,
                device="cpu") -> dict[str, np.ndarray]:
    """
    Every table must have one row per city in *this* corpus. A table of the wrong height
    means a stale run directory, and silently probing it -- or silently omitting the
    transformer, which is the model the paper is about -- is worse than stopping.
    """
    tables: dict[str, np.ndarray] = {}
    cfg0 = None
    missing = []
    for s in seeds:
        ck_p = RUNS / f"{tag}_{run}_seed{s}" / "ckpt_final.pt"
        if ck_p.exists():
            ck = torch.load(ck_p, map_location=device, weights_only=False)
            cfg0 = cfg0 or ck["config"]
            tables[f"transformer_s{s}"] = ck["model"]["embed.weight"].float().numpy()
        else:
            missing.append(str(ck_p.relative_to(ROOT)))
        pm = RUNS / f"{tag}_pairmlp_seed{s}" / "embedding_table.npy"
        if pm.exists():
            tables[f"pair_mlp_s{s}"] = np.load(pm)
    if missing:
        raise SystemExit("no transformer checkpoint at:\n  " + "\n  ".join(missing) +
                         f"\nPass --run to name the training run (got '{run}').")
    if cfg0 is not None:
        torch.manual_seed(12345)
        tables["untrained"] = (SetTransformer(ModelConfig(**cfg0))
                               .embed.weight.detach().numpy().copy())
    bad = {m: t.shape for m, t in tables.items() if t.shape[0] != n_cities}
    if bad:
        raise SystemExit(f"embedding tables disagree with the corpus ({n_cities} "
                         f"cities): {bad}")
    return tables


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tag", default="main")
    p.add_argument("--run", default="full",
                   help="training run name: runs/{tag}_{run}_seed{s}/")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--folds", type=int, default=5)
    args = p.parse_args(argv)

    out_dir = RUNS / f"probes_{args.tag}"
    out_dir.mkdir(parents=True, exist_ok=True)

    corpus = load_corpus(EXAMPLES / args.tag)
    idx = load_for_corpus(corpus.meta, CACHE)
    xyz = idx.xyz
    latlon = idx.df[["lat", "lon"]].to_numpy()
    n_cities = corpus.n_cities
    print(f"corpus '{args.tag}': {n_cities} cities")

    # Keyed by the city index that produced it: labels are per-city, so a cache shared
    # across vocabularies silently mismatches (and did -- an 800-city file was loaded
    # for a 2,092-city corpus). The length check catches any key collision anyway.
    lm_path = CACHE / f"landmass_50m_{corpus.meta['city_index_sha256'][:12]}.npz"
    landmass = None
    if lm_path.exists():
        z = np.load(lm_path, allow_pickle=True)
        if len(z["labels"]) == n_cities:
            landmass, lm_meta = z["labels"], json.loads(str(z["meta"]))
    if landmass is None:
        landmass, lm_meta = landmass_labels(RAW, CACHE, latlon[:, 0], latlon[:, 1])
        np.savez_compressed(lm_path, labels=landmass, meta=json.dumps(lm_meta))
    u, c = np.unique(landmass, return_counts=True)
    print(f"landmass: {len(u)} distinct, largest class {c.max()} "
          f"({c.max() / n_cities:.0%} of cities) -- balanced accuracy is used throughout")

    detour = per_city_mean_detour(corpus)
    tables = load_tables(args.tag, args.run, n_cities, args.seeds)
    print(f"tables: {', '.join(sorted(tables))}\n")

    splits = {"random_cities": city_folds(n_cities, args.folds, seed=0),
              "blocked_regions": blocked_folds(xyz, args.folds, seed=0)}

    report: dict = {"tag": args.tag, "n_cities": n_cities, "landmass": lm_meta,
                    "results": [], "detour_coupling": {}, "landmass_pairs": {}}

    for split_name, folds in splits.items():
        for model, x in sorted(tables.items()):
            for target, y, task in (("position_xyz", xyz, "regression"),
                                    ("latlon", latlon, "regression"),
                                    ("landmass", landmass, "classification")):
                r = run_probe(x, y, folds, target, model, split_name, task)
                report["results"].append(r.as_dict())
                if target == "position_xyz" and r.per_city_km is not None:
                    report["detour_coupling"].setdefault(split_name, {})[model] = \
                        detour_coupling(r.per_city_km, detour)
        for model, x in sorted(tables.items()):
            report["landmass_pairs"].setdefault(split_name, {})[model] = \
                same_landmass_pairs(x, landmass, xyz, folds)

    # The measurement that interprets everything above (see `locality_curve`).
    co = co_occurrence_matrix(corpus)
    report["locality"] = {m: locality_curve(x, xyz, co) for m, x in tables.items()}

    # Guarded: a duplicate probe process has been started by accident before, and
    # unattended that corrupts the file silently rather than visibly (§29d discipline).
    from swm.locks import single_writer, write_json_guarded
    with single_writer(out_dir / "probes.json"):
        write_json_guarded(out_dir / "probes.json", report)

    # -- report --------------------------------------------------------
    def rows(split, target):
        return [r for r in report["results"]
                if r["split"] == split and r["target"] == target]

    for split_name in splits:
        print("=" * 84)
        print(f"[{split_name}]  " + ("held-out cities scattered among fitted ones"
              if split_name == "random_cities" else
              "whole regions held out -- no nearby neighbours to interpolate from"))
        print("=" * 84)
        for target in ("position_xyz", "latlon", "landmass"):
            unit = "R^2" if target != "landmass" else "balanced acc"
            print(f"\n  {target}  ({unit}; 'sel' = score minus shuffled-label control)")
            print(f"    {'model':18s} {'linear':>8s} {'sel':>7s} {'MLP':>8s} {'sel':>7s} "
                  f"{'gap':>7s} {'median km':>10s}")
            for r in sorted(rows(split_name, target), key=lambda r: r["model"]):
                km = f"{r['km_median']:10.0f}" if np.isfinite(r["km_median"]) else " " * 10
                print(f"    {r['model']:18s} {r['linear']:8.3f} "
                      f"{r['linear_selectivity']:7.3f} {r['mlp']:8.3f} "
                      f"{r['mlp_selectivity']:7.3f} {r['gap']:+7.3f} {km}")

        print(f"\n  positional error vs. how much routes to that city bend")
        print(f"    (a set-blind model bakes average detour into its map, so its error "
              f"should track detour)")
        print(f"    {'model':18s} {'rho':>7s} {'km @ high detour':>18s} "
              f"{'km @ low detour':>17s}")
        for model, d in sorted(report["detour_coupling"][split_name].items()):
            print(f"    {model:18s} {d['rho']:7.3f} {d['km_high_detour']:18.0f} "
                  f"{d['km_low_detour']:17.0f}")

        print(f"\n  same-landmass vs different-landmass, among cities <=1500 km apart")
        for model, d in sorted(report["landmass_pairs"][split_name].items()):
            if "embedding_balanced_acc" in d:
                print(f"    {model:18s} embedding {d['embedding_balanced_acc']:.3f}   "
                      f"(true distance alone: {d['true_distance_balanced_acc']:.3f}, "
                      f"n={d['n_pairs']:,})")
        print()

    print("=" * 84)
    print("Is the arrangement faithful locally but not globally?")
    print("  (Spearman between embedding distance and true distance, by true separation)")
    print("=" * 84)
    bands = report["locality"][sorted(tables)[0]]["bands"]
    print(f"    {'model':18s} " + " ".join(f"{b['lo_km']//1000}-{b['hi_km']//1000}k"
                                           .rjust(9) for b in bands)
          + f"{'co-occur':>10s}{'never':>9s}")
    for m in sorted(tables):
        L = report["locality"][m]
        print(f"    {m:18s} " + " ".join(f"{b['spearman']:+9.3f}" for b in L["bands"])
              + f"{L['co_occurring']['spearman']:+10.3f}"
              + f"{L['never_co_occurring']['spearman']:+9.3f}")
    print()
    print(f"wrote {out_dir / 'probes.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
