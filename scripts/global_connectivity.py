#!/usr/bin/env python3
"""
Can a globally connected corpus exist at all, and at what water budget?

  python3 scripts/global_connectivity.py

§15 lists global connectivity as blocked: "testing any global-map claim requires a
corpus change ... currently intercontinental distance is undefined, so the question
cannot be posed." That is a statement about the edge rules, and it is checkable without
generating anything -- build the graph over the entire vocabulary and count components.

Done over a grid of (water rule, W), because two different fixes are on the table and
they are not interchangeable:

  * changing the *reduction* (cumulative -> longest single crossing) relaxes edges that
    graze several inlets, and does nothing for an edge that crosses open water once;
  * raising *W* relaxes every crossing narrower than the new budget.

The global graph is not the corpus graph -- the corpus builds its k-NN and length cap
within each sampled subset, which is sparser -- so component counts here are an upper
bound on connectivity: a pair joined globally may still be split in a subset that omits
the stepping stones. A landmass pair *disconnected* here cannot be connected in any
subset, which is the direction that matters for "no global frame is possible".
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from swm.cities import CityIndex  # noqa: E402
from swm.geo import WaterMask, WetCache, landmass_labels, pairwise_haversine_km  # noqa: E402
from swm.graph import EdgeRules, candidate_mask, knn_union_mask, median_nn_distance  # noqa: E402

RAW = ROOT / "data" / "raw"
CACHE = ROOT / "data" / "cache"
RUNS = ROOT / "runs"

# Coarse bounding regions, assigned in order. These exist to answer one question --
# which *ocean* the graph fails to cross -- so the boxes that matter are the ones with
# open water around them: the Americas, Oceania, and Japan. The Afro-Eurasian splits
# are conventional and arbitrary at the margins (the Levant and the Caucasus land on
# whichever box is checked first), so do not read the Europe/Africa/Asia shares as
# anything but rough.
CONTINENTS = [
    ("N.America", (7, 84, -170, -52)),
    ("S.America", (-56, 13, -82, -34)),
    ("Oceania", (-48, -10, 110, 180)),
    ("Africa", (-35, 32, -18, 52)),
    ("Europe", (36, 72, -25, 26)),
    ("Asia", (-12, 78, 26, 180)),
]


def continent_of(lat, lon) -> np.ndarray:
    out = np.full(len(lat), "other", dtype=object)
    for name, (la0, la1, lo0, lo1) in CONTINENTS:
        m = (lat >= la0) & (lat <= la1) & (lon >= lo0) & (lon <= lo1) & (out == "other")
        out[m] = name
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cities", default=str(CACHE / "cities_cities15000_pop250000.parquet"))
    p.add_argument("--resolution", default="50m")
    p.add_argument("--k", type=int, default=6)
    p.add_argument("--alpha", type=float, default=3.0)
    p.add_argument("--w-km", type=float, nargs="+",
                   default=[0.0, 50.0, 100.0, 200.0, 400.0, 1000.0])
    p.add_argument("--cap-km", type=float, nargs="+", default=None,
                   help="absolute length caps to sweep, in km, instead of alpha x the "
                        "*global* median NN. The global median NN (62 km over 2,092 "
                        "cities) is not the scale the corpus runs at: subsets of 20-50 "
                        "cities have a median NN near 227 km and therefore a ~680 km "
                        "cap, so a global graph built at the global cap answers a "
                        "question the corpus never asks. Sweep the cap to separate "
                        "'water blocks this' from 'the length cap blocks this'.")
    p.add_argument("--out", default=str(RUNS / "global_connectivity.json"))
    args = p.parse_args(argv)

    index = CityIndex.load(Path(args.cities))
    latlon = index.df[["lat", "lon"]].to_numpy(dtype=np.float64)
    lat, lon = latlon[:, 0], latlon[:, 1]
    water = WaterMask.load_or_build(RAW, CACHE, resolution=args.resolution)
    cache = WetCache(CACHE / f"wet_{args.resolution}.sqlite", water, lat, lon)

    gc = pairwise_haversine_km(latlon)
    med = median_nn_distance(gc)
    caps = args.cap_km if args.cap_km else [args.alpha * med]
    local = knn_union_mask(gc, args.k)
    np.fill_diagonal(local, False)
    local &= local.T
    # Water is evaluated once, for the union of every cap's candidate set.
    widest = local & (gc <= max(caps))
    ii, jj = np.triu_indices(len(gc), k=1)
    pairs = list(zip(ii[widest[ii, jj]], jj[widest[ii, jj]]))
    print(f"{index.n:,} cities, global median NN {med:.0f} km, "
          f"caps {[f'{c:.0f}' for c in caps]} km, {len(pairs):,} candidate edges")

    wet_sum = np.zeros_like(gc)
    wet_max = np.zeros_like(gc)
    for c, (a, b) in enumerate(pairs):
        _, ws, wm = cache.get(int(a), int(b))
        wet_sum[a, b] = wet_sum[b, a] = ws
        wet_max[a, b] = wet_max[b, a] = wm
        if c and c % 2000 == 0:
            print(f"  water {c:,}/{len(pairs):,} (cache hit {cache.hit_rate:.1%})",
                  flush=True)
    cache.commit()

    cont = continent_of(lat, lon)
    land, _ = landmass_labels(RAW, CACHE, lat, lon, resolution=args.resolution)

    report = {"n_cities": int(index.n), "median_nn_km": float(med),
              "caps_km": [float(c) for c in caps],
              "n_candidate_edges": int(len(pairs)), "grid": []}

    for cap in caps:
        cand = widest & (gc <= cap)
        for rule, wet in (("sum", wet_sum), ("max", wet_max)):
            for w in args.w_km:
                adj = cand & (wet <= w)
                n_comp, lab = connected_components(csr_matrix(adj), directed=False)
                sizes = np.bincount(lab)
                in_big = lab == np.argmax(sizes)
                cell = {
                    "cap_km": float(cap), "water_rule": rule, "w_km": w,
                    "n_edges": int(adj.sum() // 2),
                    "n_components": int(n_comp),
                    "largest_component_frac": float(sizes.max() / len(lab)),
                    "n_singletons": int((sizes == 1).sum()),
                    "continents_in_largest": {
                        c: float(in_big[cont == c].mean())
                        for c in sorted(set(cont)) if (cont == c).any()},
                    "n_landmasses_in_largest": int(len(np.unique(land[in_big]))),
                }
                report["grid"].append(cell)
                cc = " ".join(f"{c[:4]}:{v:.0%}"
                              for c, v in cell["continents_in_largest"].items())
                print(f"[cap {cap:5.0f} {rule:3s} W={w:6.0f}] edges {cell['n_edges']:6,}"
                      f"  components {n_comp:4d}  largest "
                      f"{cell['largest_component_frac']:6.1%}  | {cc}")

    # ---- why a region is unreachable: water, or no city to step to? ----
    # For each region pair, the shortest link the *vocabulary* offers at all. If that
    # link already exceeds every length cap, no water budget can connect the regions --
    # the barrier is the population threshold that chose the cities, not the ocean.
    names = (index.df["name"].to_numpy() if "name" in index.df
             else np.arange(index.n).astype(str))
    regions = sorted({c for c in cont if c != "other"})
    links = []
    for a_i in range(len(regions)):
        for b_i in range(a_i + 1, len(regions)):
            A, B = regions[a_i], regions[b_i]
            ia, ib = np.where(cont == A)[0], np.where(cont == B)[0]
            if not len(ia) or not len(ib):
                continue
            sub = gc[np.ix_(ia, ib)]
            k = np.unravel_index(np.argmin(sub), sub.shape)
            a, b = int(ia[k[0]]), int(ib[k[1]])
            _, ws, wm = cache.get(a, b)
            links.append({"regions": [A, B], "cities": [str(names[a]), str(names[b])],
                          "gc_km": float(gc[a, b]), "wet_sum_km": float(ws),
                          "wet_max_km": float(wm),
                          "within_widest_cap": bool(gc[a, b] <= max(caps))})
    cache.commit()
    report["nearest_region_links"] = links
    print("\nshortest link the vocabulary offers between regions "
          f"(widest cap tested: {max(caps):.0f} km)")
    for L in sorted(links, key=lambda x: x["gc_km"], reverse=True)[:8]:
        print(f"  {L['regions'][0]:>10s} - {L['regions'][1]:<10s} "
              f"{L['cities'][0][:16]:>17s} <-> {L['cities'][1][:16]:<17s} "
              f"gc {L['gc_km']:7,.0f} km  wet_max {L['wet_max_km']:7,.0f} km"
              f"{'' if L['within_widest_cap'] else '   [beyond every cap]'}")

    Path(args.out).write_text(json.dumps(report, indent=2, default=float))
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
