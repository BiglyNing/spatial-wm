#!/usr/bin/env python3
"""
Does a window-level cap remove the subset-specificity of the labels? (Task 6 check)

  python3 scripts/label_variability.py --centres 200 --resamples 30

The claim under test is that subset-specific labels survive the new cap arms, because
that property comes from which stepping stones are drawn and not from the cap. It is
cheap to measure rather than assume: resample the *same* window many times and look at
the spread of log travel distance for pairs that recur across resamples, under cap
definitions matched on realized cap in km.

  median α=3   -- the current definition. Cap moves with the draw (2.3x within-window).
  winmed α=11  -- α x median NN over the whole within-window vocabulary. Cap is fixed
                  given the window, so any residual spread is stepping stones alone.
  abs 700      -- absolute cap, also fixed. The comparator that isolates how much of the
                  spread the cap was ever responsible for.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from sklearn.neighbors import BallTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from swm.cities import CityIndex, EARTH_R_KM                       # noqa: E402
from swm.geo import WaterMask, WetCache, pairwise_haversine_km     # noqa: E402
from swm.graph import knn_union_mask                               # noqa: E402

RAW, CACHE, RUNS = ROOT/"data"/"raw", ROOT/"data"/"cache", ROOT/"runs"
DEFS = [("median_3", "median", 3.0), ("winmed_11", "winmed", 11.0),
        ("abs_700", "abs", 700.0)]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cities", default=str(CACHE/"cities_cities15000_pop250000.parquet"))
    p.add_argument("--centres", type=int, default=200)
    p.add_argument("--resamples", type=int, default=30)
    p.add_argument("--k", type=int, default=6)
    p.add_argument("--w-km", type=float, default=50.0)
    p.add_argument("--seed", type=int, default=4242)
    p.add_argument("--wet-cache", default=str(CACHE/"wet_50m.sqlite"),
                   help="point at a private copy when another job holds the shared one")
    args = p.parse_args(argv)

    idx = CityIndex.load(Path(args.cities))
    full = CityIndex.load(CACHE/"cities_cities15000.parquet")
    gid = (idx.df.global_id.to_numpy() if "global_id" in idx.df.columns
           else idx.df.city_id.to_numpy()).astype(np.int64)
    water = WaterMask.load_or_build(RAW, CACHE, "50m")
    cache = WetCache(Path(args.wet_cache), water,
                     full.df.lat.to_numpy(), full.df.lon.to_numpy())
    tree = idx.tree(); latlon_rad = idx.latlon_rad
    latlon = idx.df[["lat", "lon"]].to_numpy(dtype=np.float64)
    rng = np.random.default_rng(args.seed)

    acc = {n: dict(sd=[], caps=[], n_pairs=0, n_obs=0) for n, _, _ in DEFS}
    done = 0
    while done < args.centres:
        c = int(rng.integers(idx.n))
        radius = float(np.exp(rng.uniform(np.log(1500.), np.log(6000.))))
        pool = tree.query_radius(latlon_rad[c:c+1], r=radius / EARTH_R_KM)[0]
        if len(pool) < 20:
            continue
        t = BallTree(latlon_rad[pool], metric="haversine")
        dd, _ = t.query(latlon_rad[pool], k=2)
        winmed = float(np.median(dd[:, 1]) * EARTH_R_KM)

        obs = {n: {} for n, _, _ in DEFS}
        caps = {n: [] for n, _, _ in DEFS}
        for _ in range(args.resamples):
            n = min(int(rng.integers(20, 51)), len(pool))
            rows = np.sort(rng.choice(pool, size=n, replace=False))
            gc = pairwise_haversine_km(latlon[rows])
            d = gc.copy(); np.fill_diagonal(d, np.inf)
            submed = float(np.median(d.min(axis=1)))
            knn = knn_union_mask(gc, args.k)
            np.fill_diagonal(knn, False); knn &= knn.T
            capv = {"median_3": 3.0 * submed, "winmed_11": 11.0 * winmed,
                    "abs_700": 700.0}
            widest = knn & (gc <= max(capv.values()))
            wet = np.zeros_like(gc)
            ii, jj = np.triu_indices(n, 1)
            for a_, b_ in zip(ii[widest[ii, jj]], jj[widest[ii, jj]]):
                wet[a_, b_] = wet[b_, a_] = cache.get(int(gid[rows[a_]]),
                                                      int(gid[rows[b_]]))[2]
            wok = wet <= args.w_km
            for name, _, _ in DEFS:
                caps[name].append(capv[name])
                adj = knn & (gc <= capv[name]) & wok
                np.fill_diagonal(adj, False)
                D = dijkstra(csr_matrix(np.where(adj, gc, 0.0)), directed=False)
                fin = np.isfinite(D)
                for a_, b_ in zip(*np.triu_indices(n, 1)):
                    if not fin[a_, b_]:
                        continue
                    key = (int(rows[a_]), int(rows[b_]))
                    obs[name].setdefault(key, []).append(
                        float(np.log(max(D[a_, b_], 1.0))))
        for name, _, _ in DEFS:
            sds = [np.std(v) for v in obs[name].values() if len(v) >= 2]
            if sds:
                acc[name]["sd"].append(float(np.mean(sds)))
                acc[name]["n_pairs"] += len(sds)
                acc[name]["n_obs"] += sum(len(v) for v in obs[name].values())
            acc[name]["caps"].append(
                float(np.quantile(caps[name], .95) / max(1e-9,
                                                         np.quantile(caps[name], .05))))
        done += 1
        if done % 50 == 0:
            print(f"  {done}/{args.centres}", flush=True)
    cache.commit()

    rep = {}
    print(f"\n{args.centres} windows x {args.resamples} resamples of the same window\n")
    print(f"{'cap definition':16s}{'within-window cap p95/p5':>26s}"
          f"{'mean within-pair log sd':>26s}{'recurring pairs':>18s}")
    for name, _, _ in DEFS:
        a = acc[name]
        rep[name] = dict(cap_spread=float(np.median(a["caps"])),
                         within_pair_log_sd=float(np.mean(a["sd"])),
                         n_recurring_pairs=int(a["n_pairs"]),
                         n_observations=int(a["n_obs"]))
        print(f"{name:16s}{np.median(a['caps']):>26.2f}"
              f"{np.mean(a['sd']):>26.4f}{a['n_pairs']:>18,}")
    (RUNS/"aug18"/"label_variability.json").write_text(json.dumps(rep, indent=2))
    print(f"\nwrote {RUNS/'aug18'/'label_variability.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
