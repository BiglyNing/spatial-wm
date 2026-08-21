#!/usr/bin/env python3
"""
Gateway concentration against a corrected null (Task 7).

  python3 scripts/gateway_null.py --cap-km 673

The 13x enrichment reported in §18d is measured against a random-k null, which controls
for path length but not for geometry. Centrally located cities carry more shortest paths
in *any* geometric graph -- that is what centrality is -- so the random-k null cannot
tell ordinary centrality from barrier funnelling.

The control here is the same vocabulary, the same k-NN graph, the same length cap, with
W = infinity. Geometry is held fixed and only the barriers are removed, so whatever
enrichment survives is geometric centrality and the excess is the water's contribution.

Second experiment: is the Bangladesh-Myanmar corridor a property of the terrain or of
the point set? The corridor is measured again with the population threshold lowered
*inside a stated bounding box only*, everything outside unchanged. If the funnelling
dilutes, the corridor was thin because the vocabulary is thin there.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from swm.cities import CityIndex, annotate, dedup_within_km, load_geonames  # noqa: E402
from swm.geo import WaterMask, WetCache, pairwise_haversine_km              # noqa: E402
from swm.graph import knn_union_mask                                        # noqa: E402
from cap_globality import gateways                                          # noqa: E402

RAW, CACHE, RUNS = ROOT/"data"/"raw", ROOT/"data"/"cache", ROOT/"runs"

# The corridor §18d names: Natore, Mandalay, Aizawl, Gazipur, Brahmanbaria, Bhagalpur,
# Lucknow. A box around it, stated once and used for the regional threshold only.
CORRIDOR_BOX = dict(lat=(18.0, 28.0), lon=(85.0, 100.0))


def regional_index(base_pop: int, region_pop: int, box: dict) -> tuple[CityIndex, dict]:
    """Vocabulary at `base_pop` everywhere, `region_pop` inside `box`."""
    ded = dedup_within_km(load_geonames(RAW, "cities15000"), 10.0).reset_index(drop=True)
    ded["global_id"] = np.arange(len(ded), dtype=np.int32)
    inbox = (ded.lat.between(*box["lat"])) & (ded.lon.between(*box["lon"]))
    keep = (ded.population >= base_pop) | (inbox & (ded.population >= region_pop))
    df = ded[keep].sort_values(["population", "geonameid"],
                               ascending=[False, True]).reset_index(drop=True)
    gid = df["global_id"].to_numpy().copy()
    df = annotate(df.drop(columns=["global_id"]), 500.0, 3)
    df["global_id"] = gid
    meta = dict(base_pop=base_pop, region_pop=region_pop, box=box,
                n=int(len(df)), n_in_box=int(inbox[keep].sum()))
    return CityIndex(df), meta


def build_dense(idx: CityIndex, cache: WetCache, k: int, cap_km: float, w_km: float):
    latlon = idx.df[["lat", "lon"]].to_numpy(dtype=np.float64)
    gid = (idx.df.global_id.to_numpy() if "global_id" in idx.df.columns
           else idx.df.city_id.to_numpy()).astype(np.int64)
    gc = pairwise_haversine_km(latlon)
    knn = knn_union_mask(gc, k); np.fill_diagonal(knn, False); knn &= knn.T
    cand = knn & (gc <= cap_km)
    ii, jj = np.triu_indices(len(gc), 1)
    keep = cand[ii, jj]
    wet = np.zeros_like(gc)
    pairs = list(zip(ii[keep], jj[keep]))
    print(f"  {len(pairs):,} candidate pairs to water-check")
    cache.prime([(int(gid[a]), int(gid[b])) for a, b in pairs])
    for c, (a, b) in enumerate(pairs):
        wet[a, b] = wet[b, a] = cache.get(int(gid[a]), int(gid[b]))[2]
        if c and c % 20000 == 0:
            print(f"    {c:,}/{len(pairs):,} hit {cache.hit_rate:.0%}", flush=True)
    cache.commit()
    return gc, cand, wet


def measure(gc, cand, wet, w_km, label, names, long_km=2000.0):
    adj = cand & (wet <= w_km) if np.isfinite(w_km) else cand.copy()
    np.fill_diagonal(adj, False)
    ncomp, lab = connected_components(csr_matrix(adj), directed=False)
    big = np.argmax(np.bincount(lab))
    sel = np.nonzero(lab == big)[0]
    A = adj[np.ix_(sel, sel)]; G = gc[np.ix_(sel, sel)]
    g = gateways(A, G, sel, long_km=long_km)
    out = dict(label=label, w_km=(None if not np.isfinite(w_km) else w_km),
               n_components=int(ncomp), lcc=int(len(sel)),
               mean_interior_len=g["mean_interior_len"],
               n_long_pairs=g["n_long_pairs"])
    for k in (5, 20, 100):
        share, rand = g[f"top{k}_share"], g[f"rand{k}_share"]
        trav = g[f"top{k}_traversal_share"]
        out[f"k{k}"] = dict(share=share, rand=rand,
                            enrichment=(share / rand if rand else float("inf")),
                            traversal=trav, expected=k / len(sel),
                            traversal_enrichment=trav / (k / len(sel)))
        out[f"k{k}_top_cities"] = [names[i] for i in g[f"top{k}_city_ids"][:10]]
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cities", default=str(CACHE/"cities_cities15000_pop250000.parquet"))
    p.add_argument("--k", type=int, default=6)
    p.add_argument("--cap-km", type=float, default=673.0)
    p.add_argument("--w-km", type=float, default=50.0)
    p.add_argument("--region-pop", type=int, nargs="+", default=[100000, 50000])
    p.add_argument("--base-pop", type=int, default=250000)
    p.add_argument("--out", default=str(RUNS/"aug18"/"gateway_null.json"))
    args = p.parse_args(argv)

    full = CityIndex.load(CACHE/"cities_cities15000.parquet")
    water = WaterMask.load_or_build(RAW, CACHE, "50m")
    cache = WetCache(CACHE/"wet_50m.sqlite", water,
                     full.df.lat.to_numpy(), full.df.lon.to_numpy())
    rep = dict(k=args.k, cap_km=args.cap_km, w_km=args.w_km, arms=[])

    print(f"== baseline vocabulary ({args.cities}) ==")
    idx = CityIndex.load(Path(args.cities))
    names = idx.df.name.to_numpy().astype(str)
    gc, cand, wet = build_dense(idx, cache, args.k, args.cap_km, args.w_km)
    for w, lab in ((args.w_km, f"W={args.w_km:g}"), (np.inf, "W=inf")):
        r = measure(gc, cand, wet, w, lab, names)
        r["vocabulary"] = f"pop{args.base_pop}"; r["n_cities"] = int(idx.n)
        rep["arms"].append(r)
        print(f"  {lab:9s} lcc {r['lcc']:5d}  top20 {r['k20']['share']:.3f} "
              f"vs null {r['k20']['rand']:.3f} = {r['k20']['enrichment']:.1f}x   "
              f"traversal {r['k20']['traversal']:.3f} "
              f"({r['k20']['traversal_enrichment']:.0f}x)")

    for rp in args.region_pop:
        print(f"\n== corridor densified to pop >= {rp:,} inside {CORRIDOR_BOX} ==")
        ridx, meta = regional_index(args.base_pop, rp, CORRIDOR_BOX)
        print(f"  {meta['n']:,} cities ({meta['n_in_box']:,} in box)")
        rnames = ridx.df.name.to_numpy().astype(str)
        rgc, rcand, rwet = build_dense(ridx, cache, args.k, args.cap_km, args.w_km)
        for w, lab in ((args.w_km, f"W={args.w_km:g}"), (np.inf, "W=inf")):
            r = measure(rgc, rcand, rwet, w, f"region{rp}/{lab}", rnames)
            r["vocabulary"] = f"pop{args.base_pop}+box{rp}"; r["n_cities"] = meta["n"]
            r["region_meta"] = meta
            rep["arms"].append(r)
            print(f"  {lab:9s} lcc {r['lcc']:5d}  top20 {r['k20']['share']:.3f} "
                  f"vs null {r['k20']['rand']:.3f} = {r['k20']['enrichment']:.1f}x   "
                  f"traversal {r['k20']['traversal']:.3f} "
                  f"({r['k20']['traversal_enrichment']:.0f}x)")
            print(f"    busiest: {', '.join(r['k20_top_cities'][:8])}")

    Path(args.out).write_text(json.dumps(rep, indent=2, default=float))
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
