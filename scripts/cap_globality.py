#!/usr/bin/env python3
"""
Does the travel-distance metric admit a global frame at all, and is it tree-like?

  python3 scripts/cap_globality.py

The corpus-health metrics say whether a cap definition produces a usable dataset. They
do not touch the question actually at issue -- whether the metric the model is asked to
fit is one that *can* be represented by a single global 3-D frame, or whether local
charts plus coarse routing is the correct solution rather than a failure. Both checks
below are computed on the corpus geometry with no model involved.

  1. Embeddability. Take the graph-distance matrix over the largest connected
     component, double-centre it (classical MDS / the Gram matrix B = -1/2 J D^2 J) and
     read the eigenspectrum. The variance in the top three dimensions says how much of
     the metric a 3-D frame can carry; the negative eigenvalues say how far the metric
     is from Euclidean at all -- a graph metric with detours is never exactly Euclidean,
     and the size of the negative mass is how much "not a map" is baked into the target.

  2. Gateway concentration. If long-range travel funnels through a handful of vertices,
     the long-range metric is tree-like: distance between distant cities is
     (city -> gateway) + (gateway -> gateway) + (gateway -> city). A model holding local
     charts plus a coarse gateway routing table would then be giving the *right* answer,
     and its failure to hold a single global frame is not a deficiency. Reported as the
     share of long-range (>2,000 km) shortest paths whose interior passes through the
     top-k busiest vertices.

The graph here is global over the whole vocabulary, not per-subset, with an absolute
cap in km -- each configuration's *realized* median cap from the health sweep -- so the
two stages are commensurable. This is the most favourable case for a global frame: the
real subsets are sparser, so anything that fails here fails there too.
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from swm.cities import CityIndex                                  # noqa: E402
from swm.geo import WaterMask, WetCache, pairwise_haversine_km    # noqa: E402
from swm.graph import knn_union_mask                              # noqa: E402

RAW, CACHE, RUNS = ROOT/"data"/"raw", ROOT/"data"/"cache", ROOT/"runs"


def embeddability(D: np.ndarray) -> dict:
    """Classical-MDS eigenspectrum of a graph-distance matrix."""
    n = len(D)
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J @ (D ** 2) @ J
    B = 0.5 * (B + B.T)
    ev = np.linalg.eigvalsh(B)[::-1]
    pos, neg = ev[ev > 0], ev[ev < 0]
    tot_abs = np.abs(ev).sum()
    return {
        "n": int(n),
        "top3_share_of_positive": float(ev[:3].sum() / pos.sum()),
        "top3_share_of_absolute": float(ev[:3].sum() / tot_abs),
        "top2_share_of_positive": float(ev[:2].sum() / pos.sum()),
        "n_negative_eigenvalues": int((ev < 0).sum()),
        "negative_mass_share": float(np.abs(neg).sum() / tot_abs),
        "largest_negative_over_largest_positive": float(abs(neg.min()) / ev[0])
        if neg.size else 0.0,
    }


def gateways(adj: np.ndarray, gc: np.ndarray, idx_map: np.ndarray,
             ks=(5, 20, 100), long_km=2000.0, n_null=5, seed=0) -> dict:
    """
    Concentration of long-range shortest paths on a few vertices.

    Three numbers per k, because the obvious one is misleading on its own:

      topk_share      -- share of long-range paths whose interior touches the top-k
                         busiest vertices. This is what "gateway concentration" means,
                         but it rises with path length for free: a 30-hop path touches
                         many vertices, so it is likely to touch *any* set of 100.
      random_k_share  -- the same quantity for k vertices drawn at random, averaged
                         over `n_null` draws. The null the first number has to beat.
      traversal_share -- share of all interior traversals carried by the top-k. Length
                         cancels here, so this is the length-free reading.
    """
    rng = np.random.default_rng(seed)
    n = len(adj)
    W = np.where(adj, gc, 0.0)
    dist, pred = dijkstra(csr_matrix(W), directed=False, return_predecessors=True)
    long_pair = (gc > long_km) & np.isfinite(dist)
    np.fill_diagonal(long_pair, False)

    counts = np.zeros(n, dtype=np.int64)
    interior_total = 0
    n_pairs = 0
    for s in range(n):
        tgt = np.nonzero(long_pair[s])[0]
        tgt = tgt[tgt > s]
        if not tgt.size:
            continue
        n_pairs += len(tgt)
        cur = pred[s, tgt]
        cur = cur[cur >= 0]
        while cur.size:
            interior = cur != s
            cur = cur[interior]
            if not cur.size:
                break
            np.add.at(counts, cur, 1)
            interior_total += cur.size
            cur = pred[s, cur]
            cur = cur[cur >= 0]
    order = np.argsort(counts)[::-1]

    sets = {}
    for k in ks:
        m = np.zeros(n, dtype=bool); m[order[:k]] = True
        sets[f"top{k}"] = m
        for r in range(n_null):
            mr = np.zeros(n, dtype=bool)
            mr[rng.choice(n, size=min(k, n), replace=False)] = True
            sets[f"rand{k}_{r}"] = mr
    names = list(sets)
    hit = {nm: 0 for nm in names}
    tot = 0
    for s in range(n):
        tgt = np.nonzero(long_pair[s])[0]; tgt = tgt[tgt > s]
        if not tgt.size:
            continue
        tot += len(tgt)
        touched = {nm: np.zeros(len(tgt), dtype=bool) for nm in names}
        cur = pred[s, tgt]; live = np.arange(len(tgt))
        ok = cur >= 0; cur, live = cur[ok], live[ok]
        while cur.size:
            interior = cur != s
            cur, live = cur[interior], live[interior]
            if not cur.size:
                break
            for nm in names:
                touched[nm][live[sets[nm][cur]]] = True
            cur = pred[s, cur]
            ok = cur >= 0; cur, live = cur[ok], live[ok]
        for nm in names:
            hit[nm] += int(touched[nm].sum())

    out = {"n_long_pairs": int(n_pairs), "long_km": long_km,
           "mean_interior_len": float(interior_total / max(1, n_pairs))}
    for k in ks:
        out[f"top{k}_share"] = float(hit[f"top{k}"] / max(1, tot))
        out[f"rand{k}_share"] = float(np.mean([hit[f"rand{k}_{r}"] for r in range(n_null)])
                                      / max(1, tot))
        out[f"top{k}_traversal_share"] = float(counts[order[:k]].sum()
                                               / max(1, counts.sum()))
        out[f"top{k}_city_ids"] = [int(idx_map[i]) for i in order[:min(k, 10)]]
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cities", default=str(CACHE/"cities_cities15000_pop250000.parquet"))
    p.add_argument("--health", default=str(RUNS/"cap_sweep_health.json"))
    p.add_argument("--k", type=int, default=6)
    p.add_argument("--w-km", type=float, default=50.0)
    p.add_argument("--out", default=str(RUNS/"cap_sweep_globality.json"))
    args = p.parse_args(argv)

    idx = CityIndex.load(Path(args.cities))
    latlon = idx.df[["lat", "lon"]].to_numpy(dtype=np.float64)
    lat, lon = latlon[:, 0], latlon[:, 1]
    water = WaterMask.load_or_build(RAW, CACHE, "50m")
    cache = WetCache(CACHE/"wet_50m.sqlite", water, lat, lon)
    gc = pairwise_haversine_km(latlon)
    knn = knn_union_mask(gc, args.k); np.fill_diagonal(knn, False); knn &= knn.T

    health = json.loads(Path(args.health).read_text())
    caps = {k: v["realized_cap_km_median"] for k, v in health["configs"].items()}

    widest = knn & (gc <= max(caps.values()))
    ii, jj = np.triu_indices(len(gc), 1)
    keep = widest[ii, jj]
    wet = np.zeros_like(gc)
    t0 = time.time()
    pairs = list(zip(ii[keep], jj[keep]))
    print(f"{len(pairs):,} candidate pairs to water-check "
          f"(widest cap {max(caps.values()):.0f} km)")
    for c, (a, b) in enumerate(pairs):
        wet[a, b] = wet[b, a] = cache.get(int(a), int(b))[2]
        if c and c % 5000 == 0:
            print(f"  {c:,}/{len(pairs):,} (hit {cache.hit_rate:.1%})", flush=True)
    cache.commit()
    water_ok = wet <= args.w_km
    print(f"water done in {(time.time()-t0)/60:.1f} min\n")

    rep = {"k": args.k, "w_km": args.w_km, "n_cities": int(idx.n), "configs": {}}
    memo: dict = {}          # identical adjacency -> identical result, computed once
    print("NOTE: this proxy applies each configuration's *median* realized cap as an\n"
          "absolute cap on one global graph, so configurations sharing a realized cap\n"
          "share a row by construction. Globality here is a function of cap, not of the\n"
          "cap definition; the definitions are separated in the health stage.\n")
    print(f"{'config':12s}{'cap km':>8s}{'LCC':>7s}{'top3var':>9s}{'negmass':>9s}"
          f"{'pathlen':>9s}{'top20':>8s}{'rand20':>8s}{'trav20':>8s}{'top100':>8s}"
          f"{'rand100':>9s}")
    for name, cap in sorted(caps.items(), key=lambda kv: kv[1]):
        adj = knn & (gc <= cap) & water_ok
        np.fill_diagonal(adj, False)
        sig = hash(adj.tobytes())
        if sig in memo:
            cached = dict(memo[sig]); cached["cap_km"] = cap
            rep["configs"][name] = cached
            e_, g_ = cached["embeddability"], cached["gateways"]
            print(f"{name:12s}{cap:>8.0f}{cached['lcc_size']:>7d}"
                  f"{e_['top3_share_of_positive']:>9.3f}{e_['negative_mass_share']:>9.3f}"
                  f"{g_['mean_interior_len']:>9.1f}{g_['top20_share']:>8.3f}"
                  f"{g_['rand20_share']:>8.3f}{g_['top20_traversal_share']:>8.3f}"
                  f"{g_['top100_share']:>8.3f}{g_['rand100_share']:>9.3f}   (=)")
            continue
        ncomp, lab = connected_components(csr_matrix(adj), directed=False)
        big = np.argmax(np.bincount(lab))
        sel = np.nonzero(lab == big)[0]
        A = adj[np.ix_(sel, sel)]; G = gc[np.ix_(sel, sel)]
        Wm = np.where(A, G, 0.0)
        D = dijkstra(csr_matrix(Wm), directed=False)
        emb = embeddability(D)
        gwy = gateways(A, G, sel)
        cell = {"cap_km": cap, "n_components": int(ncomp), "lcc_size": int(len(sel)),
                "lcc_frac": float(len(sel)/idx.n),
                "embeddability": emb, "gateways": gwy}
        rep["configs"][name] = cell
        memo[sig] = cell
        print(f"{name:12s}{cap:>8.0f}{len(sel):>7d}{emb['top3_share_of_positive']:>9.3f}"
              f"{emb['negative_mass_share']:>9.3f}{gwy['mean_interior_len']:>9.1f}"
              f"{gwy['top20_share']:>8.3f}{gwy['rand20_share']:>8.3f}"
              f"{gwy['top20_traversal_share']:>8.3f}{gwy['top100_share']:>8.3f}"
              f"{gwy['rand100_share']:>9.3f}")
    Path(args.out).write_text(json.dumps(rep, indent=2, default=float))
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
