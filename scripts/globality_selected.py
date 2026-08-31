#!/usr/bin/env python3
"""
Does the travel metric at the SELECTED operating point admit a global 3-D frame?

This gates the interpretation of §29e's blocked-region probe result. Every blocked-region
cell came back strongly negative (R² −1.08 to −1.76: worse than predicting the mean) for
both the transformer and the set-blind null at every d_embed. That means one of two very
different things:

  * the metric *does* admit a global frame and no model here found one -- a failure; or
  * the metric does not admit one, in which case local charts plus coarse routing is the
    correct representation and the probe result is a property of the task, not a
    deficiency of the model.

Only the corpus can answer it, with no model involved. Take the graph-distance matrix
over the largest connected component, double-centre it (classical MDS, Gram matrix
B = -½ J D² J) and read the eigenspectrum: the share of positive mass in the top three
eigenvalues is how much of the metric a 3-D frame can carry, and the negative eigenvalues
measure how far the metric is from Euclidean at all.

Proxy, stated: the operating point caps edges *per subset* via `winlocal`, which has no
global analogue. This applies the **realized** cap (1,603 km, §28b) as an absolute cap on
one global graph over the whole vocabulary. That is the most favourable case for a global
frame -- real 250-city subsets are far sparser -- so anything that fails here fails there
too.

  python scripts/globality_selected.py --cap-km 1603
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from swm.cities import CityIndex                                  # noqa: E402
from swm.geo import WaterMask, WetCache, pairwise_haversine_km    # noqa: E402
from swm.graph import knn_union_mask                              # noqa: E402
from swm.locks import single_writer, write_json_guarded           # noqa: E402

RAW, CACHE, RUNS = ROOT/"data"/"raw", ROOT/"data"/"cache", ROOT/"runs"


def embeddability(D: np.ndarray) -> dict:
    """
    Classical-MDS eigenspectrum, centred in O(n²) rather than by forming J.

    `-0.5 * J @ (D**2) @ J` is two n×n matmuls and several n×n temporaries; at n≈9,000
    that is ~3×10¹² flops and 2.6 GB of garbage for an operation that is a rank-one
    update in disguise. Row/column/grand means give the identical Gram matrix.
    """
    n = len(D)
    D2 = D.astype(np.float64) ** 2
    row = D2.mean(axis=1, keepdims=True)
    col = D2.mean(axis=0, keepdims=True)
    tot = D2.mean()
    B = -0.5 * (D2 - row - col + tot)
    del D2
    B = 0.5 * (B + B.T)
    ev = np.linalg.eigvalsh(B)[::-1]
    pos, neg = ev[ev > 0], ev[ev < 0]
    tot_abs = float(np.abs(ev).sum())
    return {
        "n": int(n),
        "top1_share_of_positive": float(ev[0] / pos.sum()),
        "top2_share_of_positive": float(ev[:2].sum() / pos.sum()),
        "top3_share_of_positive": float(ev[:3].sum() / pos.sum()),
        "top3_share_of_absolute": float(ev[:3].sum() / tot_abs),
        "top10_share_of_positive": float(ev[:10].sum() / pos.sum()),
        "n_positive_eigenvalues": int((ev > 0).sum()),
        "n_negative_eigenvalues": int((ev < 0).sum()),
        "negative_mass_share": float(np.abs(neg).sum() / tot_abs),
        "largest_negative": float(neg.min()) if neg.size else 0.0,
        "largest_positive": float(ev[0]),
        "largest_negative_over_largest_positive":
            float(abs(neg.min()) / ev[0]) if neg.size else 0.0,
        "top3_eigenvalues": [float(x) for x in ev[:3]],
        "bottom3_eigenvalues": [float(x) for x in ev[-3:]],
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cities",
                   default=str(CACHE/"cities_cities15000_wdedup_pop50000.parquet"))
    p.add_argument("--cap-km", type=float, default=1603.0,
                   help="realized cap at the selected point (§28b)")
    p.add_argument("--k", type=int, default=6)
    p.add_argument("--w-km", type=float, default=50.0)
    p.add_argument("--subsample", type=int, default=0,
                   help="eigendecompose a random subsample of the LCC (0 = all). The "
                        "spectrum is scale-free in n, so a subsample answers the same "
                        "question more cheaply; used only if memory is short.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=str(RUNS/"aug27"/"globality_selected.json"))
    a = p.parse_args(argv)

    with single_writer(a.out):
        idx = CityIndex.load(Path(a.cities))
        latlon = idx.df[["lat", "lon"]].to_numpy(dtype=np.float64)
        V = idx.n
        print(f"frame {Path(a.cities).name}: V={V:,}, cap {a.cap_km:.0f} km, "
              f"k={a.k}, W={a.w_km:.0f} km", flush=True)

        water = WaterMask.load_or_build(RAW, CACHE, "50m")
        cache = WetCache.for_frame(CACHE/"wet_50m.sqlite", water, idx, CACHE)
        # §19: the cache is addressed in global_id space on a non-prefix frame.
        cid = (idx.df["global_id"].to_numpy(np.int64)
               if "global_id" in idx.df.columns else np.arange(V, dtype=np.int64))

        t0 = time.time()
        gc = pairwise_haversine_km(latlon)
        knn = knn_union_mask(gc, a.k)
        np.fill_diagonal(knn, False)
        knn &= knn.T
        cand = knn & (gc <= a.cap_km)
        ii, jj = np.triu_indices(V, 1)
        keep = cand[ii, jj]
        pairs = list(zip(ii[keep], jj[keep]))
        print(f"{len(pairs):,} candidate edges to water-check "
              f"({time.time()-t0:.0f}s to build)", flush=True)

        wet = np.zeros_like(gc)
        for c, (u, v) in enumerate(pairs):
            wet[u, v] = wet[v, u] = cache.get(int(cid[u]), int(cid[v]))[2]
            if c and c % 20000 == 0:
                print(f"  water {c:,}/{len(pairs):,} (hit {cache.hit_rate:.1%})",
                      flush=True)
        cache.commit()
        adj = cand & (wet <= a.w_km)
        np.fill_diagonal(adj, False)
        print(f"admitted edges: {int(adj.sum()//2):,}  "
              f"(water rejected {len(pairs)-int(adj.sum()//2):,})", flush=True)

        ncomp, lab = connected_components(csr_matrix(adj), directed=False)
        big = np.argmax(np.bincount(lab))
        sel = np.nonzero(lab == big)[0]
        print(f"components: {ncomp:,}  largest: {len(sel):,} "
              f"({len(sel)/V:.1%} of the vocabulary)", flush=True)

        if a.subsample and len(sel) > a.subsample:
            rng = np.random.default_rng(a.seed)
            sel = np.sort(rng.choice(sel, a.subsample, replace=False))
            print(f"subsampled LCC to {len(sel):,} for the eigendecomposition")

        A = adj[np.ix_(sel, sel)]
        G = gc[np.ix_(sel, sel)]
        del gc, wet, cand, knn
        t1 = time.time()
        D = dijkstra(csr_matrix(np.where(A, G, 0.0)), directed=False)
        print(f"all-pairs shortest paths in {(time.time()-t1)/60:.1f} min", flush=True)
        if not np.isfinite(D).all():
            raise SystemExit("non-finite distance inside the LCC -- impossible; abort")

        t2 = time.time()
        emb = embeddability(D)
        print(f"eigendecomposition in {(time.time()-t2)/60:.1f} min", flush=True)

        rep = {"frame": Path(a.cities).name, "V": int(V), "cap_km": a.cap_km,
               "k": a.k, "w_km": a.w_km, "n_components": int(ncomp),
               "lcc_size": int(len(sel)), "lcc_frac": float(len(sel)/V),
               "n_edges": int(A.sum()//2), "embeddability": emb,
               "proxy_note": "winlocal per-subset cap replaced by its realized "
                             "absolute value on one global graph; most favourable "
                             "case for a global frame"}
        write_json_guarded(a.out, rep)

        e = emb
        print(f"\n=== eigenspectrum, selected point ===")
        print(f"  variance in top 3 dims : {e['top3_share_of_positive']:.4f} "
              f"of positive mass  ({e['top3_share_of_absolute']:.4f} of absolute)")
        print(f"    top 1 / top 2 / top 10: {e['top1_share_of_positive']:.4f} / "
              f"{e['top2_share_of_positive']:.4f} / {e['top10_share_of_positive']:.4f}")
        print(f"  negative eigenvalues   : {e['n_negative_eigenvalues']:,} of "
              f"{e['n']:,}  ({e['n_negative_eigenvalues']/e['n']:.1%})")
        print(f"  negative mass share    : {e['negative_mass_share']:.4f}")
        print(f"  |λ_min| / λ_max        : {e['largest_negative_over_largest_positive']:.4f}")
        print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
