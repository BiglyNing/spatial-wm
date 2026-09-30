#!/usr/bin/env python3
"""
Task 45 Stage 3 -- §7.1 items, refreshed on the frozen tables. Analysis only, no GPU.

All three are stale from the V=2,092 corpus and all three are cheap on a frozen embedding
table. **Procrustes is correct throughout this section** and wrong in §7.2: here it
compares two *configurations* directly, with no reader fitted and no label supplied to
anything, which is exactly the case it was designed for (§35a, and the outline correction
in IMPLEMENTATION.md §7.2).

  a. distance-matrix correlation -- embedding distance against true TRAVEL distance, and
     separately against haversine. Better agreement with travel than with haversine means
     barrier structure entered the representation.
  b. PCA spectrum and effective dimensionality per arm, and whether PC1 is still the
     remoteness scalar (r = 0.543 with the mean log label at V=2,092) rather than a
     coordinate.
  c. unsupervised reconstruction (MDS / Isomap) of the table against real coordinates,
     global and per region.

  python3 scripts/task45_stage3.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from swm import frames as F                                       # noqa: E402
from swm.cities import CityIndex                                  # noqa: E402
from swm.locks import single_writer, write_json_guarded           # noqa: E402
from task45_stage0 import CKPTS, REGION_FILE, real_table          # noqa: E402

CACHE, RUNS = ROOT/"data"/"cache", ROOT/"runs"
FRAME = "cities_cities15000_wdedup_pop50000.parquet"
EARTH_R_KM = 6371.0088


def sample_pairs(n: int, k: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    i = rng.integers(0, n, size=k * 2)
    j = rng.integers(0, n, size=k * 2)
    m = i != j
    return i[m][:k], j[m][:k]


def distance_correlations(E, xyz, n_pairs: int = 400_000) -> dict:
    """(a) Embedding distance against travel and against haversine, on the same pairs.

    Travel distance is the §30a global proxy; pairs in different graph components have no
    travel distance and are dropped rather than given a sentinel, so the two correlations
    are reported on the *same* finite subset and are comparable to each other."""
    from scipy.stats import spearmanr
    D = np.load(CACHE / "t43_globalD.npy", mmap_mode="r")
    i, j = sample_pairs(len(xyz), n_pairs)
    trav = np.asarray(D[i, j], dtype=np.float64)
    ok = np.isfinite(trav)
    i, j, trav = i[ok], j[ok], trav[ok]
    hav = np.arccos(np.clip((xyz[i] * xyz[j]).sum(1), -1, 1)) * EARTH_R_KM
    emb = np.linalg.norm(E[i] - E[j], axis=1)
    out = {"n_pairs_sampled": int(n_pairs), "n_pairs_finite": int(len(i)),
           "spearman_emb_travel": float(spearmanr(emb, trav).statistic),
           "spearman_emb_haversine": float(spearmanr(emb, hav).statistic),
           "spearman_travel_haversine": float(spearmanr(trav, hav).statistic)}
    out["travel_minus_haversine"] = (out["spearman_emb_travel"]
                                     - out["spearman_emb_haversine"])
    # banded, because a global rank correlation is dominated by the long pairs
    for lo, hi in ((0, 1000), (1000, 2500), (2500, 5000), (5000, 10000), (10000, 25000)):
        m = (hav >= lo) & (hav < hi)
        if m.sum() < 200:
            continue
        out[f"band_{lo}_{hi}"] = {
            "n": int(m.sum()),
            "emb_travel": float(spearmanr(emb[m], trav[m]).statistic),
            "emb_haversine": float(spearmanr(emb[m], hav[m]).statistic)}
    return out


def pc1_meaning(E, xyz, idx) -> dict:
    """(b) Is PC1 the remoteness scalar or a coordinate?

    Remoteness is each city's mean log travel distance to everywhere it can reach -- the
    scalar §8 found PC1 tracking at r = 0.543. Compared against the best any single true
    coordinate axis achieves, so 'it is remoteness rather than a coordinate' is a
    comparison and not an assertion."""
    from scipy.stats import pearsonr
    D = np.load(CACHE / "t43_globalD.npy", mmap_mode="r")
    rng = np.random.default_rng(0)
    cols = np.sort(rng.choice(len(xyz), 2000, replace=False))
    block = np.asarray(D[:, cols], dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        lg = np.log(np.where(np.isfinite(block) & (block > 0), block, np.nan))
    remote = np.nanmean(lg, axis=1)
    z = E - E.mean(0)
    u, s, vt = np.linalg.svd(z, full_matrices=False)
    pc = z @ vt[:3].T
    ok = np.isfinite(remote)
    out = {"pc1_vs_remoteness_r": float(pearsonr(pc[ok, 0], remote[ok]).statistic),
           "n_with_remoteness": int(ok.sum()),
           "pc1_vs_best_true_axis_r": float(max(
               abs(pearsonr(pc[:, 0], xyz[:, d]).statistic) for d in range(3))),
           "pc2_vs_remoteness_r": float(pearsonr(pc[ok, 1], remote[ok]).statistic),
           "var_frac": [float(v) for v in (s**2 / (s**2).sum())[:6]]}
    return out


def unsupervised_reconstruction(E, xyz, region, n: int = 2500, seed: int = 0) -> dict:
    """(c) MDS and Isomap on the embedding's own distances, scored against real
    coordinates by Procrustes -- global, and per region fitted independently.

    The pair that matters is the same one Stage 1 plots: a reconstruction that is good
    per region and bad globally is a patchwork of charts, however good each chart is."""
    from scipy.spatial import procrustes
    from sklearn.manifold import MDS, Isomap
    rng = np.random.default_rng(seed)
    sub = np.sort(rng.choice(len(E), min(n, len(E)), replace=False))
    out = {"n_subsample": int(len(sub))}
    for name, algo in (("mds", MDS(n_components=3, dissimilarity="euclidean",
                                   normalized_stress="auto", random_state=seed,
                                   n_init=1, max_iter=200)),
                       ("isomap", Isomap(n_components=3, n_neighbors=12))):
        try:
            Y = algo.fit_transform(E[sub])
        except Exception as e:                                    # noqa: BLE001
            out[name] = {"error": str(e)}
            continue
        g = float(procrustes(xyz[sub], Y)[2])
        per = {}
        for r in np.unique(region[sub]):
            m = region[sub] == r
            if m.sum() < 50:
                continue
            per[str(int(r))] = float(procrustes(xyz[sub][m], Y[m])[2])
        out[name] = {"disparity_global": g,
                     "disparity_per_region": per,
                     "disparity_per_region_median": float(np.median(list(per.values())))}
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arms", nargs="+",
                   default=["ck_t39_d64_seed0", "ck_t39_d64_seed1", "ck_t39_d64_seed2",
                            "ck_t43sk_seed0", "ck_t43dr_seed0", "ck_untrained"])
    p.add_argument("--out", default=str(RUNS/"aug29"/"t45_stage3.json"))
    a = p.parse_args(argv)

    idx = CityIndex.load(CACHE / FRAME)
    xyz = idx.xyz
    region = np.load(REGION_FILE)["region"].astype(int)
    rep = {"frame": FRAME, "V": int(idx.n),
           "region_file": str(REGION_FILE),
           "region_sha256": F.sha256_file(REGION_FILE),
           "note": "Procrustes is CORRECT here (§7.1, unsupervised); it is the variant "
                   "IMPLEMENTATION.md §7.2 was corrected to exclude for supervised probes",
           "arms": {}}
    with single_writer(a.out):
        for name in a.arms:
            E, ck, seed = real_table(name, idx.n)
            print(f"{name} ({ck})", flush=True)
            e = {"checkpoint": ck, "seed": seed,
                 "distances": distance_correlations(E, xyz),
                 "pca": F.pca_spectrum(E),
                 "pc1": pc1_meaning(E, xyz, idx),
                 "reconstruction": unsupervised_reconstruction(E, xyz, region)}
            rep["arms"][name] = e
            d = e["distances"]
            print(f"  emb~travel {d['spearman_emb_travel']:+.3f}  "
                  f"emb~haversine {d['spearman_emb_haversine']:+.3f}  "
                  f"(travel−hav {d['travel_minus_haversine']:+.3f})", flush=True)
            print(f"  PC1~remoteness r {e['pc1']['pc1_vs_remoteness_r']:+.3f}  "
                  f"PC1~best true axis r {e['pc1']['pc1_vs_best_true_axis_r']:+.3f}  "
                  f"PR {e['pca']['participation_ratio']:.2f}", flush=True)
            for m in ("mds", "isomap"):
                r = e["reconstruction"].get(m, {})
                if "disparity_global" in r:
                    print(f"  {m:7s} disparity global {r['disparity_global']:.4f}  "
                          f"per-region median {r['disparity_per_region_median']:.4f}",
                          flush=True)
        write_json_guarded(a.out, rep)
    print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
