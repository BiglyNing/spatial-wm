#!/usr/bin/env python3
"""
Task 46 A6 -- blocked MDS.

§40 reports per-region MDS/Isomap disparity 0.53-0.70, which says real local structure
exists. §35/§41a report a blocked probe diagonal of -0.200, which says the local
structure does not survive a spatially contiguous holdout. Those are in tension only
because they are measured differently: §40 fits the Procrustes alignment on the WHOLE
region and scores it on the same cities.

This resolves it. The alignment is fitted on part of a region and applied to a held-out
contiguous block inside that region, so the reconstruction is scored out of sample on the
same kind of split the probe uses.

Disparity here is a BADNESS measure, as in §40: 0 is a perfect reconstruction, ~1 is
none. Defined as

    disparity(eval) = || X_e - (s Y_e R + t) ||^2 / || X_e - mean(X_e) ||^2

with the similarity transform (s, R, t) solved on the FIT rows only. Fitting and scoring
on the same rows reproduces `scipy.spatial.procrustes` to within the standardisation
convention, and that in-sample number is computed alongside every blocked one so the drop
is measured under a single definition rather than across two.

T1 and T3 bracket the trained arms from above (both are exactly linear within a region, so
a blocked holdout must not hurt them) and `untrained` brackets from below.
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
sys.path.insert(0, str(ROOT / "scripts"))

from swm import frames as F                                          # noqa: E402
from swm.locks import single_writer                                  # noqa: E402
from swm.probes import blocked_folds                                 # noqa: E402
from task46_a2_coherence import load_tables                          # noqa: E402

OUT = ROOT / "runs" / "aug30"
REGION_FILE = ROOT / "data" / "cache" / "t43_region.npz"
SPLIT_RNG = 0


def fit_similarity(Y, X):
    """Least-squares similarity transform Y -> X (rotation, uniform scale, translation)."""
    my, mx = Y.mean(0), X.mean(0)
    Yc, Xc = Y - my, X - mx
    u, s, vt = np.linalg.svd(Yc.T @ Xc)
    R = u @ vt
    if np.linalg.det(R) < 0:
        vt[-1] *= -1
        R = u @ vt
    denom = float((Yc ** 2).sum())
    scale = float(s.sum() / denom) if denom > 0 else 0.0
    return scale, R, mx, my


def disparity(Y, X, scale, R, mx, my):
    pred = scale * ((Y - my) @ R) + mx
    ss_tot = float(((X - X.mean(0)) ** 2).sum())
    return float(((X - pred) ** 2).sum() / ss_tot) if ss_tot > 0 else float("nan")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tables", nargs="+",
                   default=["baseline_seed0", "prior_injected_seed0",
                            "shuffled_coords_seed0", "untrained",
                            "T1_global", "T3_charts"])
    p.add_argument("--n", type=int, default=2500)
    p.add_argument("--k", type=int, default=5, help="blocked folds within each region")
    p.add_argument("--out", default=str(OUT / "t46_a6_blockedmds.json"))
    a = p.parse_args(argv)

    from scipy.spatial import procrustes
    from sklearn.manifold import MDS, Isomap

    region_all = np.load(REGION_FILE)["region"].astype(int)
    tables, xyz, _ = load_tables(set(a.tables))
    rng = np.random.default_rng(0)
    sub = np.sort(rng.choice(len(xyz), min(a.n, len(xyz)), replace=False))
    Xs, regs = xyz[sub], region_all[sub]
    print(f"{len(tables)} tables, subsample {len(sub)}, {a.k} blocked folds/region\n",
          flush=True)

    results, t_all = {}, time.time()
    for name, (E, label) in tables.items():
        t0 = time.time()
        row = {"checkpoint": label, "n_subsample": int(len(sub)), "methods": {}}
        for mname, algo in (("mds", MDS(n_components=3, dissimilarity="euclidean",
                                        normalized_stress="auto", random_state=0,
                                        n_init=1, max_iter=200)),
                            ("isomap", Isomap(n_components=3, n_neighbors=12))):
            try:
                Y = algo.fit_transform(E[sub])
            except Exception as e:                                   # noqa: BLE001
                row["methods"][mname] = {"error": str(e)}
                continue
            per_in, per_blk, per_scipy = {}, {}, {}
            for r in np.unique(regs):
                m = np.nonzero(regs == r)[0]
                if len(m) < 50:
                    continue
                Xr, Yr = Xs[m], Y[m]
                per_scipy[str(int(r))] = float(procrustes(Xr, Yr)[2])
                folds = blocked_folds(Xr, k=min(a.k, max(2, len(m) // 10)),
                                      seed=SPLIT_RNG)
                ins, blk = [], []
                for fit_i, ev_i in folds:
                    if len(fit_i) < 20 or len(ev_i) < 5:
                        continue
                    s, R, mx, my = fit_similarity(Yr[fit_i], Xr[fit_i])
                    ins.append(disparity(Yr[fit_i], Xr[fit_i], s, R, mx, my))
                    blk.append(disparity(Yr[ev_i], Xr[ev_i], s, R, mx, my))
                if blk:
                    per_in[str(int(r))] = float(np.mean(ins))
                    per_blk[str(int(r))] = float(np.mean(blk))
            row["methods"][mname] = {
                "disparity_per_region_scipy_whole": per_scipy,
                "disparity_per_region_scipy_whole_median":
                    float(np.median(list(per_scipy.values()))),
                "disparity_in_sample_per_region": per_in,
                "disparity_in_sample_median": float(np.median(list(per_in.values()))),
                "disparity_blocked_per_region": per_blk,
                "disparity_blocked_median": float(np.median(list(per_blk.values()))),
            }
            d = row["methods"][mname]
            print(f"  {name:24s} {mname:7s} "
                  f"scipy(whole) {d['disparity_per_region_scipy_whole_median']:.4f}   "
                  f"in-sample {d['disparity_in_sample_median']:.4f}   "
                  f"BLOCKED {d['disparity_blocked_median']:.4f}", flush=True)
        row["seconds"] = round(time.time() - t0, 1)
        row["provenance"] = F.provenance("embed_table", "city_blocked", "none",
                                         "ecef_abs", "none", SPLIT_RNG,
                                         REGION_FILE.name, "da1ccf45741825eb",
                                         label, None)
        results[name] = row

    dest = Path(a.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with single_writer(dest):
        dest.write_text(json.dumps(
            {"task": "t46_a6_blocked_mds", "k_blocks": a.k, "n_subsample": int(len(sub)),
             "note": "disparity is a BADNESS measure: 0 perfect, ~1 none",
             "tables": results, "total_seconds": round(time.time() - t_all, 1),
             "complete": True}, indent=2, default=float))
    print(f"\nwrote {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
