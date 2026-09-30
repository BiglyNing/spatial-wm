#!/usr/bin/env python3
"""
Task 63 Block C2 -- classical MDS on EVERY table, not just the null's.

§7.1 specified unsupervised reconstruction for both subjects; only the null ever got it.
§13 records the null's table "reading absolute position at +0.9967 on held-out cities"
while scoring 0.540 adversarial -- and §56f's own text calls that a case of the null
having "done classical MDS".  That phrase is a GLOSS: the +0.9967 is an MLP PROBE on
`position_xyz`, a SUPERVISED reader with true coordinates as its target.  No classical
MDS -- an UNSUPERVISED reconstruction that uses no coordinates at all -- has ever been run
on any table in this project.  This runs it on Block A's full subject list.

WHAT IS ACTUALLY MEASURED.  The embedding table is a set of 64-d rows.  Take the
pairwise EUCLIDEAN distances between rows for a sample of cities, classical-MDS them to
3 dimensions, and Procrustes the result against the cities' TRUE xyz.  No label, no
target, no fitted reader: the only question is whether the table's own geometry, read
unsupervised, is the world's geometry.

  ALIGNMENT.  Procrustes with scaling and reflection is correct HERE and is not the
  §13-retracted case.  That retraction ("Procrustes with scaling before scoring
  coordinate targets... uses eval labels to undo the reader's own shrinkage") is about
  SUPERVISED probe outputs, which already emit coordinates in the target frame.  An
  unsupervised MDS embedding has NO frame, NO scale and NO handedness -- they are not
  recoverable from distances even in principle -- so aligning them is part of the
  measurement rather than a leak.  Stated because the distinction decides admissibility.

  Reported both ways regardless: `disparity` (scipy's Procrustes, scale-free) and R2
  against true xyz after the aligning similarity transform.

SAMPLE.  MDS is O(n^3); n=2,500 cities sampled once with a fixed seed and reused for
every subject, so subjects differ only in their table.  §48's own MDS cell used the same
2,500-city subsample (§13: "Swept over {2,3,4,6,10,20}, classical MDS, 2,500-city
subsample").

  python3 scripts/t63_blockC2.py --subjects all
"""
from __future__ import annotations

import argparse, json, socket, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import t63_common as T                                                  # noqa: E402
from swm.recover import classical_mds                                   # noqa: E402


def procrustes_fit(X: np.ndarray, Y: np.ndarray):
    """Align X to Y by the best similarity transform (rotation+reflection+scale+shift).

    Returns (disparity, r2, aligned_X).  `disparity` is scipy's normalised Procrustes
    statistic on the standardised configurations; `r2` is the variance of Y explained by
    the aligned X in the ORIGINAL units of Y (km), which is the interpretable one.
    """
    from scipy.spatial import procrustes
    m1, m2, disp = procrustes(Y, X)          # both standardised internally
    # r2 in Y's own units: solve the similarity transform explicitly.
    Xc = X - X.mean(0)
    Yc = Y - Y.mean(0)
    U, S, Vt = np.linalg.svd(Xc.T @ Yc)
    R = U @ Vt
    scale = S.sum() / (Xc ** 2).sum() if (Xc ** 2).sum() > 0 else 0.0
    Xa = scale * (Xc @ R)
    ss = (Yc ** 2).sum()
    r2 = float(1.0 - ((Yc - Xa) ** 2).sum() / ss) if ss > 0 else float("nan")
    return float(disp), r2, Xa + Y.mean(0)


def run(name: str, sample: np.ndarray, xyz: np.ndarray, n_dims: int = 3) -> dict:
    key, role = T.SUBJECTS[name]
    E, prov = T.load_table(key)
    tsha = T.sha16(E)
    R = E[sample]
    # pairwise Euclidean distance between embedding rows -- the table's own geometry
    G = R @ R.T
    sq = np.diag(G)
    D2 = np.maximum(sq[:, None] + sq[None, :] - 2 * G, 0.0)
    D = np.sqrt(D2)
    coords = classical_mds(D, n_dims=n_dims)
    disp, r2, _ = procrustes_fit(coords, xyz[sample])
    assert T.sha16(E) == tsha, f"{name}: embedding table changed during scoring"
    return {"subject": name, "role": role, "trained_on": T.TRAINED_ON[name],
            "table_sha16": tsha, "provenance": prov,
            "procrustes_disparity": disp, "r2_vs_true_xyz": r2,
            "n_dims": int(n_dims), "n_cities": int(len(sample))}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", nargs="*", default=["all"])
    ap.add_argument("--n-sample", type=int, default=2500)
    ap.add_argument("--seed", type=int, default=63)
    a = ap.parse_args(argv)

    subs = T.ORDER if a.subjects == ["all"] else a.subjects
    T.OUT.mkdir(parents=True, exist_ok=True)

    import t53_common as C
    w = C.world()
    xyz = np.asarray(w["xyz"], dtype=np.float64)
    rng = np.random.default_rng(a.seed)
    sample = np.sort(rng.choice(T.V_EXPECT, a.n_sample, replace=False))

    rows = {}
    for s in subs:
        t0 = time.time()
        rows[s] = run(s, sample, xyz)
        rows[s]["seconds"] = round(time.time() - t0, 1)
        r = rows[s]
        print(f"[{s:18s}] disparity={r['procrustes_disparity']:.4f} "
              f"R2_vs_true_xyz={r['r2_vs_true_xyz']:+.4f}")

    out = {"schema": "t63.blockC2.v1", "unit": "classical_mds_unsupervised",
           "note": ("UNSUPERVISED: classical MDS on pairwise Euclidean distances between "
                    "embedding ROWS, Procrustes-aligned to true xyz. No coordinate enters "
                    "the reconstruction; alignment only fixes frame/scale/handedness, "
                    "which distances cannot determine even in principle."),
           "evaluated_on": "embedding table rows (no exam involved)",
           "sample": {"n": int(a.n_sample), "seed": int(a.seed),
                      "sha16": T.sha16(sample)},
           "region_sha": w["region_sha"],
           "subjects": rows, "host": socket.gethostname(),
           "written": time.strftime("%Y-%m-%d %H:%M:%S"), "complete": True}
    p = T.OUT / "t63_blockC2_mds.json"
    p.write_text(json.dumps(out, indent=2))
    print(f"-> {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
