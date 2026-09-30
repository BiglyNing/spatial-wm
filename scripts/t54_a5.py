#!/usr/bin/env python3
"""
Task 54 a5 -- THE MANIFOLD. The model's chart, discovered by construction.

Probes go embedding -> coordinates and fail (§6, §33, §35, §38, §40, §44, §47i). This
goes coordinates -> embedding. Those are different problems and one can be well-posed
while the other is not; a5 says plainly which.

Recovers the SET of v* over the a5 sweeps (a lat/lon grid and a great-circle traverse)
and measures ITS geometry, not its relation to any assumed axis:

  intrinsic dimension  PCA spectrum, participation ratio, dim_95, and the classical-MDS
                       scree at {2,3,4,6,10,20} -- the §47 c1 protocol, which has power
  smoothness           ||v*(p1) - v*(p2)|| against geographic separation. The traverse is
                       the clean 1-D read: ~120 km spacing, well inside §41's 604 km
                       coherence length, so a continuous chart must vary smoothly along it
  shape                is the recovered set a 2-manifold / a sphere? Read from the scree
                       and from the distance-vs-separation curve, not asserted
  comparison           the same statistics on the REAL embedding table restricted to the
                       nearest real city of every sweep point, so the two sets are matched
                       in geographic support and only the construction differs

One restart per target: the one with the lowest IN-SAMPLE loss. Choosing on held-out fit
would leak the test set into the object being described.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import t53_common as C                                                  # noqa: E402
import t54_common as T                                                  # noqa: E402
from swm.geo import haversine_km                                        # noqa: E402

A = T.OUT / "t54_a"
DIMS = [2, 3, 4, 6, 10, 20]


def spectrum(X):
    Xc = X - X.mean(0, keepdims=True)
    s = np.linalg.svd(Xc, compute_uv=False)
    var = s ** 2
    if var.sum() <= 0:
        return None
    p = var / var.sum()
    pr = float((var.sum() ** 2) / (var ** 2).sum())
    c = np.cumsum(p)
    return {"participation_ratio": pr,
            "dim_95": int(np.searchsorted(c, 0.95) + 1),
            "dim_90": int(np.searchsorted(c, 0.90) + 1),
            "var_frac_top10": p[:10].tolist(),
            "n": int(len(X))}


def mds_scree(D):
    n = len(D)
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J @ (D ** 2) @ J
    w = np.linalg.eigvalsh((B + B.T) / 2)
    w = w[np.argsort(-w)]
    pos = w[w > 0]
    return {"resid_var": {str(k): float(1.0 - pos[:k].sum() / pos.sum()) for k in DIMS},
            "neg_eig_frac": float(np.abs(w[w < 0]).sum() / np.abs(w).sum()),
            "eig_top12": w[:12].tolist()}


def smoothness(V, ll):
    """||dv|| against geographic separation. A chart gives a rising, saturating curve; a
    lookup gives a flat one at the between-row scale from the first bin onward."""
    n = len(V)
    iu, ju = np.triu_indices(n, 1)
    dv = np.linalg.norm(V[iu] - V[ju], axis=1)
    dg = haversine_km(ll[iu, 0], ll[iu, 1], ll[ju, 0], ll[ju, 1])
    bands = [(0, 100), (100, 250), (250, 500), (500, 1000), (1000, 2000),
             (2000, 4000), (4000, 8000), (8000, 1e9)]
    out = []
    for lo, hi in bands:
        m = (dg >= lo) & (dg < hi)
        if m.sum() >= 5:
            out.append({"band_km": [lo, min(hi, 20100)], "n": int(m.sum()),
                        "dv_mean": float(dv[m].mean()), "dv_median": float(np.median(dv[m])),
                        "dv_sd": float(dv[m].std())})
    from scipy.stats import spearmanr
    r = spearmanr(dg, dv)
    return {"bands": out, "spearman_dv_vs_sep": float(r.statistic),
            "spearman_p": float(r.pvalue), "n_pairs": int(len(dv))}


def main():
    subs = [p.name for p in sorted(A.iterdir()) if p.is_dir()] if A.exists() else []
    world = C.world()
    latlon = world["latlon"]
    out = {"schema": "t54.a5.v1", "dims": DIMS, "subjects": {}}
    for s in subs:
        rp = A / s / "_rows.jsonl"
        if not rp.exists():
            continue
        best = {}
        for l in rp.read_text().splitlines():
            if not l.strip():
                continue
            try:
                r = json.loads(l)
            except Exception:
                continue
            if r.get("family") not in ("grid", "traverse") or r.get("arm") not in ("free", "clip"):
                continue
            k = (r["family"], r["arm"], r["target"])
            best[k] = r
        o = {}
        for fam in ("grid", "traverse", "grid+traverse"):
            for arm in ("free", "clip"):
                keys = [k for k in best
                        if k[1] == arm and (k[0] == fam or fam == "grid+traverse")]
                if len(keys) < 8:
                    continue
                V, ll = [], []
                for k in sorted(keys):
                    r = best[k]
                    f = A / s / f"V_{r['target']}_{r['n_train']}_{arm}.npz"
                    if not f.exists():
                        continue
                    d = np.load(f)
                    mse = r["in_sample"].get("mse_per_restart")
                    j = int(np.argmin(mse)) if mse else 0
                    V.append(d["V"][j]); ll.append([r["lat"], r["lon"]])
                if len(V) < 8:
                    continue
                V = np.array(V, float); ll = np.array(ll, float)
                Dv = np.linalg.norm(V[:, None, :] - V[None, :, :], axis=2)
                rec = {"n_points": len(V), "spectrum": spectrum(V),
                       "mds_scree": mds_scree(Dv), "smoothness": smoothness(V, ll),
                       "norm_mean": float(np.linalg.norm(V, axis=1).mean())}
                # matched comparison: the REAL rows of the nearest real city to each point
                near = [int(np.argmin(haversine_km(a_, b_, latlon[:, 0], latlon[:, 1])))
                        for a_, b_ in ll]
                sub = C.Subject.__new__(C.Subject)     # table only; no GPU needed
                tbl = np.load(A / s / "_table.npy") if (A / s / "_table.npy").exists() else None
                if tbl is None:
                    import torch
                    from swm.model import ModelConfig, SetTransformer
                    meta = json.loads((A / s / "_meta.json").read_text())
                    ck = meta["prov"].get("checkpoint", "")
                    if "#" in ck:
                        p = C.RUNS / ck.split("#")[0]
                        tbl = torch.load(p, map_location="cpu",
                                         weights_only=False)["model"]["embed.weight"].float().numpy()
                    elif "untrained" in ck:
                        cfg = json.loads((C.RUNS / "t39_d64_transformer_seed0" / "config.json").read_text())
                        torch.manual_seed(12345)
                        tbl = SetTransformer(ModelConfig(**cfg["model"])).embed.weight.detach().numpy()
                    np.save(A / s / "_table.npy", tbl)
                R = np.asarray(tbl, float)[near]
                Dr = np.linalg.norm(R[:, None, :] - R[None, :, :], axis=2)
                rec["real_table_matched"] = {"spectrum": spectrum(R),
                                             "mds_scree": mds_scree(Dr),
                                             "smoothness": smoothness(R, ll),
                                             "norm_mean": float(np.linalg.norm(R, axis=1).mean())}
                o[f"{fam}_{arm}"] = rec
        if o:
            out["subjects"][s] = o
    C.atomic_json(T.OUT / "t54_a5.json", out)

    print("\n=== a5  INTRINSIC DIMENSION of the recovered set (vs the real table, matched) ===")
    h = (f"{'subject':20s}{'set':16s}{'arm':6s}{'n':>4s}{'PR':>7s}{'d95':>5s}"
         f"{'resid@2':>9s}{'resid@3':>9s}{'resid@6':>9s}{'negeig':>8s}"
         f"{'PR_real':>9s}{'d95_real':>9s}")
    print(h); print("-" * len(h))
    for s, o in out["subjects"].items():
        for k, v in o.items():
            fam, arm = k.rsplit("_", 1)
            sp, rt = v["spectrum"], v["real_table_matched"]
            print(f"{s:20s}{fam:16s}{arm:6s}{v['n_points']:>4d}{sp['participation_ratio']:7.2f}"
                  f"{sp['dim_95']:5d}{v['mds_scree']['resid_var']['2']:9.4f}"
                  f"{v['mds_scree']['resid_var']['3']:9.4f}{v['mds_scree']['resid_var']['6']:9.4f}"
                  f"{v['mds_scree']['neg_eig_frac']:8.4f}"
                  f"{rt['spectrum']['participation_ratio']:9.2f}{rt['spectrum']['dim_95']:9d}")

    print("\n=== a5  SMOOTHNESS  ||dv|| vs geographic separation (Spearman) ===")
    for s, o in out["subjects"].items():
        for k, v in o.items():
            print(f"{s:20s}{k:22s} rho={v['smoothness']['spearman_dv_vs_sep']:+.3f} "
                  f"(real table matched: {v['real_table_matched']['smoothness']['spearman_dv_vs_sep']:+.3f})"
                  f"  n_pairs={v['smoothness']['n_pairs']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
