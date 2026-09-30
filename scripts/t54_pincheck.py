#!/usr/bin/env python3
"""
Task 54 -- METHOD VALIDATION on the subspace-pinned model (§42).  NOT A CLAIM ABOUT THE
TRAINED MODEL, and reported last in the write-up for that reason.

The brief's gate: "If inversion does not recover the known frame coordinates HERE, the
method is broken and every negative below is uninterpretable." a3's transfer number does
not test that -- it asks whether v* predicts distances, not whether v* lands on the frame.
This does test it, because in the pinned arm the answer is known in closed form.

§42's construction freezes 3 of 64 dimensions: E R = P R for all 9,521 rows, with
P = sqrt(f)*a*(X Rᵀ), f = 0.9, a = 0.15986, R [64,3] orthonormal. R has orthonormal
columns, so P R = sqrt(f)*a*X exactly. Therefore for ANY vector v the quantity

    X_hat = (v · R) / (sqrt(f)*a)

is that vector's implied position in the frame's normalised ECEF units, and `km_per_unit`
(5475.46, from the pin metadata) converts it to kilometres. Nothing is fitted.

X's normalisation (mean, scale) is not stored, so it is RECOVERED exactly from the pinned
table itself -- P R / (sqrt(f)*a) is X for every real city, and regressing that on the
cities' true ECEF coordinates returns the affine map with a residual that is reported.

Control: the identical computation on `transformer_seed0`, which never saw this frame.
Its R is meaningless there, so it measures what "no frame" looks like on this instrument.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import t53_common as C                                                  # noqa: E402
import t54_common as T                                                  # noqa: E402
from swm.cities import lonlat_to_xyz                                    # noqa: E402
from swm.geo import haversine_km                                        # noqa: E402

PIN = C.RUNS / "aug30" / "t46_pin" / "pin_f0.90_seed0.npz"
A = T.OUT / "t54_a"
F_FRAC = 0.9


def frame():
    d = np.load(PIN, allow_pickle=True)
    meta = json.loads(str(d["meta"]))
    R = np.asarray(d["R"], float)
    P = np.asarray(d["P"], float)
    a = float(meta["a"]); kmu = float(meta["km_per_unit"])
    X = (P @ R) / (np.sqrt(F_FRAC) * a)              # [9521, 3] exactly, no fit
    return R, X, a, kmu, meta


def main():
    R, Xreal, a, kmu, meta = frame()
    world = C.world()
    latlon = world["latlon"]
    xyz = lonlat_to_xyz(latlon[:, 1], latlon[:, 0]).astype(float)
    # recover the affine map xyz -> X (it is (xyz - mean)/scale); residual reported
    Adesign = np.concatenate([xyz, np.ones((len(xyz), 1))], 1)
    W, *_ = np.linalg.lstsq(Adesign, Xreal, rcond=None)
    resid = float(np.abs(Adesign @ W - Xreal).max())
    print(f"frame recovery: a={a:.6f} km_per_unit={kmu:.2f} "
          f"affine xyz->X max residual {resid:.3e}  (exact map, not a fit)")

    out = {"schema": "t54.pincheck.v1", "a": a, "km_per_unit": kmu,
           "affine_residual": resid, "subjects": {}}
    for sub in ("pinned_seed0", "transformer_seed0"):
        d = A / sub
        if not d.exists():
            continue
        rows = {}
        p = d / "_rows.jsonl"
        if not p.exists():
            continue
        for l in p.read_text().splitlines():
            if not l.strip():
                continue
            try:
                r = json.loads(l)
            except Exception:
                continue
            if r.get("arm") in ("free", "clip"):
                rows[(r["target"], r["n_train"], r["arm"])] = r
        for arm in ("free", "clip"):
            recs = []
            for (name, nt, ar), r in rows.items():
                if ar != arm:
                    continue
                f = d / f"V_{name}_{nt}_{arm}.npz"
                if not f.exists():
                    continue
                V = np.load(f)["V"]
                mse = r["in_sample"].get("mse_per_restart")
                j = int(np.argmin(mse)) if mse else 0
                v = np.asarray(V[j], float)
                Xhat = (v @ R) / (np.sqrt(F_FRAC) * a)
                xt = lonlat_to_xyz(np.array([r["lon"]]), np.array([r["lat"]]))[0]
                Xt = (np.concatenate([xt, [1.0]]) @ W)
                recs.append({"target": name, "lat": r["lat"], "lon": r["lon"],
                             "Xhat": Xhat, "Xtrue": Xt,
                             "err_km": float(np.linalg.norm(Xhat - Xt) * kmu),
                             "frac_norm_in_span": float(np.linalg.norm(v @ R)
                                                        / max(1e-12, np.linalg.norm(v)))})
            if len(recs) < 5:
                continue
            H = np.array([x["Xhat"] for x in recs])
            Tt = np.array([x["Xtrue"] for x in recs])
            r2 = []
            for k in range(3):
                ss = ((Tt[:, k] - H[:, k]) ** 2).sum()
                st = ((Tt[:, k] - Tt[:, k].mean()) ** 2).sum()
                r2.append(float(1 - ss / st) if st > 0 else None)
            cors = [float(np.corrcoef(H[:, k], Tt[:, k])[0, 1]) for k in range(3)]
            err = np.array([x["err_km"] for x in recs])
            # A single global scale, fitted once over all targets. v* is norm-clipped to
            # the p99.5 of the real row-norm band, which is ~1.5x a typical real row, so
            # its frame projection is inflated by a constant -- that is a magnitude error,
            # not a direction error, and the two are worth separating. ONE free parameter
            # for the whole set; nothing per-target is fitted.
            num = float((H * Tt).sum()); den = float((H * H).sum())
            scale = num / den if den > 0 else 0.0
            errc = np.linalg.norm(scale * H - Tt, axis=1) * kmu
            r2c = []
            for k in range(3):
                ss = ((Tt[:, k] - scale * H[:, k]) ** 2).sum()
                st = ((Tt[:, k] - Tt[:, k].mean()) ** 2).sum()
                r2c.append(float(1 - ss / st) if st > 0 else None)
            # position error a chance guess would make: the mean pairwise distance
            ll = np.array([[x["lat"], x["lon"]] for x in recs])
            chance = float(np.mean([haversine_km(ll[i, 0], ll[i, 1], ll[:, 0], ll[:, 1]).mean()
                                    for i in range(len(ll))]))
            o = {"n": len(recs), "r2_per_axis": r2, "corr_per_axis": cors,
                 "err_km_median": float(np.median(err)), "err_km_mean": float(err.mean()),
                 "chance_err_km": chance,
                 "global_scale": scale,
                 "err_km_median_calibrated": float(np.median(errc)),
                 "err_km_mean_calibrated": float(errc.mean()),
                 "r2_per_axis_calibrated": r2c,
                 "frac_norm_in_span_mean": float(np.mean([x["frac_norm_in_span"] for x in recs])),
                 "sqrt3_over_64": float(np.sqrt(3 / 64))}
            out["subjects"][f"{sub}_{arm}"] = o
            print(f"\n[{sub} / {arm}]  n={o['n']}")
            print(f"  corr(X_hat, X_true) per axis : {np.round(cors, 3).tolist()}")
            print(f"  R^2 per axis                 : {np.round([x if x is not None else np.nan for x in r2], 3).tolist()}")
            print(f"  implied position error       : median {o['err_km_median']:,.0f} km "
                  f"/ mean {o['err_km_mean']:,.0f} km   (chance {chance:,.0f} km)")
            print(f"  after ONE global scale ({scale:.3f}) : median {o['err_km_median_calibrated']:,.0f} km, "
                  f"R^2 {np.round([x if x is not None else np.nan for x in r2c], 3).tolist()}")
            print(f"  ||v·R||/||v||                : {o['frac_norm_in_span_mean']:.3f} "
                  f"(a random 64-vector gives {o['sqrt3_over_64']:.3f})")
    C.atomic_json(T.OUT / "t54_pincheck.json", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
