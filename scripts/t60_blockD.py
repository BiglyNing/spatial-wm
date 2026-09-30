#!/usr/bin/env python3
"""
Task 60 Block D -- causal consumption of the L4 linear probe direction.  GATED on B.

THE QUESTION. Reading a direction out of the residual stream shows it is THERE. It does
not show the model USES it. Block D displaces a city's L4 activation along the direction
the L4 linear probe says corresponds to a known spatial displacement, and asks whether
the model's own predicted travel distances move the way a genuine relocation would.

THE DIRECTION. The Block A probe is StandardScaler + RidgeCV, so its map is linear:
    y = coef @ (h - mean)/scale + intercept   =>   A = coef / scale,  y = A h + c
The minimum-norm activation displacement that the probe reads as a spatial displacement
Dy is  dh = pinv(A) @ Dy.  Dy is built in the city's own ENU frame (east / north) at
several magnitudes, converted to the unit-sphere ECEF units the target lives in.

THE EXPECTED SHIFT. Moving destination x by a tangential Dx changes the great-circle
angle from the source s by  dtheta = u_away . Dx, with u_away = ((s.x)x - s)/sin(theta)
the unit tangent at x pointing away from s. Travel = detour * great-circle and the detour
ratio is locally constant, so  d log(travel) ~= dtheta / theta.  The model emits
NORMALISED log travel distance, so its shift in log-km is  d_out * y_std.

THE CONTROLS, both required by the brief:
  * a RANDOM direction of matched norm -- isolates "the model responds to this
    direction" from "the model responds to any perturbation of this size";
  * the OTHER tokens in the same window -- relocating city j should move the
    source->j prediction and leave source->k alone. This is the specificity half of
    "predicted distances to all other cities move as a genuine relocation would".

Everything is reported as a regression over many cities and many magnitudes. No selected
examples appear anywhere in the output.

    python3 scripts/t60_blockD.py --subject model_seed0
"""
from __future__ import annotations

import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from t60_common import ACTS, OUT, RUNS, SUBJECTS, load_eval_corpus      # noqa: E402
from swm.model import ModelConfig, SetTransformer                       # noqa: E402
from swm.probes import city_folds, _fit_model                           # noqa: E402

R_KM = 6371.0088
LABEL_STATS = RUNS / "t28_shared" / "label_stats.json"
MAGS_KM = (-1000.0, -500.0, -200.0, -100.0, 100.0, 200.0, 500.0, 1000.0)
DIRS = ("east", "north")


def enu(x):
    """(east, north) unit tangents at unit-sphere point x."""
    z = np.array([0.0, 0.0, 1.0])
    e = np.cross(z, x)
    ne = np.linalg.norm(e)
    e = e / ne if ne > 1e-12 else np.array([1.0, 0.0, 0.0])
    n = np.cross(x, e)
    return e, n / np.linalg.norm(n)


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--subject", default="model_seed0")
    # 56f found the depth curve PEAKS at L1-L2 and declines through L4, and 56g found the
    # calibration ladder separates at L1 and is collapsed at L4. The brief names L4; the
    # site is made an argument so the intervention can also be run where the instrument
    # actually discriminates, and both are reported.
    p.add_argument("--site", type=int, default=4, help="residual-stream site (4 = L4)")
    p.add_argument("--windows", type=int, default=60)
    p.add_argument("--cities-per-window", type=int, default=20)
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)

    t0 = time.time()
    device = a.device if torch.cuda.is_available() else "cpu"
    y_std = json.loads(LABEL_STATS.read_text())["y_std"]
    corpus, idx = load_eval_corpus()
    xyz = idx.xyz

    # ---- the probe, fitted exactly as Block A fits it -----------------------------
    SITE = a.site
    z = np.load(ACTS / "sites.npz")
    cid = z["cid"]
    Y = z["y_pos_vs_setmean"]
    H = np.load(ACTS / f"{a.subject}.npz", allow_pickle=True)[f"s{SITE}"]
    n_cities = int(cid.max()) + 1
    fit_c, ev_c = city_folds(n_cities, 3, seed=0)[0]
    rng = np.random.default_rng(0)
    fi = np.nonzero(np.isin(cid, fit_c))[0]
    fi = rng.choice(fi, min(20000, len(fi)), replace=False)
    sc, m = _fit_model(H[fi], Y[fi], "regression", "linear", 0)
    A = m.coef_ / sc.scale_[None, :]               # y = A h + c
    Ap = np.linalg.pinv(A)                         # (128, 3) minimum-norm inverse
    probe_train_r2 = float(m.score(sc.transform(H[fi]), Y[fi]))

    # ---- the model -----------------------------------------------------------------
    ck = torch.load(RUNS / SUBJECTS[a.subject]["dir"] / "ckpt_final.pt",
                    map_location=device, weights_only=False)
    model = SetTransformer(ModelConfig(**ck["config"])).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    rest = list(model.encoder.layers[SITE:])

    def continue_from(h, key_padding):
        for layer in rest:
            h = layer(h, src_key_padding_mask=key_padding)
        return model.head(model.norm(h)).squeeze(-1)

    # windows whose cities are EVAL cities (probe never fitted on them)
    ev_set = set(ev_c.tolist())
    rows = []
    spec = []
    wins = rng.choice(corpus.n_examples, min(a.windows * 3, corpus.n_examples),
                      replace=False)
    used = 0
    with torch.no_grad():
        for wi in wins:
            if used >= a.windows:
                break
            n = int(corpus.n[wi])
            ids_np = corpus.city_ids[wi, :n]
            valid = corpus.valid[wi, :n]
            sp = int(corpus.source_pos[wi])
            cand = [t for t in np.nonzero(valid)[0]
                    if t != sp and int(ids_np[t]) in ev_set]
            if len(cand) < 5:
                continue
            used += 1
            pick = rng.choice(cand, min(a.cities_per_window, len(cand)), replace=False)

            ids = torch.from_numpy(ids_np.astype(np.int64))[None].to(device)
            pad = torch.from_numpy(ids_np >= 0)[None].to(device)
            src = torch.zeros_like(pad)
            src[0, sp] = True
            states = model.hidden_states(ids, src, pad)
            h4 = states[SITE]                                  # [1, n, 128]
            kp = ~pad
            base = continue_from(h4.clone(), kp)[0].cpu().numpy()

            s_vec = xyz[int(ids_np[sp])]
            jobs = []
            for t in pick:
                x = xyz[int(ids_np[t])]
                e_hat, n_hat = enu(x)
                u = float(np.clip(np.dot(s_vec, x), -1, 1))
                theta = float(np.arccos(u))
                if theta < 1e-6:
                    continue
                sp_perp = s_vec - u * x
                u_away = (u * x - s_vec) / max(np.linalg.norm(sp_perp), 1e-12)
                for dname, dvec in (("east", e_hat), ("north", n_hat)):
                    for mag in MAGS_KM:
                        Dx = (mag / R_KM) * dvec                 # unit-sphere units
                        dh = Ap @ Dx                             # [128]
                        exp_dlog = float(np.dot(u_away, Dx) / theta)
                        jobs.append((t, dname, mag, theta, dh, exp_dlog))
            if not jobs:
                continue

            # probe direction, then a matched-norm random direction per job
            for arm in ("probe", "random"):
                for s0 in range(0, len(jobs), a.batch):
                    chunk = jobs[s0:s0 + a.batch]
                    hb = h4.repeat(len(chunk), 1, 1).clone()
                    for bi, (t, dname, mag, theta, dh, expd) in enumerate(chunk):
                        if arm == "probe":
                            d = dh
                        else:
                            g = rng.normal(size=dh.shape)
                            d = g / np.linalg.norm(g) * np.linalg.norm(dh)
                        hb[bi, t] += torch.as_tensor(d, dtype=hb.dtype, device=device)
                    outb = continue_from(hb, kp.repeat(len(chunk), 1)).cpu().numpy()
                    for bi, (t, dname, mag, theta, dh, expd) in enumerate(chunk):
                        d_out = float(outb[bi, t] - base[t])
                        rows.append({
                            "arm": arm, "window": int(wi), "token": int(t),
                            "city": int(ids_np[t]), "dir": dname, "mag_km": mag,
                            "gc_km": theta * R_KM,
                            "dh_norm": float(np.linalg.norm(dh)),
                            "expected_dlog": expd,
                            "observed_dlog": d_out * y_std,
                        })
                        if arm == "probe":
                            oth = np.abs(outb[bi] - base) * y_std
                            mask = np.ones(len(oth), bool)
                            mask[t] = False
                            mask[sp] = False
                            mask &= valid[:len(oth)]
                            spec.append({"self": abs(d_out * y_std),
                                         "others_mean": float(oth[mask].mean()),
                                         "others_p95": float(np.percentile(oth[mask], 95)),
                                         "mag_km": mag})

    # ---- regressions ----------------------------------------------------------------
    def fit(sel):
        x = np.array([r["expected_dlog"] for r in sel])
        y = np.array([r["observed_dlog"] for r in sel])
        if len(x) < 10:
            return None
        Z = np.vstack([x, np.ones_like(x)]).T
        w, *_ = np.linalg.lstsq(Z, y, rcond=None)
        pred = Z @ w
        r2 = float(1 - ((y - pred) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-18))
        # city-level bootstrap on the slope
        cities = np.array([r["city"] for r in sel])
        uq = np.unique(cities)
        bs = []
        rr = np.random.default_rng(7)
        for _ in range(300):
            pk = rr.choice(uq, len(uq), replace=True)
            ii = np.concatenate([np.nonzero(cities == c)[0] for c in pk])
            Zb = np.vstack([x[ii], np.ones(len(ii))]).T
            wb, *_ = np.linalg.lstsq(Zb, y[ii], rcond=None)
            bs.append(wb[0])
        return {"slope": float(w[0]), "intercept": float(w[1]), "r2": r2,
                "slope_ci": [float(np.percentile(bs, 2.5)),
                             float(np.percentile(bs, 97.5))],
                "n": int(len(x)), "n_cities": int(len(uq)),
                "corr": float(np.corrcoef(x, y)[0, 1])}

    pr = [r for r in rows if r["arm"] == "probe"]
    rn = [r for r in rows if r["arm"] == "random"]
    rep = {
        "task": "t60_blockD", "schema": "t60.D.v1", "subject": a.subject,
        "written": time.strftime("%F %T"),
        "checkpoint": f"{SUBJECTS[a.subject]['dir']}/ckpt_final.pt",
        "trained_on": "t28 fresh-per-batch stream @ operating point",
        "evaluated_on": "t28_heldwin (held-out windows), eval-fold cities only",
        "site": f"L{SITE}", "probe": f"StandardScaler+RidgeCV on pos_vs_setmean at L{SITE}, fold 0 fit set",
        "probe_train_r2": probe_train_r2,
        "n_windows": used, "magnitudes_km": list(MAGS_KM), "directions": list(DIRS),
        "y_std": y_std,
        "probe_direction": fit(pr), "random_direction": fit(rn),
        "by_magnitude": {f"{mg:+.0f}": fit([r for r in pr if r["mag_km"] == mg])
                         for mg in MAGS_KM},
        "by_direction": {d: fit([r for r in pr if r["dir"] == d]) for d in DIRS},
        "specificity": {
            "n": len(spec),
            "self_mean_abs_dlog": float(np.mean([s["self"] for s in spec])),
            "others_mean_abs_dlog": float(np.mean([s["others_mean"] for s in spec])),
            "others_p95_abs_dlog": float(np.mean([s["others_p95"] for s in spec])),
            "self_over_others": float(np.mean([s["self"] for s in spec])
                                      / max(np.mean([s["others_mean"] for s in spec]), 1e-18)),
        },
        "secs": round(time.time() - t0, 1),
    }
    outp = Path(a.out) if a.out else (OUT / f"t60_blockD_L{SITE}_{a.subject}.json")
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(rep, indent=2))
    print(json.dumps({k: v for k, v in rep.items() if k != "by_magnitude"}, indent=2))
    print(f"\nwrote {outp}  [{rep['secs']}s]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
