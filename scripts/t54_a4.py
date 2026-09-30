#!/usr/bin/env python3
"""
Task 54 a4 -- BARRIERS, measured as detour TRACKING rather than as a ratio of medians.

The ratio table (`t54_reportA.py`) reports median(pred/travel) and median(pred/gc) per
family. Two problems with reading routing off those:

  1. medians do not compose -- median(pred/gc) is not median(pred/travel) x median(travel/gc),
     so a family's numbers cannot be checked against its own detour;
  2. median(pred/travel) ~ 1 is close to TAUTOLOGICAL for any inversion that fitted at all,
     because true travel is exactly what v was optimised against. It measures fit, not
     routing.

The non-tautological question is whether the DETOUR the model predicts for a location it
has never seen tracks the detour that location actually has. So, per target and per
HELD-OUT window:

    true_detour = median_j( travel(p,j) / gc(p,j) )
    pred_detour = median_j( pred(p,j)   / gc(p,j) )

and then the regression of pred_detour on true_detour ACROSS targets. Slope ~1 with a
positive correlation means the model applied its own barrier structure to a new point;
slope ~0 means it emitted the same detour everywhere regardless of geography, which is
what "no routing" looks like and what the ratio table cannot distinguish.

Controls carried through: the nearest real city's row (a real embedding, so a floor that
already knows the geography) and a random in-band vector.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import torch                                                            # noqa: E402
import t53_common as C                                                  # noqa: E402
import t54_common as T                                                  # noqa: E402
import t54_blockA as BA                                                 # noqa: E402
from swm.geo import haversine_km                                        # noqa: E402

TGT = T.OUT / "t54_targets"
A = T.OUT / "t54_a"
FAMS = ["inv_water", "inv_land", "grid", "traverse"]


def detours(sub, wins, V):
    """(true_detour, pred_detour) per window, pred averaged over restarts."""
    s = T.score(sub, wins, V)
    td, pd = [], []
    for wi, w in enumerate(wins):
        m = w.mask
        g = w.gc_km[m]
        ok = g > 1
        if ok.sum() < 20:
            continue
        td.append(float(np.median(w.y_km[m][ok] / g[ok])))
        pk = s["pred_km"][wi][:, ok]
        pd.append(float(np.median(np.median(pk, axis=0) / g[ok])))
    return td, pd


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", required=True)
    ap.add_argument("--arm", default="clip")
    a = ap.parse_args(argv)
    sub = C.Subject(a.subject)
    world = C.world(); latlon = world["latlon"]
    rows = {}
    p = A / a.subject / "_rows.jsonl"
    for l in p.read_text().splitlines():
        if not l.strip():
            continue
        try:
            r = json.loads(l)
        except Exception:
            continue
        if r.get("arm") == a.arm and r.get("family") in FAMS:
            rows[r["target"]] = r
    out = {"schema": "t54.a4.v1", "subject": a.subject, "arm": a.arm,
           "prov": sub.prov, "families": {}}
    for fam in FAMS:
        recs = []
        for name, r in sorted(rows.items()):
            if r["family"] != fam:
                continue
            f = A / a.subject / f"V_{name}_{r['n_train']}_{a.arm}.npz"
            tf = TGT / f"{name}.npz"
            if not (f.exists() and tf.exists()):
                continue
            d = np.load(tf, allow_pickle=True)
            W = len(d["window_id"])
            held = list(range(W - BA.N_HELD, W))
            wins = BA.make_wins(sub, d, held)
            if len(wins) < 2:
                continue
            V = torch.from_numpy(np.load(f)["V"].astype(np.float32)).to(sub.device)
            td, pd = detours(sub, wins, V)
            if not td:
                continue
            near = int(np.argmin(haversine_km(r["lat"], r["lon"],
                                              latlon[:, 0], latlon[:, 1])))
            Vc = torch.from_numpy(sub.table[near].astype(np.float32)).to(sub.device).unsqueeze(0)
            _, pdc = detours(sub, wins, Vc)
            nr = float(np.median(np.linalg.norm(sub.table, axis=1)))
            rng = np.random.default_rng(54)
            Rv = rng.standard_normal((4, sub.d)); Rv = Rv / np.linalg.norm(Rv, axis=1, keepdims=True) * nr
            Vr = torch.from_numpy(Rv.astype(np.float32)).to(sub.device)
            _, pdr = detours(sub, wins, Vr)
            recs.append({"target": name, "lat": r["lat"], "lon": r["lon"],
                         "true_detour": float(np.mean(td)),
                         "pred_detour": float(np.mean(pd)),
                         "pred_detour_nearest_row": float(np.mean(pdc)) if pdc else None,
                         "pred_detour_random": float(np.mean(pdr)) if pdr else None})
        if len(recs) < 4:
            continue
        tt = np.array([x["true_detour"] for x in recs])
        pp = np.array([x["pred_detour"] for x in recs])
        cc = np.array([x["pred_detour_nearest_row"] for x in recs], float)
        rr = np.array([x["pred_detour_random"] for x in recs], float)
        def fit(y):
            ok = np.isfinite(y) & np.isfinite(tt)
            if ok.sum() < 4 or np.std(tt[ok]) == 0:
                return None
            sl, ic = np.polyfit(tt[ok], y[ok], 1)
            return {"slope": float(sl), "intercept": float(ic),
                    "r": float(np.corrcoef(tt[ok], y[ok])[0, 1]), "n": int(ok.sum())}
        out["families"][fam] = {
            "n_targets": len(recs),
            "true_detour_mean": float(tt.mean()), "true_detour_range": [float(tt.min()), float(tt.max())],
            "pred_detour_mean": float(pp.mean()),
            "fit_inverted": fit(pp), "fit_nearest_row": fit(cc), "fit_random": fit(rr),
            "rows": recs}
    C.atomic_json(T.OUT / "t54_a4" / f"{a.subject}_{a.arm}.json", out)
    print(f"\n[{a.subject} / {a.arm}]  pred_detour regressed on true_detour, held-out windows")
    h = f"  {'family':11s}{'n':>4s}{'true_mean':>11s}{'pred_mean':>11s}{'slope':>8s}{'r':>7s}{'ctrl_slope':>12s}{'ctrl_r':>8s}{'rand_slope':>12s}"
    print(h)
    for fam, v in out["families"].items():
        fi, fc, fr = v["fit_inverted"], v["fit_nearest_row"], v["fit_random"]
        print(f"  {fam:11s}{v['n_targets']:>4d}{v['true_detour_mean']:11.3f}{v['pred_detour_mean']:11.3f}"
              f"{(fi['slope'] if fi else float('nan')):8.3f}{(fi['r'] if fi else float('nan')):7.3f}"
              f"{(fc['slope'] if fc else float('nan')):12.3f}{(fc['r'] if fc else float('nan')):8.3f}"
              f"{(fr['slope'] if fr else float('nan')):12.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
