#!/usr/bin/env python3
"""
Task 54 Block A -- aggregation.  Reads `runs/sep06/t54_a/<subject>/_rows.jsonl`.

Reports, in the order the write-up needs them:
  a3  HELD-OUT WINDOW TRANSFER, swept over n_train -- the test that separates inversion
      from probing, and the one that decides whether anything else here is readable
  a1  identifiability: cos / L2 of v* to the trained row, restart spread, and a1b's
      self-target control
  a2  fit quality by target family, against the model's own error as the floor
  a4  barriers: travel and great-circle ratios, inv_water against inv_land
  a6  every number twice -- free arm and norm-clipped arm -- plus in-distribution fraction

Controls are carried through every table. A transfer number without `null_random` and
`null_far` beside it is unreadable: it says a vector fits, not that it fits BECAUSE it
encodes a location.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import t53_common as C                                                  # noqa: E402
import t54_common as T                                                  # noqa: E402

A = T.OUT / "t54_a"
ORDER = ["transformer_seed0", "transformer_seed1", "transformer_seed2", "L60_seed0",
         "pairmlp_seed0", "untrained", "pinned_seed0"]


def rows(sub):
    p = A / sub / "_rows.jsonl"
    if not p.exists():
        return []
    out = []
    for l in p.read_text().splitlines():
        if l.strip():
            try:
                out.append(json.loads(l))
            except Exception:
                pass
    return out


def mstat(v):
    v = [x for x in v if x is not None and np.isfinite(x)]
    if not v:
        return None
    return {"mean": float(np.mean(v)), "median": float(np.median(v)),
            "sd": float(np.std(v, ddof=1)) if len(v) > 1 else None, "n": len(v)}


def main():
    subs = [p.name for p in sorted(A.iterdir()) if p.is_dir()] if A.exists() else []
    subs = [s for s in ORDER if s in subs] + [s for s in subs if s not in ORDER]
    out = {"schema": "t54.A.v1", "subjects": {}}
    for s in subs:
        rs = rows(s)
        if not rs:
            continue
        fit = [r for r in rs if r.get("arm") in ("free", "clip")]
        o = {"n_rows": len(rs), "n_targets": len({r["target"] for r in fit})}
        # ---- a3 transfer, by arm x n_train ----
        a3 = {}
        for arm in ("free", "clip"):
            for nt in sorted({r["n_train"] for r in fit if r["arm"] == arm}):
                sel = [r for r in fit if r["arm"] == arm and r["n_train"] == nt
                       and r["family"] == "real_seen"]
                if not sel:
                    continue
                a3[f"{arm}_n{nt}"] = {
                    "n_targets": len(sel),
                    "in_sample_mult": mstat([r["in_sample"]["mult_mean"] for r in sel]),
                    "held_out_mult": mstat([r["held_out"]["mult_mean"] for r in sel]),
                    "in_sample_mse": mstat([r["in_sample"]["mse"] for r in sel]),
                    "held_out_mse": mstat([r["held_out"]["mse"] for r in sel]),
                    "transfer_mse_ratio": mstat([r["transfer_mse_ratio"] for r in sel]),
                    "ctrl_self_row_mse": mstat([r["controls"].get("self_row", {}).get("mse") for r in sel]),
                    "ctrl_nearest_row_mse": mstat([r["controls"].get("nearest_row", {}).get("mse") for r in sel]),
                    "ctrl_null_random_mse": mstat([r["controls"].get("null_random", {}).get("mse") for r in sel]),
                    "ctrl_null_far_mse": mstat([r["controls"].get("null_far", {}).get("mse") for r in sel]),
                    "in_dist_frac": mstat([r["ood"]["in_dist_frac"] for r in sel]),
                }
        o["a3"] = a3
        # ---- a1 ----
        a1r = [r for r in fit if "a1" in r and r["n_train"] == 3]
        if a1r:
            o["a1"] = {arm: {"cos_to_true_row": mstat([c for r in a1r if r["arm"] == arm
                                                       for c in r["a1"]["cos_to_true_row"]]),
                             "l2_to_true_row": mstat([c for r in a1r if r["arm"] == arm
                                                      for c in r["a1"]["l2_to_true_row"]]),
                             "true_row_norm": mstat([r["a1"]["true_row_norm"] for r in a1r if r["arm"] == arm]),
                             "v_norm": mstat([c for r in a1r if r["arm"] == arm for c in r["ood"]["norm"]]),
                             "restart_cos_mean": mstat([r["spread"].get("cos_mean") for r in a1r if r["arm"] == arm]),
                             "nn_dist": mstat([c for r in a1r if r["arm"] == arm for c in r["ood"]["nn_dist"]]),
                             } for arm in ("free", "clip")}
        sb = [r for r in rs if r.get("arm") == "selftarget"]
        if sb:
            o["a1b"] = {"cos_to_true_row": mstat([c for r in sb for c in r["a1b"]["cos_to_true_row"]]),
                        "l2_to_true_row": mstat([c for r in sb for c in r["a1b"]["l2_to_true_row"]]),
                        "v_norm": mstat([c for r in sb for c in r["a1b"]["norm"]]),
                        "true_row_norm": mstat([r["a1b"]["true_row_norm"] for r in sb]),
                        "residual_mse": mstat([r["a1b"]["residual_mse"] for r in sb]),
                        "restart_cos_mean": mstat([r["a1b"]["spread"].get("cos_mean") for r in sb]),
                        "n_targets": len(sb)}
        # ---- a2 by family ----
        fam = {}
        for f in sorted({r["family"] for r in fit}):
            for arm in ("free", "clip"):
                sel = [r for r in fit if r["family"] == f and r["arm"] == arm and r["n_train"] == 3]
                if not sel:
                    continue
                fam[f"{f}_{arm}"] = {
                    "n": len(sel),
                    "in_sample_mult": mstat([r["in_sample"]["mult_mean"] for r in sel]),
                    "held_out_mult": mstat([r["held_out"]["mult_mean"] for r in sel]),
                    "held_out_mse": mstat([r["held_out"]["mse"] for r in sel]),
                    "ctrl_null_random_mse": mstat([r["controls"].get("null_random", {}).get("mse") for r in sel]),
                    "ctrl_nearest_row_mse": mstat([r["controls"].get("nearest_row", {}).get("mse") for r in sel]),
                    "in_dist_frac": mstat([r["ood"]["in_dist_frac"] for r in sel])}
        o["a2_by_family"] = fam
        # ---- a4 barriers ----
        a4 = {}
        for f in ("inv_water", "inv_land", "grid", "traverse"):
            for arm in ("free", "clip"):
                sel = [r for r in fit if r["family"] == f and r["arm"] == arm and "a4" in r]
                if not sel:
                    continue
                a4[f"{f}_{arm}"] = {
                    "n": len(sel),
                    "ratio_travel": mstat([r["a4"]["ratio_travel"] for r in sel]),
                    "ratio_gc": mstat([r["a4"]["ratio_gc"] for r in sel]),
                    "median_detour": mstat([r["a4"].get("median_detour") for r in sel]),
                    "ctrl_nearest_ratio_travel": mstat([r["controls"].get("nearest_row_ratio_travel") for r in sel]),
                    "ctrl_nearest_ratio_gc": mstat([r["controls"].get("nearest_row_ratio_gc") for r in sel])}
        o["a4"] = a4
        o["a6_in_dist_frac_overall"] = {
            arm: mstat([r["ood"]["in_dist_frac"] for r in fit if r["arm"] == arm])
            for arm in ("free", "clip")}
        out["subjects"][s] = o
    C.atomic_json(T.OUT / "t54_A.json", out)

    # ---- printed tables ----
    print("\n=== a3  HELD-OUT WINDOW TRANSFER (family real_seen, multiplicative error) ===")
    h = (f"{'subject':20s}{'arm':5s}{'n_tr':>5s}{'n':>4s}{'in':>8s}{'held':>8s}"
         f"{'self_row':>9s}{'nearest':>8s}{'nullrnd':>8s}{'nullfar':>8s}{'mse_in':>8s}{'mse_hld':>8s}")
    print(h); print("-" * len(h))
    for s, o in out["subjects"].items():
        for k, v in o.get("a3", {}).items():
            arm, nt = k.split("_n")
            def g(d):
                return d["mean"] if d else float("nan")
            print(f"{s:20s}{arm:5s}{nt:>5s}{v['n_targets']:>4d}"
                  f"{g(v['in_sample_mult']):8.4f}{g(v['held_out_mult']):8.4f}"
                  f"{g(v['ctrl_self_row_mse']):9.4f}{g(v['ctrl_nearest_row_mse']):8.4f}"
                  f"{g(v['ctrl_null_random_mse']):8.3f}{g(v['ctrl_null_far_mse']):8.3f}"
                  f"{g(v['in_sample_mse']):8.4f}{g(v['held_out_mse']):8.4f}")

    print("\n=== a1  does v* recover the trained row? (n_train=3) ===")
    h = (f"{'subject':20s}{'arm':6s}{'cos_true':>9s}{'restart_cos':>12s}{'|v*|':>8s}"
         f"{'|true|':>8s}{'nn_dist':>9s}")
    print(h); print("-" * len(h))
    for s, o in out["subjects"].items():
        for arm, v in o.get("a1", {}).items():
            def g(d):
                return d["mean"] if d else float("nan")
            print(f"{s:20s}{arm:6s}{g(v['cos_to_true_row']):9.3f}{g(v['restart_cos_mean']):12.3f}"
                  f"{g(v['v_norm']):8.3f}{g(v['true_row_norm']):8.3f}{g(v['nn_dist']):9.3f}")
    print("\n=== a1b SELF-TARGET (invert the model's OWN outputs from the true row) ===")
    for s, o in out["subjects"].items():
        v = o.get("a1b")
        if v:
            def g(d):
                return d["mean"] if d else float("nan")
            print(f"{s:20s} cos_to_true {g(v['cos_to_true_row']):.3f}  |v*| {g(v['v_norm']):.3f}  "
                  f"|true| {g(v['true_row_norm']):.3f}  resid_mse {g(v['residual_mse']):.2e}  "
                  f"restart_cos {g(v['restart_cos_mean']):.3f}  n={v['n_targets']}")

    print("\n=== a4  BARRIERS (held-out windows) ===")
    h = f"{'subject':20s}{'family':11s}{'arm':6s}{'n':>3s}{'x_travel':>10s}{'x_gc':>8s}{'detour':>8s}{'ctrl_trav':>10s}{'ctrl_gc':>9s}"
    print(h); print("-" * len(h))
    for s, o in out["subjects"].items():
        for k, v in o.get("a4", {}).items():
            if not k.startswith(("inv_water", "inv_land")):
                continue
            fam_, arm = k.rsplit("_", 1)
            def g(d):
                return d["mean"] if d else float("nan")
            print(f"{s:20s}{fam_:11s}{arm:6s}{v['n']:>3d}{g(v['ratio_travel']):10.3f}"
                  f"{g(v['ratio_gc']):8.3f}{g(v['median_detour']):8.3f}"
                  f"{g(v['ctrl_nearest_ratio_travel']):10.3f}{g(v['ctrl_nearest_ratio_gc']):9.3f}")

    print("\n=== a6  IN-DISTRIBUTION FRACTION of v* ===")
    for s, o in out["subjects"].items():
        f_ = o["a6_in_dist_frac_overall"]
        print(f"{s:20s} free {(f_['free']['mean'] if f_['free'] else float('nan')):.3f}   "
              f"clip {(f_['clip']['mean'] if f_['clip'] else float('nan')):.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
