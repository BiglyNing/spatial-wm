#!/usr/bin/env python3
"""
Task 54 Block B -- aggregation and the b3 verdict.

b1 asks whether ONE shared h(lat, lon) -> v can serve many locations at once; b2 asks
whether it survives a region it never saw. They are different questions and the verdict
in the brief's b3 turns on which of them fires.

Every cell is reported against the SAME evaluation's `self_row` control -- the target
city's own trained row, i.e. the model's own error on exactly those pairs. A raw encoder
MSE is unreadable without it, because the difficulty of a fold varies with its geography.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import t53_common as C                                                  # noqa: E402
import t54_common as T                                                  # noqa: E402

B = T.OUT / "t54_b"
ORDER = ["transformer_seed0", "transformer_seed1", "transformer_seed2", "L60_seed0",
         "pairmlp_seed0", "untrained", "pinned_seed0"]
CELLS = ["train_cities_train_windows", "held_cities_train_windows", "held_windows"]


def rows(sub, mode):
    """Only the rows from the LONGEST training run for this (subject, mode).

    The file is append-only and resumable, so a short smoke run and the real run both land
    in it; averaging across them mixes a 250-step encoder with an 8,000-step one and
    reports the mean as if it were a result. Caught on `transformer_seed0`, whose b1 cell
    read 7.25x self_row pooled and 0.78x on the real run alone."""
    p = B / sub / f"_rows_{mode}.jsonl"
    if not p.exists():
        return []
    rs = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    if not rs:
        return []
    smax = max(r.get("steps", 0) for r in rs)
    return [r for r in rs if r.get("steps", 0) == smax]


def main():
    subs = [p.name for p in sorted(B.iterdir()) if p.is_dir()] if B.exists() else []
    subs = [s for s in ORDER if s in subs] + [s for s in subs if s not in ORDER]
    out = {"schema": "t54.B.v1", "subjects": {}}
    for s in subs:
        o = {}
        for mode in ("b1", "b2"):
            rs = rows(s, mode)
            if not rs:
                continue
            cells = {}
            for c in CELLS:
                enc = [r["eval"][c]["enc"]["mse"] for r in rs if c in r["eval"] and "enc" in r["eval"][c]]
                slf = [r["eval"][c]["self_row"]["mse"] for r in rs
                       if c in r["eval"] and "self_row" in r["eval"][c]]
                rnd = [r["eval"][c]["null_random"]["mse"] for r in rs
                       if c in r["eval"] and "null_random" in r["eval"][c]]
                if not enc:
                    continue
                cells[c] = {"enc_mse": float(np.mean(enc)), "self_row_mse": float(np.mean(slf)),
                            "null_random_mse": float(np.mean(rnd)) if rnd else None,
                            "enc_over_self": float(np.mean(enc) / np.mean(slf)) if slf and np.mean(slf) > 0 else None,
                            "enc_over_null": float(np.mean(enc) / np.mean(rnd)) if rnd and np.mean(rnd) > 0 else None,
                            "n_folds": len(enc)}
            o[mode] = {"cells": cells, "n_folds": len(rs),
                       "folds": [{"fold": r.get("fold"), "name": r.get("fold_name"),
                                  "enc": r["eval"]["held_cities_train_windows"]["enc"]["mse"],
                                  "self_row": r["eval"]["held_cities_train_windows"]["self_row"]["mse"]}
                                 for r in rs if "held_cities_train_windows" in r["eval"]],
                       "n_params": rs[0].get("n_params"), "steps": rs[0].get("steps"),
                       "in_dist_frac": float(np.mean([r["ood"]["in_dist_frac"] for r in rs]))}
        if o:
            out["subjects"][s] = o
    C.atomic_json(T.OUT / "t54_B.json", out)

    print("\n=== b1  ONE encoder for the globe (within-region generalisation) ===")
    print("    MSE; `x self` = encoder as a multiple of the target's OWN trained row on the same pairs")
    h = (f"{'subject':20s}{'train_cities':>13s}{'x self':>8s}{'held_cities':>13s}{'x self':>8s}"
         f"{'held_windows':>14s}{'x self':>8s}")
    print(h); print("-" * len(h))
    for s, o in out["subjects"].items():
        if "b1" not in o:
            continue
        c = o["b1"]["cells"]
        def f(k):
            v = c.get(k)
            return (v["enc_mse"], v["enc_over_self"]) if v else (float("nan"),) * 2
        a1, r1 = f("train_cities_train_windows"); a2, r2 = f("held_cities_train_windows")
        a3, r3 = f("held_windows")
        print(f"{s:20s}{a1:13.4f}{r1:8.2f}{a2:13.4f}{r2:8.2f}{a3:14.4f}{r3:8.2f}")

    print("\n=== b2  LEAVE-ONE-REGION-OUT (the test the probes failed, run backwards) ===")
    h = (f"{'subject':20s}{'folds':>6s}{'train_reg':>11s}{'x self':>8s}{'HELD REGION':>13s}"
         f"{'x self':>8s}{'x null':>8s}")
    print(h); print("-" * len(h))
    for s, o in out["subjects"].items():
        if "b2" not in o:
            continue
        c = o["b2"]["cells"]
        tr = c.get("train_cities_train_windows"); hc = c.get("held_cities_train_windows")
        if not (tr and hc):
            continue
        print(f"{s:20s}{o['b2']['n_folds']:>6d}{tr['enc_mse']:11.4f}{tr['enc_over_self']:8.2f}"
              f"{hc['enc_mse']:13.4f}{hc['enc_over_self']:8.1f}"
              f"{(hc['enc_over_null'] if hc['enc_over_null'] else float('nan')):8.2f}")

    print("\n=== b3 VERDICT ===")
    for s, o in out["subjects"].items():
        if "b1" not in o or "b2" not in o:
            continue
        b1 = o["b1"]["cells"].get("held_cities_train_windows")
        b2 = o["b2"]["cells"].get("held_cities_train_windows")
        if not (b1 and b2):
            continue
        # A subject whose OWN rows are no better than a random vector has no distance
        # function to encode, so its ratios are not evidence either way. `untrained`
        # scores ~1.0 on every cell for that reason and must not be read as "b2 succeeds".
        live = (b2.get("null_random_mse") and b1.get("null_random_mse")
                and b1["self_row_mse"] < 0.5 * b1["null_random_mse"])
        if not live:
            print(f"{s:20s} self_row {b1['self_row_mse']:.3f} vs null "
                  f"{(b1.get('null_random_mse') or float('nan')):.3f} -> NO DISTANCE "
                  f"FUNCTION TO ENCODE; verdict not defined")
            continue
        ok1 = b1["enc_over_self"] is not None and b1["enc_over_self"] < 4
        ok2 = b2["enc_over_self"] is not None and b2["enc_over_self"] < 4
        v = ("b1 succeeds + b2 succeeds" if ok1 and ok2 else
             "b1 SUCCEEDS + b2 FAILS" if ok1 else
             "b1 fails + b2 fails")
        print(f"{s:20s} b1 x_self {b1['enc_over_self']:6.2f}   b2 x_self {b2['enc_over_self']:7.1f}   -> {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
