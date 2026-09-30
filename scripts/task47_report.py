#!/usr/bin/env python3
"""
Task 47 -- assemble every artifact into the write-up tables. Reads artifacts ONLY:
manifests, history, and the measurement JSONs. Any cell whose manifest is not OK at
60,000 steps, or whose log shows the CPU fallback, is reported as absent rather than
quietly filled in from a partial run.

Emits markdown on stdout, and a machine-readable roll-up alongside.

    python3 scripts/task47_report.py --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
RUNS, OUT = ROOT / "runs", ROOT / "runs" / "aug31"

# cell -> (label, rank, f, d_embed, axis)
CELLS = {
    "a1": ("A1", 1, "0.90", 64, "rank"), "a2": ("A2", 2, "0.90", 64, "rank"),
    "b1": ("B1", 3, "0.30", 64, "dose"), "b2": ("B2", 3, "0.60", 64, "dose"),
    "c1": ("C1", 3, "0.90", 11, "capacity"), "c2": ("C2", 3, "0.90", 24, "capacity"),
    "c3": ("C3", 0, None, 8, "capacity"),
}
# The reused rank-3 / f=0.900 / 61-free cell is Task 46 Arm 1 itself.
REUSED = {0: "t46sp_transformer_seed0", 1: "t46sp_transformer_seed1",
          2: "t46sp_transformer_seed2"}
BASELINE_ACC, BASELINE_SD = 0.8243, 0.0033        # §33 baseline, 3 seeds
PINNED_SEED_SD = 0.0183                           # §42 Arm 1 seed sd


def ok(run: str) -> bool:
    m = RUNS / run / "manifest.json"
    if not m.exists():
        return False
    d = json.loads(m.read_text())
    return (d.get("verdict") == "OK" and d.get("last_step") == 60000
            and d.get("pin_assertions_pass", True))


def steps_to_loss(hist, thresh=0.10):
    for r in hist:
        if r.get("train_loss") is not None and r["train_loss"] < thresh:
            return int(r["step"])
    return None


def cell_row(cell, seed):
    label, rank, f, de, axis = CELLS[cell]
    run = f"t47{cell}_transformer_seed{seed}"
    row = {"cell": label, "run": run, "seed": seed, "rank": rank, "f_init": f,
           "d_embed": de, "d_free": de - rank, "axis": axis, "present": ok(run)}
    if not row["present"]:
        return row
    m = json.loads((RUNS / run / "manifest.json").read_text())
    hist = json.loads((RUNS / run / "history.json").read_text())
    summ = RUNS / run / "summary.json"
    row.update({
        "stall": m.get("gen_stall_fraction"),
        "pin_resid_max": m.get("pin_frame_residual_max"),
        "pin_n_assertions": m.get("pin_n_assertions"),
        "weight_mass": m.get("pin_input_weight_mass_final"),
        "weight_mass_null": m.get("pin_input_weight_mass_null"),
        "steps_to_loss_0.10": steps_to_loss(hist),
        "final_loss": hist[-1]["train_loss"] if hist else None,
        "elapsed_h": round(hist[-1]["elapsed_s"] / 3600, 2) if hist else None,
        "frac_rows_moved_50pct": hist[-1].get("frac_rows_norm_moved_50pct") if hist else None,
    })
    if summ.exists():
        s = json.loads(summ.read_text())
        row["summary"] = s
    return row


def load(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def fmt(v, spec=".4f", dash="—"):
    return dash if v is None or (isinstance(v, float) and v != v) else format(v, spec)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--out", default=str(OUT / "t47_report.json"))
    a = p.parse_args(argv)

    rows = {c: [cell_row(c, s) for s in a.seeds] for c in CELLS}
    present = {c: [r for r in v if r["present"]] for c, v in rows.items()}

    print("### Task 47 roll-up — cells complete\n")
    print("| cell | rank | f | d_embed | d_free | seeds | stall | pin resid max | "
          "steps→loss<0.10 | weight mass on span(R_r) | null |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for c, (label, rank, f, de, axis) in CELLS.items():
        v = present[c]
        if not v:
            print(f"| **{label}** | {rank or '—'} | {f or '—'} | {de} | {de-rank} | "
                  f"**0** | — | — | — | — | — |")
            continue
        st = np.mean([r["stall"] for r in v if r["stall"] is not None])
        pr = max([r["pin_resid_max"] for r in v if r["pin_resid_max"] is not None],
                 default=None)
        s2 = [r["steps_to_loss_0.10"] for r in v if r["steps_to_loss_0.10"]]
        wm = [r["weight_mass"] for r in v if r["weight_mass"] is not None]
        print(f"| **{label}** | {rank or '—'} | {f or '—'} | {de} | {de-rank} | "
              f"{len(v)} | {st:.1%} | {fmt(pr, '.2e')} | "
              f"{'/'.join(str(x) for x in s2) or '—'} | "
              f"{('%.1f%%' % (100*np.mean(wm))) if wm else '—'} | "
              f"{('%.2f%%' % (100*v[0]['weight_mass_null'])) if v[0].get('weight_mass_null') else '—'} |")

    # ---- accuracy, against the two reference points -------------------------
    abl = load(OUT / "t47_ablation.json") or {"arms": {}}
    print("\n### Accuracy and usage (seenwin, adversarial triples; "
          "trained-on = own corpus, evaluated-on = t46sp frozen exam)\n")
    print("| cell | seeds | accuracy | vs baseline 0.8243 | ablation drop | control | "
          "ratio | energy in span(R_r) @60k |")
    print("|---|---|---|---|---|---|---|---|")
    for c, (label, rank, f, de, axis) in CELLS.items():
        v = present[c]
        accs, drops, ctrls, engs = [], [], [], []
        for r in v:
            ar = abl["arms"].get(r["run"])
            if ar:
                accs.append(ar["baseline_accuracy"]["seenwin"])
                drops.append(ar["pinned_drop"]["seenwin"])
                ctrls.append(ar["control_drop_mean"]["seenwin"])
                engs.append(ar["energy_in_R"])
        if not accs:
            print(f"| **{label}** | {len(v)} | — | — | — | — | — | — |")
            continue
        am, asd = float(np.mean(accs)), (float(np.std(accs, ddof=1)) if len(accs) > 1 else float("nan"))
        dm, cm = float(np.mean(drops)), float(np.mean(ctrls))
        print(f"| **{label}** | {len(accs)} | {am:.4f}"
              f"{(' ± %.4f' % asd) if asd == asd else ''} | "
              f"{am-BASELINE_ACC:+.4f} ({abs(am-BASELINE_ACC)/PINNED_SEED_SD:.2f}× pinned seed sd) | "
              f"{dm:+.4f} | {cm:+.4f} | {dm/cm:.1f}× | {np.mean(engs):.4f} |")

    # ---- dilution -----------------------------------------------------------
    print("\n### Q-DOSE — dilution trajectory\n")
    print("| cell | f_init | energy in span(R) @0 | @60k | absolute (pinned, constant) | "
          "complement ‖·‖_F growth |")
    print("|---|---|---|---|---|---|")
    for s in a.seeds:
        dj = load(OUT / f"t47_dilution_seed{s}.json")
        if not dj:
            continue
        for run, r in dj["runs"].items():
            if not r["rank"]:
                continue
            st = {int(k): v for k, v in r["steps"].items()}
            k0, k1 = min(st), max(st)
            print(f"| {run} | {r['f_init']} | {st[k0]['energy_frac_in_R']:.4f} | "
                  f"{st[k1]['energy_frac_in_R']:.4f} | {st[k1]['energy_abs_in_R']:.4f} | "
                  f"×{st[k1]['complement_fro']/st[k0]['complement_fro']:.2f} |")

    dest = Path(a.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps({"task": "t47_report", "cells": rows,
                                "baseline_accuracy": BASELINE_ACC,
                                "baseline_sd": BASELINE_SD,
                                "pinned_seed_sd": PINNED_SEED_SD}, indent=2,
                               default=float))
    print(f"\nwrote {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
