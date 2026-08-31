#!/usr/bin/env python3
"""
Task 45 Stage 1b -- the two figures the task names.

  1. `registration_index.png` -- the median off-diagonal R² under `four_fit_one`, plotted
     against step, one trajectory per arm. The task calls this the money figure.
  2. `tearing.png` -- the central diagnostic: Procrustes disparity against the true
     coordinates, GLOBAL against PER-REGION. Global rising while per-region stays low is
     the model tearing a correct global map into local charts.

Every caption carries the S0 provenance tuple, per the housekeeping rule.

  python3 scripts/task45_plots.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs" / "aug29"
PLOTS = RUNS / "plots"
PLOTS.mkdir(parents=True, exist_ok=True)

PI = ["t45pi_transformer_seed0", "t45pi_transformer_seed1", "t45pi_transformer_seed2"]
SC = "t45sc_transformer_seed0"
BASE = [-9.837, -9.568, -10.541]           # §35b, four_fit_one linear aligned
CAP = ("site=embed_table; fold_design=four_fit_one; reader=linear; target=ecef_abs; "
       "alignment=align_from_fit; split_rng=0; region_file=t43_region.npz@da1ccf45741825eb; "
       "checkpoint=<arm>/emb/emb_XXXXXX.npy; seeds 0-2")


def load(run):
    return json.loads((RUNS / f"t45_traj_{run}.json").read_text())["steps"]


def xs(d):
    return sorted(int(k) for k in d)


def main() -> int:
    P = {r: load(r) for r in PI}
    S = load(SC)
    steps = xs(S)
    x = [max(s, 100) for s in steps]          # log axis: step 0 drawn at 100

    # ---------------- figure 1: the registration index ----------------
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    m = np.array([[P[r][str(s)]["registration_index"] for s in steps] for r in PI])
    ax.fill_between(x, m.min(0), m.max(0), color="#1f77b4", alpha=0.18, lw=0)
    ax.plot(x, m.mean(0), "-o", color="#1f77b4", ms=4,
            label="prior_injected (3 seeds, band = range)")
    ax.plot(x, [S[str(s)]["registration_index"] for s in steps], "-s", color="#d62728",
            ms=4, label="shuffled_coords (control, 1 seed)")
    ax.axhline(np.mean(BASE), color="#555", ls="--", lw=1.2,
               label=f"§33 baseline at 60k ({np.mean(BASE):+.2f})")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xscale("log")
    ax.set_xticks([100, 250, 500, 1000, 2000, 5000, 10000, 20000, 40000, 60000])
    ax.set_xticklabels(["0", "250", "500", "1k", "2k", "5k", "10k", "20k", "40k", "60k"])
    ax.set_xlabel("training step")
    ax.set_ylabel("registration index\n(median off-diagonal R², four_fit_one)")
    ax.set_title("A correct global frame decays through zero at ~11.5% of training;\n"
                 "a spectrum-matched shuffled frame never has one to lose", fontsize=10)
    ax.legend(fontsize=8, loc="center left", framealpha=0.95)
    ax.grid(alpha=0.25)
    fig.text(0.005, 0.005,
             "(site=embed_table; fold_design=four_fit_one; reader=linear; "
             "target=ecef_abs; alignment=align_from_fit;\n"
             " split_rng=0; region_file=t43_region.npz@da1ccf45741825eb; "
             "checkpoint=<arm>/emb/emb_XXXXXX.npy; seeds 0-2)",
             fontsize=5.6, color="#666", va="bottom")
    fig.tight_layout(rect=(0, 0.075, 1, 1))
    fig.savefig(PLOTS / "registration_index.png", dpi=180)
    print(f"wrote {PLOTS/'registration_index.png'}")

    # ---------------- figure 2: the tearing diagnostic ----------------
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4), sharey=True)
    for ax, (name, D, col) in zip(axes, [
            ("prior_injected (mean of 3 seeds)", P, "#1f77b4"),
            ("shuffled_coords (control)", {SC: S}, "#d62728")]):
        g = np.array([[D[r][str(s)]["procrustes_global"] for s in steps] for r in D])
        p = np.array([[D[r][str(s)]["procrustes_per_region_median"] for s in steps]
                      for r in D])
        ax.plot(x, g.mean(0), "-o", color=col, ms=4, label="global")
        ax.plot(x, p.mean(0), "--s", color=col, ms=4, alpha=0.65, label="per region")
        ax.set_xscale("log")
        ax.set_xticks([100, 1000, 10000, 60000])
        ax.set_xticklabels(["0", "1k", "10k", "60k"])
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("training step")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Procrustes disparity vs true coordinates\n(0 = perfect, 1 = unrelated)")
    fig.suptitle("The central diagnostic: the injected map is torn, not erased —\n"
                 "global agreement collapses while per-region agreement settles where "
                 "the control settles too", fontsize=10, y=0.99)
    fig.text(0.005, 0.005,
             "(site=embed_table; Procrustes compares two configurations directly - no "
             "probe fitted, no label supplied to anything;\n"
             " checkpoint=<arm>/emb/emb_XXXXXX.npy; seeds 0-2)",
             fontsize=5.6, color="#666", va="bottom")
    fig.tight_layout(rect=(0, 0.075, 1, 0.93))
    fig.savefig(PLOTS / "tearing.png", dpi=180)
    print(f"wrote {PLOTS/'tearing.png'}")

    # ------------- figure 3: origin against orientation -------------
    # (a) is the raw transfer; (b) is the same cells after the eval region's mean error is
    # granted. (b) therefore isolates ORIENTATION agreement and the gap (a)-(b) is what the
    # ORIGIN disagreement costs. Splitting the decay this way is the whole point of the
    # decomposition: it says which half of the map was torn.
    FULL = ROOT / "runs" / "aug29"
    def full(run, step):
        q = FULL / f"t45_full_{run}_{step}.json"
        if not q.exists():
            q = FULL / f"t45_final_{run}.json"
        return json.loads(q.read_text())["steps"][str(step)]["results"][
            "four_fit_one|linear|ecef_abs|align_from_fit"]
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    a = np.array([[full(r, s)["off_median"] for s in steps] for r in PI])
    b = np.array([[full(r, s)["off_median_offset_granted"] for s in steps] for r in PI])
    sb = np.array([full(SC, s)["off_median_offset_granted"] for s in steps])
    ax.fill_between(x, a.mean(0), b.mean(0), color="#ff7f0e", alpha=0.22, lw=0,
                    label="cost of ORIGIN disagreement, (b) − (a)")
    ax.plot(x, b.mean(0), "-o", color="#2ca02c", ms=4,
            label="prior: (b) offset granted — ORIENTATION only")
    ax.plot(x, a.mean(0), "-o", color="#1f77b4", ms=4, label="prior: (a) raw")
    ax.plot(x, sb, "--s", color="#d62728", ms=4, alpha=0.8,
            label="shuffled: (b) offset granted")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xscale("log")
    ax.set_xticks([100, 250, 500, 1000, 2000, 5000, 10000, 20000, 40000, 60000])
    ax.set_xticklabels(["0", "250", "500", "1k", "2k", "5k", "10k", "20k", "40k", "60k"])
    ax.set_xlabel("training step")
    ax.set_ylabel("R², four_fit_one off-diagonal (linear)")
    ax.set_title("What got torn: the origins, mostly.\n"
                 "Orientation agreement decays slowly and never crosses zero; "
                 "origin disagreement does the rest", fontsize=10)
    ax.legend(fontsize=8, loc="lower left", framealpha=0.95)
    ax.grid(alpha=0.25)
    fig.text(0.005, 0.005,
             "(site=embed_table; fold_design=four_fit_one; reader=linear; target=ecef_abs; "
             "alignment=align_from_fit; split_rng=0;\n"
             " region_file=t43_region.npz@da1ccf45741825eb; seeds 0-2. (b) uses eval "
             "labels and is a decomposition diagnostic, never a headline.)",
             fontsize=5.6, color="#666", va="bottom")
    fig.tight_layout(rect=(0, 0.085, 1, 1))
    fig.savefig(PLOTS / "origin_vs_orientation.png", dpi=180)
    print(f"wrote {PLOTS/'origin_vs_orientation.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
