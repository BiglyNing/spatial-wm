#!/usr/bin/env python3
"""
The two figures §20 refers to: the gate surface, and the cap arms against realized cap.

Task 16 asks for everything plotted against the *realized cap in km* rather than against
(c, f, alpha), because those three knobs are confounded -- min at alpha=4 and max at
alpha=3 can land on the same cap, and only the cap is comparable across arms.
"""
from __future__ import annotations
import glob, json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"runs"/"aug19"
PLOTS = OUT/"plots"; PLOTS.mkdir(parents=True, exist_ok=True)


def gate_figure():
    cells = {}
    for f in ("t10_cells.json", "t10x_cells.json", "t10b_cells.json"):
        for t, v in json.load(open(OUT/f)).items():
            n, r = t.split("_")[-2:]
            if not (n.startswith("n") and r.startswith("r")):
                continue          # the validation arm carries no fixed (n, radius)
            cells[(int(n[1:]), float(r[1:]))] = v
    corpus = json.load(open(OUT/"val_both.json"))["val_wd"]["water_share"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for r, c in zip((1500., 3000., 6000.), ("C0", "C1", "C2")):
        ns = sorted(n for (n, rr) in cells if rr == r)
        ax[0].plot(ns, [cells[(n, r)]["water_share"]*100 for n in ns], "o-",
                   color=c, label=f"radius {int(r)} km")
        ax[1].plot(ns, [cells[(n, r)]["acceptance_of_nonempty"]*100 for n in ns], "o-",
                   color=c, label=f"radius {int(r)} km")
    ax[0].axhline(50, ls="--", c="crimson", lw=1)
    ax[0].text(9, 51, "gate threshold, 50%", color="crimson", fontsize=8)
    ax[0].axhline(corpus*100, ls=":", c="k", lw=1)
    ax[0].text(200, corpus*100+1.2, f"corpus regime, {corpus*100:.1f}%", fontsize=8)
    ax[0].axvline(20, c="grey", lw=1, alpha=.6)
    ax[0].text(20.5, 5, "pipeline n_min", fontsize=8, color="grey", rotation=90)
    ax[0].set_xscale("log"); ax[1].set_xscale("log")
    ax[0].set_xlabel("subset size n (log)"); ax[1].set_xlabel("subset size n (log)")
    ax[0].set_ylabel("water-attributable share of disconnection (%)")
    ax[1].set_ylabel("acceptance, non-empty windows (%)")
    ax[0].set_title("Task 10 gate: 50% is reached only below the legal minimum")
    ax[1].set_title("Acceptance collapses as n rises")
    for a in ax:
        a.legend(fontsize=8); a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(PLOTS/"gate_water_share.png", dpi=140)
    print("wrote", PLOTS/"gate_water_share.png")


def cap_figure():
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), sharex=False)
    for j, (tag, lab) in enumerate((("t16_n50", "n∈[20,50], r∈[1500,6000]"),
                                    ("t16_n250", "n=250, r=3000"))):
        fs = sorted(glob.glob(str(OUT/"caplocal"/f"{tag}_w*.npz")))
        if not fs:
            continue
        z0 = np.load(fs[0], allow_pickle=True)
        names = [str(x) for x in z0["names"]]
        S = lambda k: np.sum([np.load(f, allow_pickle=True)[k] for f in fs], axis=0)
        att = S("attempts")
        cap = S("cap_sum")/np.maximum(att, 1)
        acc = S("accept")/np.maximum(att, 1)
        for f, m, c in (("max", "o", "C3"), ("geo", "s", "C0"),
                        ("arith", "^", "C2"), ("min", "v", "C1")):
            i = [q for q, n in enumerate(names) if f"_{f}_a" in n]
            o = np.argsort(cap[i]); i = np.asarray(i)[o]
            ax[j].plot(cap[i], acc[i]*100, m, ls="-", ms=4, alpha=.75, color=c,
                       label=f"per-edge, f={f}")
        for stat, c in (("median", "k"), ("p75", "dimgrey"), ("p90", "silver")):
            i = [q for q, n in enumerate(names) if n.startswith(stat + "_a")]
            o = np.argsort(cap[i]); i = np.asarray(i)[o]
            ax[j].plot(cap[i], acc[i]*100, "D--", ms=5, color=c, label=f"subset {stat}")
        cur = names.index("median_a3")
        ax[j].plot(cap[cur], acc[cur]*100, "*", ms=18, color="crimson", zorder=5,
                   label="current arm (median×3)")
        ax[j].set_xscale("log")
        ax[j].set_xlabel("realized cap (km, log)")
        ax[j].set_ylabel("acceptance (%)")
        ax[j].set_title(lab)
        ax[j].grid(alpha=.3); ax[j].legend(fontsize=7, ncol=2)
    fig.suptitle("Task 16: per-edge caps against realized cap — no arm selected", y=1.0)
    fig.tight_layout(); fig.savefig(PLOTS/"cap_local_arms.png", dpi=140)
    print("wrote", PLOTS/"cap_local_arms.png")





def capmode_figure():
    """
    Water-attributable share against realized cap, one series per cap definition.

    The subset-median alpha sweep is the null curve: raising alpha admits more edges,
    removes sparsity-driven disconnection, and lifts the water share for free. A per-edge
    definition is only interesting where it sits above that curve.
    """
    rows = json.load(open(OUT/"capmode_cells.json"))
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.4))
    style = {"median α=3": ("o", "C0"), "median α-sweep": (".", "C0"),
             "local c4 max": ("s", "C2"), "winlocal c4 max": ("^", "C3")}
    for mode, (m, c) in style.items():
        sel = [r for r in rows if r["mode"] == mode]
        if not sel:
            continue
        ax[0].scatter([r["cap"] for r in sel], [r["water"]*100 for r in sel],
                      marker=m, s=34, alpha=.8, color=c, label=mode)
        ax[1].scatter([r["cap"] for r in sel], [r["maxhop"] for r in sel],
                      marker=m, s=34, alpha=.8, color=c, label=mode)
    ax[0].axhline(50, ls="--", c="crimson", lw=1)
    ax[0].text(60, 51.5, "gate threshold, 50%", color="crimson", fontsize=8)
    ax[0].set_ylabel("water-attributable share of disconnection (%)")
    ax[1].set_ylabel("longest admitted hop (km)")
    ax[1].axhline(1000, ls=":", c="grey", lw=1)
    ax[1].text(60, 1060, "1,000 km — beyond this a 'hop' is not travel", fontsize=8,
               color="grey")
    for a in ax:
        a.set_xscale("log"); a.set_xlabel("realized cap (km, log)")
        a.grid(alpha=.3); a.legend(fontsize=8)
    ax[0].set_title("Does the cap definition matter, or only the cap size?")
    ax[1].set_title("What the larger caps cost in hop length")
    fig.tight_layout(); fig.savefig(PLOTS/"capmode_water_share.png", dpi=140)
    print("wrote", PLOTS/"capmode_water_share.png")


if __name__ == "__main__":
    import sys
    if "--capmode" in sys.argv:
        capmode_figure()
    else:
        gate_figure(); cap_figure()
