#!/usr/bin/env python3
"""
The key diagnostic figure: acceptance against window radius under both water rules,
with W = inf as the reference.

  python3 scripts/plot_water_rule.py

Left panel is the acceptance rate the generator actually achieves. Right panel is the
mean share of the subset the source can reach, measured over *all* attempts including
rejected ones -- the underlying quantity, before the 50% reach threshold turns it into
a yes/no. The right panel is the one that shows the mechanism: reachability falls with
radius in all three conditions, so the decay is the k-NN graph running out of stepping
stones, not the water rule.

Reads runs/water_rule_compare/compare.json (scripts/compare_water_rule.py).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"

# Categorical slots 1-3 of the reference palette, in fixed order. Assigned to
# conditions by identity, not by rank, so adding a condition never repaints these.
# The last element is the vertical offset of the end label, in points: sum and max
# run within half a point of each other, so their labels are staggered rather than
# stacked on top of one another.
SERIES = [
    ("sum", "cumulative (sum)", "#2a78d6", -10),
    ("max", "longest crossing (max)", "#eb6834", 10),
    ("none", "no water (W = inf)", "#1baf7a", 0),
]
INK = "#0b0b0b"
INK_2 = "#52514e"
SURFACE = "#fcfcfb"
GRID = "#dcdbd6"


def main() -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    src = RUNS / "water_rule_compare" / "compare.json"
    if not src.exists():
        raise SystemExit(f"{src} missing -- run scripts/compare_water_rule.py first")
    rep = json.loads(src.read_text())
    R = rep["rules"]

    bands = R["sum"]["acceptance_by_radius"]
    x = np.array([(b["lo"] + b["hi"]) / 2 for b in bands])

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), facecolor=SURFACE)
    panels = [
        (axes[0], "acceptance", "Accepted share of attempts"),
        (axes[1], "mean_reach_frac", "Mean share of subset reachable"),
    ]
    for ax, key, ylabel in panels:
        ax.set_facecolor(SURFACE)
        for rule, label, color, dy in SERIES:
            y = np.array([b[key] for b in R[rule]["acceptance_by_radius"]])
            ax.plot(x, y, color=color, lw=2.0, marker="o", ms=6,
                    markeredgecolor=SURFACE, markeredgewidth=1.5, label=label,
                    clip_on=False, zorder=3)
            ax.annotate(f"{y[-1]:.1%}", xy=(x[-1], y[-1]), xytext=(9, dy),
                        textcoords="offset points", color=INK_2, fontsize=9,
                        va="center")
        ax.set_xscale("log")
        ax.minorticks_off()          # log minor labels collide with the band labels
        ax.set_xticks(x)
        ax.set_xticklabels([f"{b['lo']:,.0f}\n{b['hi']:,.0f}" for b in bands],
                           fontsize=8.5, color=INK_2)
        ax.set_xlabel("window radius band (km)", fontsize=10, color=INK_2, labelpad=6)
        ax.set_ylabel(ylabel, fontsize=10, color=INK_2)
        ax.set_ylim(0, max(0.4, ax.get_ylim()[1]))
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.tick_params(colors=INK_2, length=0)
        ax.margins(x=0.12)

    axes[0].set_title("Acceptance falls with window radius under every water rule",
                      fontsize=11.5, color=INK, loc="left", pad=10)
    axes[1].set_title("...because reachability does, water or not",
                      fontsize=11.5, color=INK, loc="left", pad=10)
    axes[0].legend(frameon=False, fontsize=9.5, labelcolor=INK_2, loc="lower left")

    n = rep["attempts"]
    fig.text(0.005, 0.01,
             f"{n:,} paired attempts; identical draws under all three conditions. "
             f"corpus parameters as main2k.",
             fontsize=8.5, color=INK_2)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    out = RUNS / "water_rule_compare" / "acceptance_vs_radius.png"
    fig.savefig(out, dpi=170, facecolor=SURFACE)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
