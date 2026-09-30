#!/usr/bin/env python3
"""
Task 61 -- the Block B scatter.  The brief asks for "scatter and fitted slope, not
anecdotes", so the raw (predicted, observed) pairs are plotted, not just the slope.

Reads `runs/sep14/t61_blockB_points.npz` (written by `t61_blockB.py --dump-points`).

    python3 scripts/t61_figs.py
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                         # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import t61_common as T61                                                # noqa: E402

PANELS = [("real_city", "POSITIVE CONTROL\nreal city substituted at the source slot"),
          ("realdir_L1", "EMPIRICAL relocation direction\ninjected at L1, source slot"),
          ("mreg_L1", "probe direction, data-matched\n(h ~ M y) at L1"),
          ("pinv_L1", "THE L1 PROBE DIRECTION\n(min-norm inverse of the probe)"),
          ("rand_L1", "CONTROL: random direction\nof matched norm at L1"),
          ("pinv_L4", "CONTROL: the L4 probe direction\ninjected at L4")]


def main() -> int:
    z = np.load(T61.OUT / "t61_blockB_points.npz")
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), sharex=True, sharey=False)
    for ax, (arm, title) in zip(axes.ravel(), PANELS):
        if f"{arm}__obs" not in z:
            ax.set_visible(False)
            continue
        o, p = z[f"{arm}__obs"].astype(float), z[f"{arm}__pred"].astype(float)
        A = np.vstack([p, np.ones_like(p)]).T
        c, *_ = np.linalg.lstsq(A, o, rcond=None)
        r2 = 1 - ((o - A @ c) ** 2).sum() / ((o - o.mean()) ** 2).sum()
        ax.scatter(p, o, s=1.5, alpha=0.10, color="#2b5d8a", linewidths=0)
        xs = np.linspace(p.min(), p.max(), 50)
        ax.plot(xs, xs, color="0.55", lw=1.1, ls="--", label="a genuine relocation (1.000)")
        ax.plot(xs, c[0] * xs + c[1], color="crimson", lw=1.6,
                label=f"fitted {c[0]:+.3f}  (R² {r2:.3f})")
        ax.axhline(0, color="0.8", lw=0.6); ax.axvline(0, color="0.8", lw=0.6)
        # Every panel is drawn on the scale of the relocation it SHOULD have produced
        # (the dashed identity line sets the y-range), so a flat red line on an apparently
        # empty panel is the result, not a missing scatter.  The observed spread is
        # annotated so the reader can see how small it actually is.
        ax.set_title(title, fontsize=9.5)
        ax.text(0.98, 0.04, f"observed sd {o.std():.4f}\npredicted sd {p.std():.3f}",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5,
                color="0.25", bbox=dict(fc="white", ec="0.8", lw=0.5, pad=2.5))
        ax.legend(fontsize=7.5, loc="upper left", framealpha=0.9)
        ax.set_xlabel("predicted Δ log distance  (geometry of the relocation)",
                      fontsize=8)
        ax.set_ylabel("observed Δ log d̂  (the model)", fontsize=8)
        ax.tick_params(labelsize=7.5)
    fig.suptitle("Task 61 Block B · does the model's computation CONSUME the L1 probe "
                 "direction?  Source displaced ±100/250/500/1,000 km, east and north; "
                 "model seed 0, 300 held-out windows.\n"
                 "Every panel is drawn on the scale of the relocation it SHOULD have "
                 "produced (dashed), so a flat red line on an apparently empty panel is "
                 "the result and not a missing scatter — see the annotated observed sd.",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    dest = T61.OUT / "t61_blockB_scatter.png"
    fig.savefig(dest, dpi=150)
    plt.close(fig)
    print(f"wrote {dest}")

    # second figure: slope against displacement magnitude, the linearity/symmetry check
    rep = json.loads((T61.OUT / "t61_report.json").read_text())
    lin = rep.get("blockB", {}).get("linearity_in_magnitude", {})
    if lin:
        fig, ax = plt.subplots(figsize=(7.5, 4.6))
        for arm, col in (("real_city", "#1b7837"), ("realdir_L1", "#2b5d8a"),
                         ("mreg_L1", "#d95f02"), ("pinv_L1", "crimson")):
            if arm not in lin:
                continue
            ms = sorted(float(k) for k in lin[arm] if lin[arm][k])
            ys = [lin[arm][str(m)]["mean"] for m in ms]
            es = [lin[arm][str(m)]["sd"] for m in ms]
            ax.errorbar(ms, ys, yerr=es, marker="o", ms=4, lw=1.4, capsize=3,
                        color=col, label=arm)
        ax.axhline(1.0, color="0.55", ls="--", lw=1.0)
        ax.axhline(0.0, color="0.8", lw=0.8)
        ax.set_xlabel("displacement (km; negative = west/south)")
        ax.set_ylabel("fitted slope, observed on predicted")
        ax.set_title("Block B · slope against displacement magnitude and sign\n"
                     "(3-seed mean ± seed sd; dashed = a genuine relocation)",
                     fontsize=10)
        ax.legend(fontsize=8)
        fig.tight_layout()
        d2 = T61.OUT / "t61_blockB_magnitude.png"
        fig.savefig(d2, dpi=150)
        plt.close(fig)
        print(f"wrote {d2}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
