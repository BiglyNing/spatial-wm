#!/usr/bin/env python3
"""
One table plus the decision plots for the cap sweep.

  python3 scripts/report_cap_sweep.py

Every metric is plotted against the *realized cap in km*, never against the
(percentile, alpha) label, because those two knobs are confounded: p90 at alpha=2 and
median at alpha=6 land within 200 km of each other. If the definitions lie on a common
curve in that coordinate, the adaptive shape carries no independent information.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
OUT = RUNS / "aug18" / "plots"

# categorical slots 1-6 of the reference palette, fixed order, by definition identity.
# A marker shape rides along with each so identity is never carried by colour alone.
DEFS = [("median", "median NN (subset)", "#2a78d6", "o"),
        ("p75", "p75 NN (subset)", "#eb6834", "s"),
        ("p90", "p90 NN (subset)", "#1baf7a", "^"),
        ("abs", "absolute km", "#eda100", "D"),
        ("winmed", "median NN, whole window", "#e87ba4", "v"),
        ("fixmed", "median NN, fixed 1,000 km band", "#008300", "P")]
INK, INK2, SURF, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#dcdbd6"


def load():
    h = json.loads((RUNS/"aug18"/"cap_sweep2_health.json").read_text())
    s = json.loads((RUNS/"aug18"/"cap_sweep2_stability.json").read_text())
    gp = RUNS/"cap_sweep_globality.json"
    g = json.loads(gp.read_text()) if gp.exists() else {"configs": {}}
    return h, s, g


def table(h, s, g) -> str:
    rows = sorted(h["configs"].items(), key=lambda kv: kv[1]["realized_cap_km_median"])
    L = ["| definition | knob | realized cap km (p5–p95) | accept | accept 3.8–6k km | masked | extent p50 | hop p95 | hop max | detour p50 | detour p95 | detour max | ≥1.3 | top-decile | 0–500 | 500–2k | 2k–5k | >5k |",
         "|---|" + "---|"*17]
    for k, c in rows:
        gg = g["configs"].get(k, {})
        emb = gg.get("embeddability", {}); gw = gg.get("gateways", {})
        knob = (f"cap={c['abs_cap_km']:.0f}" if c["stat"] == "abs"
                else f"α={c['alpha']:g}")
        cov = c["coverage"]
        L.append("| " + " | ".join([
            c["stat"], knob,
            f"{c['realized_cap_km_median']:.0f} ({c['realized_cap_km_p5']:.0f}–{c['realized_cap_km_p95']:.0f})",
            f"{c['acceptance']:.1%}", f"{c['acceptance_by_radius'][2]:.1%}",
            f"{c['masked_frac']:.1%}", f"{c['extent_median']:.0f}",
            f"{c['hop_p95']:.0f}", f"{c['hop_max']:.0f}",
            f"{c['detour_median']:.3f}", f"{c['detour_p95']:.3f}",
            f"{c['detour_max']:.1f}", f"{c['detour_ge13']:.1%}",
            f"{c['detour_top_decile_share']:.2f}",
            f"{cov['0-500']['labelled']:.1%}", f"{cov['500-2000']['labelled']:.1%}",
            f"{cov['2000-5000']['labelled']:.1%}", f"{cov['5000-40000']['labelled']:.2%}",
        ]) + " |")
    st = ["", "Cap stability — resamples of the *same* window centre:", "",
          "| statistic | level p50 km | within-window p95/p5 | within-window IQR/median |",
          "|---|---|---|---|"]
    for k, v in s["by_stat"].items():
        st.append(f"| {k} | {v['level_median_km']:.0f} | "
                  f"{v['within_window_p95_p5_ratio_median']:.2f} | "
                  f"{v['within_window_iqr_over_median_median']:.2f} |")

    return "\n".join(L + st)


def plots(h, s, g):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    OUT.mkdir(parents=True, exist_ok=True)
    C = h["configs"]

    def series(defn, key, getter):
        pts = [(c["realized_cap_km_median"], getter(k, c))
               for k, c in C.items() if c["stat"] == defn]
        pts = [p for p in pts if p[1] is not None and np.isfinite(p[1])]
        pts.sort()
        return np.array([p[0] for p in pts]), np.array([p[1] for p in pts])

    panels = [
        ("acceptance rate", lambda k, c: c["acceptance"], "{x:.0%}"),
        ("acceptance, 3,800–6,000 km windows", lambda k, c: c["acceptance_by_radius"][2], "{x:.0%}"),
        ("masked positions", lambda k, c: c["masked_frac"], "{x:.0%}"),
        ("subset extent, median km", lambda k, c: c["extent_median"], "{x:,.0f}"),
        ("longest hop, p95 km", lambda k, c: c["hop_p95"], "{x:,.0f}"),
        ("detour ratio, p95", lambda k, c: c["detour_p95"], "{x:.2f}"),
        ("labelled pairs >5,000 km", lambda k, c: c["coverage"]["5000-40000"]["labelled"], "{x:.2%}"),
        ("labelled pairs 2,000–5,000 km", lambda k, c: c["coverage"]["2000-5000"]["labelled"], "{x:.0%}"),
        ("detour ratio, median", lambda k, c: c["detour_median"], "{x:.3f}"),
        ("share of destinations masked", lambda k, c: c["masked_frac"], "{x:.0%}"),
        ("longest hop, max km", lambda k, c: c["hop_max"], "{x:,.0f}"),
        ("realized cap spread, p95/p5", lambda k, c: c["realized_cap_km_p95"]/max(1e-9, c["realized_cap_km_p5"]), "{x:.2f}"),
    ]
    ncol = 4; nrow = -(-len(panels)//ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.1*ncol, 3.1*nrow), facecolor=SURF)
    for ax, (title, get, fmt) in zip(axes.ravel(), panels):
        ax.set_facecolor(SURF)
        any_pt = False
        for defn, label, color, mk in DEFS:
            x, y = series(defn, title, get)
            if not len(x):
                continue
            any_pt = True
            ax.plot(x, y, color=color, lw=2.0, marker=mk, ms=6, label=label,
                    markeredgecolor=SURF, markeredgewidth=1.4, zorder=3)
        ax.set_title(title, fontsize=10.5, color=INK, loc="left", pad=8)
        ax.set_xlabel("realized cap (km)", fontsize=9, color=INK2)
        ax.yaxis.set_major_formatter(lambda v, _, f=fmt: f.format(x=v))
        ax.grid(color=GRID, lw=0.7); ax.set_axisbelow(True)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"): ax.spines[sp].set_color(GRID)
        ax.tick_params(colors=INK2, length=0, labelsize=8.5)
        if not any_pt:
            ax.text(.5, .5, "not computed", ha="center", color=INK2, transform=ax.transAxes)
    for ax in axes.ravel()[len(panels):]:
        ax.set_visible(False)
    axes.ravel()[0].legend(frameon=False, fontsize=9, labelcolor=INK2, loc="lower right")
    fig.suptitle("Every metric against realized cap — definitions that share a curve "
                 "carry no information beyond the cap level",
                 fontsize=12, color=INK, x=0.008, ha="left", y=0.997)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(OUT/"cap2_metrics_vs_realized_cap.png", dpi=150, facecolor=SURF)
    print(f"wrote {OUT/'cap2_metrics_vs_realized_cap.png'}")

    # acceptance against window radius
    fig, ax = plt.subplots(figsize=(7.5, 4.6), facecolor=SURF)
    ax.set_facecolor(SURF)
    xs = np.array([1950, 3100, 4900.])
    for defn, label, color, mk in DEFS:
        ks = [k for k, c in C.items() if c["stat"] == defn]
        ks.sort(key=lambda k: C[k]["realized_cap_km_median"])
        for i, k in enumerate(ks):
            c = C[k]
            ax.plot(xs, c["acceptance_by_radius"], color=color, lw=1.8,
                    marker=mk, ms=5, alpha=0.35 + 0.65*i/max(1, len(ks)-1),
                    label=label if i == len(ks)-1 else None,
                    markeredgecolor=SURF, markeredgewidth=1.2)
    ax.set_xticks(xs); ax.set_xticklabels(["1,500–2,400", "2,400–3,800", "3,800–6,000"],
                                          fontsize=9, color=INK2)
    ax.set_xlabel("window radius (km)", fontsize=10, color=INK2)
    ax.set_ylabel("acceptance rate", fontsize=10, color=INK2)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_title("Acceptance against window radius — opacity increases with cap size",
                 fontsize=11.5, color=INK, loc="left", pad=10)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"): ax.spines[sp].set_color(GRID)
    ax.tick_params(colors=INK2, length=0)
    ax.legend(frameon=False, fontsize=9.5, labelcolor=INK2)
    fig.tight_layout()
    fig.savefig(OUT/"cap2_acceptance_vs_radius.png", dpi=160, facecolor=SURF)
    print(f"wrote {OUT/'cap2_acceptance_vs_radius.png'}")

    # cap stability
    fig, ax = plt.subplots(figsize=(7.0, 4.0), facecolor=SURF)
    ax.set_facecolor(SURF)
    names = list(s["by_stat"].keys())
    for i, nm in enumerate(names):
        v = s["by_stat"][nm]
        color = dict((d[0], d[2]) for d in DEFS)[nm]
        mk = dict((d[0], d[3]) for d in DEFS)[nm]
        ax.plot([i, i], [v["level_p5_km"], v["level_p95_km"]], color=color, lw=6,
                solid_capstyle="round", alpha=0.35)
        ax.plot(i, v["level_median_km"], mk, color=color, ms=10,
                markeredgecolor=SURF, markeredgewidth=1.6, zorder=3)
        ax.annotate(f"p95/p5 within window {v['within_window_p95_p5_ratio_median']:.2f}×",
                    (i, v["level_p95_km"]), xytext=(0, 10), textcoords="offset points",
                    ha="center", fontsize=9, color=INK2)
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, color=INK2)
    ax.set_ylabel("NN statistic (km), p5–p95 across all subsets", fontsize=10, color=INK2)
    ax.set_title("Cap statistic level and within-window spread",
                 fontsize=11.5, color=INK, loc="left", pad=10)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"): ax.spines[sp].set_color(GRID)
    ax.tick_params(colors=INK2, length=0); ax.margins(x=0.18, y=0.16)
    fig.tight_layout()
    fig.savefig(OUT/"cap2_stability.png", dpi=160, facecolor=SURF)
    print(f"wrote {OUT/'cap2_stability.png'}")


def main() -> int:
    h, s, g = load()
    OUT.mkdir(parents=True, exist_ok=True)
    t = table(h, s, g)
    (RUNS/"aug18"/"cap_sweep2_table.md").write_text(t)
    print(t)
    plots(h, s, g)
    return 0


if __name__ == "__main__":
    sys.exit(main())
