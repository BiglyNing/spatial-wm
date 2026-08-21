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
OUT = RUNS / "cap_sweep"

# categorical slots 1-4 of the reference palette, fixed order, by definition identity
DEFS = [("median", "median NN", "#2a78d6"), ("p75", "p75 NN", "#eb6834"),
        ("p90", "p90 NN", "#1baf7a"), ("abs", "absolute km", "#eda100")]
INK, INK2, SURF, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#dcdbd6"


def load():
    h = json.loads((RUNS/"cap_sweep_health.json").read_text())
    s = json.loads((RUNS/"cap_sweep_stability.json").read_text())
    gp = RUNS/"cap_sweep_globality.json"
    g = json.loads(gp.read_text()) if gp.exists() else {"configs": {}}
    return h, s, g


def table(h, s, g) -> str:
    rows = sorted(h["configs"].items(), key=lambda kv: kv[1]["realized_cap_km_median"])
    L = ["| definition | knob | realized cap km (p5–p95) | accept | accept 3.8–6k km | masked | extent p50 | hop p95 | hop max | detour p50 | detour p95 | detour max | ≥1.3 | top-decile | 0–500 | 500–2k | 2k–5k | >5k | LCC | top-3 var | neg mass | gw top20 |",
         "|---|" + "---|"*21]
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
            f"{gg.get('lcc_frac', float('nan')):.2f}" if gg else "—",
            f"{emb.get('top3_share_of_positive', float('nan')):.3f}" if emb else "—",
            f"{emb.get('negative_mass_share', float('nan')):.3f}" if emb else "—",
            f"{gw.get('top20_share', float('nan')):.3f}" if gw else "—",
        ]) + " |")
    st = ["", "Cap stability — resamples of the *same* window centre:", "",
          "| statistic | level p50 km | within-window p95/p5 | within-window IQR/median |",
          "|---|---|---|---|"]
    for k, v in s["by_stat"].items():
        st.append(f"| {k} | {v['level_median_km']:.0f} | "
                  f"{v['within_window_p95_p5_ratio_median']:.2f} | "
                  f"{v['within_window_iqr_over_median_median']:.2f} |")
    st.append("| absolute | (fixed) | 1.00 | 0.00 |")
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
        ("top-3 variance share", lambda k, c: g["configs"].get(k, {}).get("embeddability", {}).get("top3_share_of_positive"), "{x:.2f}"),
        ("negative eigenvalue mass", lambda k, c: g["configs"].get(k, {}).get("embeddability", {}).get("negative_mass_share"), "{x:.2f}"),
        ("gateway share, top 20", lambda k, c: g["configs"].get(k, {}).get("gateways", {}).get("top20_share"), "{x:.2f}"),
        ("largest connected component", lambda k, c: g["configs"].get(k, {}).get("lcc_frac"), "{x:.0%}"),
    ]
    ncol = 4; nrow = -(-len(panels)//ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.1*ncol, 3.1*nrow), facecolor=SURF)
    for ax, (title, get, fmt) in zip(axes.ravel(), panels):
        ax.set_facecolor(SURF)
        any_pt = False
        for defn, label, color in DEFS:
            x, y = series(defn, title, get)
            if not len(x):
                continue
            any_pt = True
            ax.plot(x, y, color=color, lw=2.0, marker="o", ms=6, label=label,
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
    fig.suptitle("Every metric against realized cap — if the four definitions lie on one "
                 "curve, the adaptive shape carries no information",
                 fontsize=12, color=INK, x=0.008, ha="left", y=0.997)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(OUT/"metrics_vs_realized_cap.png", dpi=150, facecolor=SURF)
    print(f"wrote {OUT/'metrics_vs_realized_cap.png'}")

    # acceptance against window radius
    fig, ax = plt.subplots(figsize=(7.5, 4.6), facecolor=SURF)
    ax.set_facecolor(SURF)
    xs = np.array([1950, 3100, 4900.])
    for defn, label, color in DEFS:
        ks = [k for k, c in C.items() if c["stat"] == defn]
        ks.sort(key=lambda k: C[k]["realized_cap_km_median"])
        for i, k in enumerate(ks):
            c = C[k]
            ax.plot(xs, c["acceptance_by_radius"], color=color, lw=1.8,
                    marker="o", ms=5, alpha=0.35 + 0.65*i/max(1, len(ks)-1),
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
    fig.savefig(OUT/"acceptance_vs_radius.png", dpi=160, facecolor=SURF)
    print(f"wrote {OUT/'acceptance_vs_radius.png'}")

    # cap stability
    fig, ax = plt.subplots(figsize=(7.0, 4.0), facecolor=SURF)
    ax.set_facecolor(SURF)
    names = list(s["by_stat"].keys())
    for i, nm in enumerate(names):
        v = s["by_stat"][nm]
        color = dict((d[0], d[2]) for d in DEFS)[nm]
        ax.plot([i, i], [v["level_p5_km"], v["level_p95_km"]], color=color, lw=6,
                solid_capstyle="round", alpha=0.35)
        ax.plot(i, v["level_median_km"], "o", color=color, ms=10,
                markeredgecolor=SURF, markeredgewidth=1.6, zorder=3)
        ax.annotate(f"p95/p5 within window {v['within_window_p95_p5_ratio_median']:.2f}×",
                    (i, v["level_p95_km"]), xytext=(0, 10), textcoords="offset points",
                    ha="center", fontsize=9, color=INK2)
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, color=INK2)
    ax.set_ylabel("NN statistic (km), p5–p95 across all subsets", fontsize=10, color=INK2)
    ax.set_title("Cap statistic level and spread — none of the three is stable",
                 fontsize=11.5, color=INK, loc="left", pad=10)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"): ax.spines[sp].set_color(GRID)
    ax.tick_params(colors=INK2, length=0); ax.margins(x=0.18, y=0.16)
    fig.tight_layout()
    fig.savefig(OUT/"cap_stability.png", dpi=160, facecolor=SURF)
    print(f"wrote {OUT/'cap_stability.png'}")


def main() -> int:
    h, s, g = load()
    OUT.mkdir(parents=True, exist_ok=True)
    t = table(h, s, g)
    (OUT/"table.md").write_text(t)
    print(t)
    plots(h, s, g)
    return 0


if __name__ == "__main__":
    sys.exit(main())
