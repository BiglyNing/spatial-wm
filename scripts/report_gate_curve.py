#!/usr/bin/env python3
"""
Task 18 -- the gate metric, reported as a curve instead of a scalar.

  python3 scripts/report_gate_curve.py

§21e established that the water-attributable share of disconnection is **monotone in cap
looseness with no fixed point**: sweeping alpha on the current subset-median cap drives it
to 97.2% at n=20/r=3000, where the realized cap is 5,655 km, the length rule is inert, and
"water-attributable" is true by construction. A scalar that improves as a constraint
relaxes will be maximised by removing the constraint, so it cannot be reported or
maximised on its own.

This script therefore reports the share **against p95 hop**, so a configuration's position
on the monotone curve is visible rather than inferred, and applies an explicit hop
constraint where a single criterion is needed.

**The thresholds are stated here, before the comparison, and are the current corpus's own
values** (§21g): p95 hop <= 682 km and longest hop <= 3,192 km. The claim a constrained
winner supports is "more water-attributable than what we ship, and no longer-hopped",
which is the only claim the unconstrained number was ever taken to support.

alpha is deliberately *not* an axis: it is not comparable across cap definitions, because
the window statistic is several times smaller than the subset statistic (§21a). Realized
cap in km and p95 hop are.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
AUG19 = ROOT/"runs"/"aug19"
P95_MAX_KM = 682.0          # current corpus, §21g
MAXHOP_MAX_KM = 3192.0      # current corpus, §21g

FILES = ["t10_cells", "t10b_cells", "t10x_cells", "D_cells", "D2_cells", "NC_cells",
         "A_cells", "C_cells", "B_cells"]


def load_cells():
    out = []
    for f in FILES:
        p = AUG19/f"{f}.json"
        if not p.exists():
            continue
        d = json.load(p.open())
        for tag, v in d.items():
            if not isinstance(v, dict) or "water_share" not in v:
                continue
            parts = tag.split("_")
            n = rad = None
            alpha = 3.0
            for q in parts:
                if q.startswith("n") and q[1:].isdigit():
                    n = int(q[1:])
                elif q.startswith("r") and q[1:].isdigit():
                    rad = int(q[1:])
                elif q.startswith("a"):
                    try:
                        alpha = float(q[1:])
                    except ValueError:
                        pass
            mode = ("uncapped" if tag.startswith("NC") else
                    "local" if tag.startswith(("A_", "Aloc", "Bloc")) else
                    "winlocal" if tag.startswith(("C_", "Cwin")) else "median")
            if tag.startswith("NC"):
                alpha = float("inf")
            out.append(dict(tag=tag, n=n, radius=rad, alpha=alpha, mode=mode,
                            water=v["water_share"],
                            water_sd=v.get("water_share_sd", float("nan")),
                            p95=v.get("hop_p95", v.get("p95hop", float("nan"))),
                            maxhop=v.get("hop_longest", v.get("maxhop", float("nan"))),
                            cap=v.get("cap_median", v.get("cap", float("nan"))),
                            accept=v.get("acceptance", float("nan")),
                            det50=v.get("detour_p50", float("nan"))))
    seen, ded = set(), []
    for c in out:
        key = (c["mode"], c["n"], c["radius"], c["alpha"])
        if key in seen:
            continue
        seen.add(key); ded.append(c)
    return ded


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--p95-max", type=float, default=P95_MAX_KM)
    p.add_argument("--maxhop-max", type=float, default=MAXHOP_MAX_KM)
    p.add_argument("--out", default=str(ROOT/"runs"/"aug21"/"task18_gate_curve.json"))
    p.add_argument("--plot", default=str(ROOT/"runs"/"aug21"/"plots"/"gate_curve.png"))
    args = p.parse_args(argv)
    cells = load_cells()
    print(f"{len(cells)} cells with a water share and a hop distribution\n")

    print("THRESHOLDS, STATED BEFORE THE COMPARISON (the current corpus's own values):")
    print(f"  p95 hop      <= {args.p95_max:,.0f} km")
    print(f"  longest hop  <= {args.maxhop_max:,.0f} km\n")

    # -- the curve: share against p95 hop, grouped so monotonicity is visible
    print("Water-attributable share against p95 hop, subset-median cap, by generosity")
    print(f"{'cell':18s}{'alpha':>7s}{'realized cap':>14s}{'p95 hop':>10s}"
          f"{'max hop':>10s}{'water share':>13s}{'block sd':>10s}{'accept':>9s}")
    for key in [(20, 3000), (20, 1500), (60, 1500), (60, 3000), (20, 6000)]:
        grp = sorted([c for c in cells if c["mode"] == "median"
                      and c["n"] == key[0] and c["radius"] == key[1]],
                     key=lambda c: c["alpha"])
        if not grp:
            continue
        for c in grp:
            flag = "" if (c["p95"] <= args.p95_max and
                          c["maxhop"] <= args.maxhop_max) else "  X"
            print(f"n={c['n']} r={c['radius']:<10d}{c['alpha']:>7.1f}"
                  f"{c['cap']:>14,.0f}{c['p95']:>10,.0f}{c['maxhop']:>10,.0f}"
                  f"{100*c['water']:>12.1f}%{100*c['water_sd']:>9.2f}"
                  f"{100*c['accept']:>8.1f}%{flag}")
        print()

    # -- the constrained criterion
    ok = [c for c in cells if np.isfinite(c["p95"]) and np.isfinite(c["maxhop"])
          and c["p95"] <= args.p95_max and c["maxhop"] <= args.maxhop_max]
    ok.sort(key=lambda c: -c["water"])
    print(f"Share subject to the stated hop constraints -- {len(ok)} of {len(cells)} "
          f"cells admissible, top 12:")
    print(f"{'cell':26s}{'mode':10s}{'alpha':>7s}{'p95':>8s}{'max':>8s}"
          f"{'water share':>13s}{'block sd':>10s}{'accept':>9s}")
    for c in ok[:12]:
        a = "inf" if not np.isfinite(c["alpha"]) else f"{c['alpha']:.1f}"
        print(f"{c['tag']:26s}{c['mode']:10s}{a:>7s}{c['p95']:>8,.0f}{c['maxhop']:>8,.0f}"
              f"{100*c['water']:>12.1f}%{100*c['water_sd']:>9.2f}{100*c['accept']:>8.1f}%")
    print()
    rej = [c for c in cells if np.isfinite(c["p95"]) and (c["p95"] > args.p95_max or
                                                          c["maxhop"] > args.maxhop_max)]
    rej.sort(key=lambda c: -c["water"])
    print("Highest shares REJECTED by the hop constraints -- what the scalar would have "
          "selected:")
    for c in rej[:6]:
        a = "inf" if not np.isfinite(c["alpha"]) else f"{c['alpha']:.1f}"
        print(f"{c['tag']:26s}{c['mode']:10s}{a:>7s}{c['p95']:>8,.0f}{c['maxhop']:>8,.0f}"
              f"{100*c['water']:>12.1f}%")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(p95_max=args.p95_max, maxhop_max=args.maxhop_max, cells=cells,
                   admissible=[c["tag"] for c in ok]),
              open(args.out, "w"), indent=2)
    print(f"\nwrote {args.out}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
    except ImportError:
        print("matplotlib unavailable; skipped the plot")
        return 0

    # n is ordinal magnitude -> one-hue sequential ramp (blue, ordinal steps 250-650).
    # radius is a second ordinal -> line style. Neither is a cycled categorical hue.
    NCOL = {20: "#86b6ef", 60: "#5598e7", 120: "#2a78d6", 250: "#1c5cab",
            500: "#104281"}
    RSTY = {500: (0, (1, 2)), 1500: "-", 3000: (0, (5, 2)), 6000: (0, (3, 1, 1, 1))}
    INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d4"

    groups = {}
    for c in cells:
        if (c["mode"] != "median" or not np.isfinite(c["p95"])
                or c["n"] not in NCOL or c["radius"] not in RSTY):
            continue
        groups.setdefault((c["n"], c["radius"]), []).append(c)
    groups = {k: sorted(v, key=lambda c: c["p95"]) for k, v in groups.items()
              if len(v) >= 3}

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(13.5, 6.4),
                                   gridspec_kw=dict(width_ratios=[1.55, 1]))
    for (n, r), g in sorted(groups.items()):
        axA.plot([c["p95"] for c in g], [100*c["water"] for c in g],
                 color=NCOL[n], ls=RSTY[r], lw=2, marker="o", ms=4.5,
                 mec="white", mew=.8, zorder=3)
    nc = sorted([c for c in cells if c["mode"] == "uncapped"
                 and np.isfinite(c["p95"])], key=lambda c: c["p95"])
    axA.scatter([c["p95"] for c in nc], [100*c["water"] for c in nc],
                marker="*", s=230, c="#eb6834", ec="white", lw=.9, zorder=6)
    axA.set_ylim(-4, 104)
    axA.axvspan(150, args.p95_max, color="#1baf7a", alpha=.06, zorder=0)
    axA.axvline(args.p95_max, ls=":", c="#e34948", lw=1.6, zorder=2)
    axA.annotate(f"p95 budget\n{args.p95_max:,.0f} km",
                 (args.p95_max, 101), xytext=(-5, 0), textcoords="offset points",
                 fontsize=8, color="#e34948", ha="right", va="top")
    axA.set_xscale("log")
    axA.set_xlim(150, 4200)
    axA.set_xticks([200, 300, 500, 700, 1000, 2000, 3000])
    axA.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    axA.set_xlabel("p95 hop length (km, log)", color=INK2)
    axA.set_ylabel("water-attributable share of disconnection (%)", color=INK2)
    axA.set_title("Every (n, radius) family traces its own rising curve",
                  fontsize=11, color=INK, loc="left")

    leg_n = [Line2D([], [], color=NCOL[k], lw=2.6, label=f"n = {k}") for k in NCOL]
    leg_n.append(Line2D([], [], color="#eb6834", marker="*", ms=12, ls="none",
                        mec="white", label="uncapped (\u03b1 = \u221e)"))
    leg_r = [Line2D([], [], color=INK2, lw=1.8, ls=RSTY[k], label=f"radius {k:,} km")
             for k in RSTY]
    l1 = axA.legend(handles=leg_n, fontsize=8, loc="upper left", frameon=False,
                    title="subset size", title_fontsize=8)
    axA.add_artist(l1)
    axA.legend(handles=leg_r, fontsize=8, loc="lower right", frameon=False,
               title="window radius", title_fontsize=8)

    # -- panel B: the constrained criterion, ranked. Magnitude by identity -> bars.
    rows = []
    for (n, r), g in groups.items():
        adm = [c for c in g if c["p95"] <= args.p95_max
               and c["maxhop"] <= args.maxhop_max]
        if not adm:
            continue
        best = max(adm, key=lambda c: c["water"])
        rows.append((n, r, 100*best["water"], 100*best["water_sd"], best["alpha"],
                     best["p95"], "median"))
    for c in cells:
        if (c["mode"] in ("uncapped", "winlocal", "local") and np.isfinite(c["p95"])
                and c["n"] in NCOL and c["radius"] in RSTY
                and c["p95"] <= args.p95_max and c["maxhop"] <= args.maxhop_max):
            rows.append((c["n"], c["radius"], 100*c["water"], 100*c["water_sd"],
                         float("inf") if c["mode"] == "uncapped" else c["alpha"],
                         c["p95"], c["mode"]))
    rows.sort(key=lambda t: t[2])
    n_show = min(len(rows), 14)
    n_hidden = len(rows) - n_show
    rows = rows[-n_show:]
    ypos = np.arange(len(rows))
    axB.barh(ypos, [t[2] for t in rows], height=.66,
             color=[NCOL[t[0]] for t in rows], zorder=3,
             hatch=["///" if t[6] == "uncapped" else
                    "..." if t[6] in ("winlocal", "local") else "" for t in rows],
             edgecolor="white", lw=0)
    axB.errorbar([t[2] for t in rows], ypos, xerr=[t[3] for t in rows], fmt="none",
                 ecolor=INK2, elinewidth=1, capsize=2.5, zorder=4)
    axB.set_yticks(ypos)
    MODEN = {"median": "median cap", "uncapped": "no cap",
             "winlocal": "window cap", "local": "subset cap"}
    axB.set_yticklabels([f"n={t[0]}, r={t[1]:,} \u00b7 {MODEN[t[6]]}" for t in rows],
                        fontsize=8)
    for y, t in zip(ypos, rows):
        al = "\u221e" if not np.isfinite(t[4]) else f"{t[4]:.0f}"
        axB.text(t[2] + 1.6, y, f"{t[2]:.1f}%   p95 {t[5]:,.0f} km",
                 va="center", fontsize=7.8, color=INK2)
    axB.set_xlim(0, 112)
    axB.set_xlabel("best water-attributable share inside the hop budget (%)",
                   color=INK2)
    axB.set_title("Ranked under the constraint — the scalar's winner\n"
                  "(97.2% at p95 1,956 km) is not admissible at all",
                  fontsize=11, color=INK, loc="left")
    axB.text(1, -0.115, f"top {n_show} of {n_show + n_hidden} admissible cells; "
             "hatched = no cap, dotted = per-edge cap", transform=axB.transAxes,
             ha="right", va="top", fontsize=7.5, color=INK2)

    for ax in (axA, axB):
        ax.grid(color=GRID, lw=.7, alpha=.9)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(GRID)
        ax.tick_params(colors=INK2, labelsize=8.5)
    fig.suptitle("Task 18 — the gate metric is a curve, not a scalar",
                 fontsize=13.5, color=INK, x=.008, ha="left", y=.985)
    fig.text(.008, .935,
             "Water-attributable share of disconnection rises monotonically with "
             "cap generosity and has no fixed point, so it cannot be maximised on "
             "its own.\nThresholds fixed before the comparison: p95 hop \u2264 "
             f"{args.p95_max:,.0f} km and longest hop \u2264 {args.maxhop_max:,.0f} "
             "km, the current corpus's own values.",
             fontsize=8.6, color=INK2, ha="left", va="top")
    fig.tight_layout(rect=[0, 0, 1, .90])
    Path(args.plot).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.plot, dpi=145, facecolor="#fcfcfb")
    print(f"wrote {args.plot}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
