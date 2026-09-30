#!/usr/bin/env python3
"""
Task 43 Stage 2 -- the per-fold-pair transfer tables, per seed.

Leads with per-fold-pair transfer because the aggregate cannot discriminate the
hypotheses: it is dominated by the four fold pairs that already receive cross-fold
supervision, and §32a showed the other six have no travel distance at all.

Reporting rules applied here, from the task and from §26c:
  * every accuracy carries (trained-on corpus, evaluated-on corpus);
  * every bound carries (triple population, recurrence threshold T);
  * per-seed values are printed, never only means, and seed sd accompanies every
    estimate;
  * the four connected and six disconnected fold pairs are never pooled.

  python3 scripts/task43_stage2_report.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"

CONNECTED = [(0, 1), (0, 3), (1, 3), (2, 4)]
FOLD = {0: "Asia", 1: "Europe/MENA", 2: "S.America", 3: "Africa", 4: "N.America"}
ARM_LABEL = {
    "t39_d64": "baseline (no auxiliary examples)",
    "t43sk": "skeleton_route, 20% mix",
    "t43dr": "direct, 5% mix",
    "untrained": "untrained embedding table",
}
# §31d: share of the MAIN corpus's cross-fold labels falling on each connected pair.
MAIN_SHARE = {(0, 1): 0.6799, (1, 3): 0.2030, (2, 4): 0.1003, (0, 3): 0.0169}


def fmt(x, p=3):
    return "—" if x is None or x != x else f"{x:+.{p}f}"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--transfer", default=str(RUNS/"aug28"/"t43_transfer.json"))
    p.add_argument("--reader", default="mlp", choices=["mlp", "linear"])
    p.add_argument("--arms", nargs="+",
                   default=["t39_d64", "t43sk", "t43dr"])
    a = p.parse_args(argv)

    d = json.loads(Path(a.transfer).read_text())
    runs = d["runs"]

    def rows_for(arm):
        return {k: v for k, v in runs.items() if v.get("run") == arm}

    # ---------- task accuracy, per seed ----------
    print("### Task accuracy — (trained on: each arm's own training mix; "
          "evaluated on: the shared frozen t28 exam, identical across arms)\n")
    print("| arm | seed | seenwin adversarial | heldwin adversarial | "
          "realized aux fraction | gen stall |")
    print("|---|---|---|---|---|---|")
    acc = {}
    for arm in a.arms:
        vals = []
        for name, v in sorted(rows_for(arm).items()):
            mix = v.get("realized_mix") or {}
            print(f"| {ARM_LABEL.get(arm, arm)} | {v['seed']} | "
                  f"{v.get('seenwin_adv', float('nan')):.4f} | "
                  f"{v.get('heldwin_adv', float('nan')):.4f} | "
                  f"{mix.get('realized_aux_fraction', float('nan')):.3f} | "
                  f"{mix.get('gen_stall_fraction', float('nan')):.1%} |")
            vals.append(v.get("seenwin_adv"))
        vals = [x for x in vals if x is not None]
        if vals:
            acc[arm] = (float(np.mean(vals)),
                        float(np.std(vals, ddof=1)) if len(vals) > 1 else float("nan"),
                        len(vals))
    print()
    for arm, (m, s, n) in acc.items():
        print(f"- **{ARM_LABEL.get(arm, arm)}**: {m:.4f} ± {s:.4f} (n={n} seeds)")
    print("\nThe provable set-blind bound for the main corpus is **44.60%** "
          "*(triple population: whole corpus, T=1)* and **59.49%** *(pairs seen in "
          "≥10 subsets, T=10)* — §5, §22e. The `direct` arm's auxiliary labels are "
          "memorisable and erode the first by ~1.0 pp at a 5% mix (§31e); the "
          "`skeleton_route` arm's are subset-specific and erode it not at all.")

    # ---------- per-fold-pair transfer ----------
    key = f"fold_{a.reader}"
    print(f"\n\n### Positional transfer per fold pair — {a.reader} reader on the "
          f"embedding table\n")
    print("Fit the probe on region *i*'s cities, evaluate on region *j*'s, Procrustes "
          "aligned on the fit region only. Cells are R²; positive means the two "
          "regions share a frame. All arms are d_embed=64, body 128×6 — identical "
          "site width, so §11a's 764-vs-128 confound does not apply between them.\n")

    def cell_stats(arm, i, j):
        vals = []
        for _, v in rows_for(arm).items():
            c = v.get(key, {}).get(f"{i}->{j}")
            if c:
                vals.append(c["r2"])
        if not vals:
            return None, None, 0, []
        return (float(np.mean(vals)),
                float(np.std(vals, ddof=1)) if len(vals) > 1 else float("nan"),
                len(vals), vals)

    hdr = " | ".join(ARM_LABEL.get(x, x) for x in a.arms)
    print(f"| fold pair | main-corpus share of cross-fold labels | {hdr} |")
    print("|---|---|" + "---|" * len(a.arms))
    for group, pairs in (("connected", CONNECTED),
                         ("disconnected (no travel distance exists)",
                          [(i, j) for i in range(5) for j in range(i+1, 5)
                           if (i, j) not in CONNECTED])):
        print(f"| **{group}** | | " + " | " * (len(a.arms) - 1) + "|")
        for (i, j) in pairs:
            cells = []
            for arm in a.arms:
                m1, s1, n1, v1 = cell_stats(arm, i, j)
                m2, s2, n2, v2 = cell_stats(arm, j, i)
                both = (v1 or []) + (v2 or [])
                if not both:
                    cells.append("—")
                else:
                    mm = float(np.mean(both))
                    ss = (float(np.std(both, ddof=1)) if len(both) > 1
                          else float("nan"))
                    npos = sum(1 for z in both if z > 0)
                    cells.append(f"{mm:+.2f} ± {ss:.2f} ({npos}/{len(both)}+)")
            share = MAIN_SHARE.get((i, j))
            sh = f"{share:.1%}" if share is not None else "**0** (undefined)"
            print(f"| {FOLD[i]} ↔ {FOLD[j]} | {sh} | " + " | ".join(cells) + " |")

    # ---------- diagonal ----------
    print("\n\n### Within-region (diagonal) — held-out cities, the probe's own ceiling\n")
    print("| region | " + hdr + " |")
    print("|---|" + "---|" * len(a.arms))
    for i in range(5):
        cells = []
        for arm in a.arms:
            m, s, n, v = cell_stats(arm, i, i)
            cells.append("—" if not v else
                         f"{m:+.3f} ± {s:.3f}" if n > 1 else f"{m:+.3f}")
        print(f"| {FOLD[i]} | " + " | ".join(cells) + " |")

    # ---------- per-seed detail ----------
    print("\n\n### Per-seed values, connected pairs only (both directions pooled)\n")
    for arm in a.arms:
        rows = sorted(rows_for(arm).items())
        if not rows:
            continue
        print(f"\n**{ARM_LABEL.get(arm, arm)}**\n")
        print("| seed | " + " | ".join(f"{FOLD[i]}↔{FOLD[j]}"
                                       for i, j in CONNECTED) + " |")
        print("|---|" + "---|" * len(CONNECTED))
        for name, v in rows:
            cs = []
            for i, j in CONNECTED:
                a1 = v.get(key, {}).get(f"{i}->{j}", {}).get("r2")
                a2 = v.get(key, {}).get(f"{j}->{i}", {}).get("r2")
                got = [z for z in (a1, a2) if z is not None]
                cs.append(f"{np.mean(got):+.2f}" if got else "—")
            print(f"| {v['seed']} | " + " | ".join(cs) + " |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
