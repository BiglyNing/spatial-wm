#!/usr/bin/env python3
"""
Emit the per-cell tables the task asked for that the summary tables compress away:
the full co-draw curve, labelled-pair coverage by band, and the detour distribution.

  python3 scripts/report_addendum.py > runs/aug19/addendum.md
"""
from __future__ import annotations
import glob, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"runs"/"aug19"
BANDS = [0., 25., 50., 100., 200., 400., 800., 1600., 3200., 20000.]
BL = [f"{int(BANDS[i])}–{int(BANDS[i+1])}" for i in range(len(BANDS)-1)]
BL[-1] = "3200+"
DE = [1.0, 1.05, 1.1, 1.2, 1.3, 1.5, 2.0, 3.0, 5.0]
DL = ["1.0–1.05", "1.05–1.1", "1.1–1.2", "1.2–1.3", "1.3–1.5", "1.5–2", "2–3", "3–5", "5+"]

GRID = [f"n{n}_r{r}" for n in (60, 120, 250, 500) for r in (500, 1500, 3000, 6000)]
EXT = [f"n{n}_r{r}" for n in (40, 30, 20) for r in (1500, 3000, 6000)]
BND = [f"n{n}_r{r}" for n in (16, 12, 8) for r in (3000, 6000)]


def cells():
    out = {}
    for f, tags in ((OUT/"t10_cells.json", GRID), (OUT/"t10x_cells.json", EXT),
                    (OUT/"t10b_cells.json", BND)):
        d = json.load(open(f))
        for t, v in d.items():
            key = t.split("_", 1)[-1]
            if key in tags or t.startswith("val"):
                out[key] = v
    out["corpus regime"] = json.load(open(OUT/"val_both.json"))["val_wd"]
    return out


def row(name, vals, fmt):
    return "| " + name + " | " + " | ".join(fmt(v) for v in vals) + " |"


def pct(v, d=2):
    return "–" if v is None or not np.isfinite(v) else f"{v*100:.{d}f}%"


def main():
    C = cells()
    order = ["corpus regime"] + GRID + EXT + BND

    print("### Co-draw probability, full curve, every cell\n")
    print("P(both drawn | both eligible and both in the window), by separation band.\n")
    print("| cell | " + " | ".join(BL) + " |")
    print("|---|" + "---|" * len(BL))
    for t in order:
        if t not in C:
            continue
        print(row(t, C[t]["codraw"], lambda v: pct(v, 2)))

    print("\n### Labelled-pair coverage by distance band, every cell\n")
    print("Reachable / drawn source–target pairs, over accepted examples.\n")
    print("| cell | " + " | ".join(BL) + " |")
    print("|---|" + "---|" * len(BL))
    for t in order:
        if t not in C:
            continue
        print(row(t, C[t]["coverage"], lambda v: pct(v, 1)))

    print("\n### Detour distribution, W = 50 and W = ∞ on identical draws\n")
    print("Share of labelled destinations in each detour-ratio bin. `W50` is the corpus "
          "rule; `W∞` is the same subsets with water removed.\n")
    print("| cell | rule | " + " | ".join(DL) + " |")
    print("|---|---|" + "---|" * len(DL))
    for t in order:
        if t not in C:
            continue
        for lab, key in (("W50", "det_hist_w"), ("W∞", "det_hist_i")):
            h = np.asarray(C[t][key], dtype=float)
            s = h.sum() or 1.0
            print("| " + t + " | " + lab + " | " +
                  " | ".join(f"{v:.1f}%" for v in 100 * h / s) + " |")

    print("\n### Task 15 — detour mass against k\n")
    print("| k | detour p50 | p90 | max | detour excess: water-caused | sparsity-caused "
          "| accepted still ≥1.3 at W=∞ |")
    print("|---|---|---|---|---|---|---|")
    d15 = json.load(open(OUT/"t15_cells.json"))
    for t, v in d15.items():
        print(f"| {t.split('_')[-1]} | {v['detour_p50']:.3f} | {v['detour_p90']:.3f} | "
              f"{v['detour_max']:.1f} | {v['detour_excess_water_share']*100:.1f}% | "
              f"{v['detour_excess_sparsity_share']*100:.1f}% | "
              f"{v['accepted_still_detours_at_Winf']*100:.1f}% |")

    print("\n### Task 16 — coverage by band and longest hop, per cap arm\n")
    for tag, lab in (("t16_n50", "n∈[20,50], r∈[1500,6000]"), ("t16_n250", "n=250, r=3000")):
        fs = sorted(glob.glob(str(OUT/"caplocal"/f"{tag}_w*.npz")))
        if not fs:
            continue
        z0 = np.load(fs[0], allow_pickle=True)
        names = [str(x) for x in z0["names"]]
        S = lambda k: np.sum([np.load(f, allow_pickle=True)[k] for f in fs], axis=0)
        lab_, drawn = S("lab"), S("drawn")
        p95, att = S("p95hop"), S("attempts")
        mx = np.max([np.load(f, allow_pickle=True)["maxhop"] for f in fs], axis=0)
        capk = S("cap_sum") / np.maximum(att, 1)
        print(f"\n**{lab}** — arms within 15% of the current arm's realized cap, plus "
              f"the current arm.\n")
        cur = capk[names.index("median_a3")]
        sel = [i for i in range(len(names)) if abs(capk[i] - cur) / cur < 0.15]
        sel.sort(key=lambda i: -(lab_[i].sum() / max(1, drawn[i].sum())))
        print("| arm | cap km | longest hop | p95 hop | " + " | ".join(BL) + " |")
        print("|---|---|---|---|" + "---|" * len(BL))
        for i in sel[:14]:
            cov = lab_[i] / np.maximum(drawn[i], 1)
            print(f"| {names[i]} | {capk[i]:.0f} | {mx[i]:.0f} | "
                  f"{p95[i]/max(1,att[i]):.0f} | " +
                  " | ".join(pct(v, 1) for v in cov) + " |")


if __name__ == "__main__":
    main()
