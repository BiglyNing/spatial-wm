#!/usr/bin/env python3
"""
Tables and plots over the attempt logs (Tasks 2 and 5).

  python3 scripts/analyze_attempts.py --tags pop250000 pop100000 pop50000 pop15000

Reads `runs/aug18/attempts/<tag>_w*.npz`, written by `scripts/attempt_log.py`. Each
worker is an independent RNG stream, so workers are grouped into blocks and the spread
across blocks is reported as seed variance on the headline metrics.
"""
from __future__ import annotations
import argparse, glob, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
RUNS, CACHE = ROOT/"runs", ROOT/"data"/"cache"
OUT = RUNS/"aug18"; PLOTS = OUT/"plots"

# dataviz default categorical palette, fixed slot order, light mode
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
# a marker per series so identity is never carried by colour alone
MARKS = ["o", "s", "^", "D"]
INK, INK2, GRID = "#1a1a19", "#5c5b55", "#dcdbd4"
RADIUS_EDGES = np.array([1500., 1900., 2400., 3000., 3800., 4700., 6000.])
COAST_EDGES = np.array([0., 25., 100., 300., 1000., 1e9])
COAST_LAB = ["0-25", "25-100", "100-300", "300-1000", ">1000"]
STEPS, BATCH = 30_000, 256          # the fixed budget the headline runs used


def load(tag):
    fs = sorted(glob.glob(str(OUT/"attempts"/f"{tag}_w*.npz")),
                key=lambda p: int(p.rsplit("_w", 1)[1].split(".")[0]))
    if not fs:
        raise SystemExit(f"no shards for {tag}")
    keys = ["status", "radius", "reach", "nsub", "nvalid", "mednn", "centre",
            "pool_sz", "detour", "extent", "nedge", "maxhop"]
    d = {k: np.concatenate([np.load(f)[k] for f in fs]) for k in keys}
    d["appear"] = np.sum([np.load(f)["appear"] for f in fs], axis=0)
    d["labelled"] = np.sum([np.load(f)["labelled"] for f in fs], axis=0)
    d["worker"] = np.concatenate([np.full(len(np.load(f)["status"]), i)
                                  for i, f in enumerate(fs)])
    d["n_workers"] = len(fs)
    return d


def headline(d, n_cities):
    st = d["status"]; acc = st == 0
    mean_lab = float(d["nvalid"][acc].mean())
    return dict(
        attempts=int(len(st)),
        acceptance=float(acc.mean()),
        rej_empty=float((st == 1).mean()),
        rej_disconnected=float((st == 2).mean()),
        rej_no_detour=float((st == 3).mean()),
        mean_labelled_per_example=mean_lab,
        mean_subset_n=float(d["nsub"][acc].mean()),
        median_nn_km=float(np.median(d["mednn"][acc])),
        realized_cap_km=float(3.0 * np.median(d["mednn"][acc])),
        mean_reach=float(np.nanmean(d["reach"])),
        labelled_appearances_per_city=float(STEPS * BATCH * mean_lab / n_cities),
    )


def blocks(d, n_cities, n_blocks=3):
    w = d["worker"]; per = int(np.ceil(d["n_workers"] / n_blocks))
    out = []
    for b in range(n_blocks):
        m = (w >= b * per) & (w < (b + 1) * per)
        if m.sum():
            out.append(headline({k: (v[m] if isinstance(v, np.ndarray)
                                     and v.shape[:1] == w.shape else v)
                                 for k, v in d.items() if k != "n_workers"}, n_cities))
    return out


def main(argv=None) -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from swm.cities import CityIndex

    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tags", nargs="+", required=True)
    p.add_argument("--labels", nargs="+", default=None)
    p.add_argument("--cities", nargs="+", required=True)
    p.add_argument("--out-prefix", default="threshold")
    args = p.parse_args(argv)
    labels = args.labels or args.tags
    PLOTS.mkdir(parents=True, exist_ok=True)

    rep = {}
    data = {}
    for tag, lab, cpath in zip(args.tags, labels, args.cities):
        idx = CityIndex.load(Path(cpath))
        d = load(tag); data[lab] = (d, idx)
        h = headline(d, idx.n)
        h["n_cities"] = int(idx.n)
        h["city_index_sha256"] = idx.hash()
        bl = blocks(d, idx.n)
        h["block_spread"] = {k: dict(
            lo=float(min(b[k] for b in bl)), hi=float(max(b[k] for b in bl)),
            sd=float(np.std([b[k] for b in bl])))
            for k in ("acceptance", "rej_disconnected", "mean_labelled_per_example",
                      "labelled_appearances_per_city")}
        rep[lab] = h

    # ---- table ----
    print(f"\n{'vocabulary':12s}{'cities':>8s}{'accept':>9s}{'disconn':>9s}"
          f"{'nodetour':>10s}{'medNN':>8s}{'cap':>7s}{'lab/ex':>8s}"
          f"{'lab appearances/city':>22s}")
    print("-" * 93)
    for lab in labels:
        h = rep[lab]
        print(f"{lab:12s}{h['n_cities']:>8,}{h['acceptance']:>8.2%}"
              f"{h['rej_disconnected']:>9.2%}{h['rej_no_detour']:>10.2%}"
              f"{h['median_nn_km']:>8.0f}{h['realized_cap_km']:>7.0f}"
              f"{h['mean_labelled_per_example']:>8.1f}"
              f"{h['labelled_appearances_per_city']:>22,.0f}")

    # ---- rejection by radius ----
    print(f"\nrejection rate (disconnected) by window radius")
    hdr = f"{'radius km':>14s}" + "".join(f"{l:>12s}" for l in labels)
    print(hdr); print("-" * len(hdr))
    by_r = {lab: [] for lab in labels}
    acc_r = {lab: [] for lab in labels}
    for lo, hi in zip(RADIUS_EDGES[:-1], RADIUS_EDGES[1:]):
        line = f"{f'{lo:.0f}-{hi:.0f}':>14s}"
        for lab in labels:
            d, idx = data[lab]
            m = (d["radius"] >= lo) & (d["radius"] < hi)
            v = float((d["status"][m] == 2).mean()) if m.sum() else np.nan
            a = float((d["status"][m] == 0).mean()) if m.sum() else np.nan
            by_r[lab].append(v); acc_r[lab].append(a)
            line += f"{v:>11.1%} "
        print(line)
        rep.setdefault("_by_radius", {})[f"{lo:.0f}-{hi:.0f}"] = {
            lab: by_r[lab][-1] for lab in labels}
    for lab in labels:
        rep[lab]["rej_disconnected_by_radius"] = by_r[lab]
        rep[lab]["acceptance_by_radius"] = acc_r[lab]
    rep["_radius_edges"] = RADIUS_EDGES.tolist()

    mid = np.sqrt(RADIUS_EDGES[:-1] * RADIUS_EDGES[1:])
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    for i, lab in enumerate(labels):
        ax[0].plot(mid, np.array(by_r[lab]) * 100, "-", marker=MARKS[i % 4],
                   color=SERIES[i % 4], lw=2, ms=5, label=lab)
        ax[1].plot(mid, np.array(acc_r[lab]) * 100, "-", marker=MARKS[i % 4],
                   color=SERIES[i % 4], lw=2, ms=5, label=lab)
    for a, t in zip(ax, ["rejected as disconnected (%)", "accepted (%)"]):
        a.set_xscale("log"); a.set_xlabel("window radius (km)"); a.set_ylabel(t)
        a.grid(alpha=.35, color=GRID); a.set_axisbelow(True)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
        a.tick_params(colors=INK2); a.xaxis.label.set_color(INK2)
        a.yaxis.label.set_color(INK2)
    ax[0].legend(frameon=False, title="population threshold", labelcolor=INK)
    fig.suptitle("Window radius drives rejection at every vocabulary size", color=INK)
    fig.savefig(PLOTS/f"{args.out_prefix}_rejection_by_radius.png", dpi=150)
    plt.close(fig)

    # ---- supervision per city ----
    fig, ax = plt.subplots(figsize=(6.4, 4.2), constrained_layout=True)
    ns = [rep[l]["n_cities"] for l in labels]
    ys = [rep[l]["labelled_appearances_per_city"] for l in labels]
    ax.plot(ns, ys, "-o", color=SERIES[0], lw=2, ms=7)
    for n, y, l in zip(ns, ys, labels):
        ax.annotate(f"{l}\n{y:,.0f}", (n, y), textcoords="offset points",
                    xytext=(8, -6), va="top", fontsize=8, color=INK)
    ax.margins(0.14)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("vocabulary size (cities)"); ax.set_ylabel(
        f"labelled appearances per city\nat {STEPS:,} steps x {BATCH}")
    ax.grid(alpha=.35, color=GRID); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK2); ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)
    ax.set_title("Supervision per city falls as 1/N under a fixed step budget",
                 color=INK, fontsize=11)
    fig.savefig(PLOTS/f"{args.out_prefix}_supervision_per_city.png", dpi=150)
    plt.close(fig)

    (OUT/f"{args.out_prefix}_sweep.json").write_text(json.dumps(rep, indent=2,
                                                               default=float))
    print(f"\nwrote {OUT/f'{args.out_prefix}_sweep.json'} and plots in {PLOTS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
