#!/usr/bin/env python3
"""
Is the 50% reachability filter selecting geographically? (Task 5)

  python3 scripts/filter_geography.py --tag pop250000 --cities <parquet>

Coastal windows and wide windows are confounded -- a window centred on a coast is
drawn from a pool that is on average sparser -- so acceptance is reported as a
coast-distance x radius grid rather than as a single gradient, and the reachable
fraction is regressed on both together. The histograms are the diagnostic that decides
what the threshold is doing: bimodal over coastal windows means real fragmentation and
the threshold is not the problem; mass piled just below 0.5 means the threshold is
cutting examples that were nearly whole.
"""
from __future__ import annotations
import argparse, glob, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
RUNS, CACHE = ROOT/"runs", ROOT/"data"/"cache"
OUT, PLOTS = RUNS/"aug18", RUNS/"aug18"/"plots"

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, INK2, GRID = "#1a1a19", "#5c5b55", "#dcdbd4"
BLUE_RAMP = ["#eef5fd", "#cde2fb", "#b7d3f6", "#86b6ef", "#6da7ec", "#3987e5",
             "#2a78d6", "#1c5cab", "#184f95"]
COAST_EDGES = np.array([0., 25., 100., 300., 1000., 1e9])
COAST_LAB = ["0-25", "25-100", "100-300", "300-1k", ">1k"]
RADIUS_EDGES = np.array([1500., 2100., 3000., 4200., 6000.])
RADIUS_LAB = ["1.5-2.1k", "2.1-3.0k", "3.0-4.2k", "4.2-6.0k"]
COASTAL_KM = 25.0


def main(argv=None) -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from swm.cities import CityIndex

    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tag", required=True)
    p.add_argument("--cities", required=True)
    p.add_argument("--label", default=None)
    args = p.parse_args(argv)
    label = args.label or args.tag
    PLOTS.mkdir(parents=True, exist_ok=True)

    fs = sorted(glob.glob(str(OUT/"attempts"/f"{args.tag}_w*.npz")))
    keys = ["status", "radius", "reach", "centre", "nsub", "mednn"]
    d = {k: np.concatenate([np.load(f)[k] for f in fs]) for k in keys}
    idx = CityIndex.load(Path(args.cities))
    gid = (idx.df.global_id.to_numpy() if "global_id" in idx.df.columns
           else idx.df.city_id.to_numpy()).astype(np.int64)
    coast_all = np.load(CACHE/"city_coast_dist.npz")["d_coast_km"][gid]
    lat_all = idx.df.lat.to_numpy(); lon_all = idx.df.lon.to_numpy()

    has_graph = d["status"] != 1              # windows too empty to draw a subset
    cd = coast_all[d["centre"]]
    acc = d["status"] == 0
    rep = dict(tag=args.tag, label=label, n_attempts=int(len(acc)),
               coastal_km=COASTAL_KM)

    # ---- acceptance grid --------------------------------------------------
    grid = np.full((len(COAST_LAB), len(RADIUS_LAB)), np.nan)
    cnt = np.zeros_like(grid)
    for i, (c0, c1) in enumerate(zip(COAST_EDGES[:-1], COAST_EDGES[1:])):
        for j, (r0, r1) in enumerate(zip(RADIUS_EDGES[:-1], RADIUS_EDGES[1:])):
            m = (cd >= c0) & (cd < c1) & (d["radius"] >= r0) & (d["radius"] < r1)
            cnt[i, j] = m.sum()
            if m.sum() >= 50:
                grid[i, j] = acc[m].mean()
    rep["acceptance_grid"] = dict(coast_bands=COAST_LAB, radius_bands=RADIUS_LAB,
                                  acceptance=grid.tolist(), n=cnt.tolist())
    print(f"\nacceptance by centre distance-to-coast x window radius ({label})")
    print(f"{'coast km':>10s}" + "".join(f"{r:>11s}" for r in RADIUS_LAB) + f"{'all':>9s}")
    for i, cl in enumerate(COAST_LAB):
        m_all = (cd >= COAST_EDGES[i]) & (cd < COAST_EDGES[i+1])
        print(f"{cl:>10s}" + "".join(f"{grid[i,j]:>10.1%} " for j in range(len(RADIUS_LAB)))
              + f"{acc[m_all].mean():>9.1%}")
    print(f"{'all':>10s}" + "".join(
        f"{acc[(d['radius']>=RADIUS_EDGES[j])&(d['radius']<RADIUS_EDGES[j+1])].mean():>10.1%} "
        for j in range(len(RADIUS_LAB))) + f"{acc.mean():>9.1%}")

    cmap = LinearSegmentedColormap.from_list("blues", BLUE_RAMP)
    fig, ax = plt.subplots(figsize=(6.8, 4.4), constrained_layout=True)
    im = ax.imshow(grid * 100, cmap=cmap, aspect="auto", vmin=0)
    ax.set_xticks(range(len(RADIUS_LAB)), RADIUS_LAB)
    ax.set_yticks(range(len(COAST_LAB)), COAST_LAB)
    ax.set_xlabel("window radius (km)"); ax.set_ylabel("centre distance to coast (km)")
    for i in range(len(COAST_LAB)):
        for j in range(len(RADIUS_LAB)):
            if np.isfinite(grid[i, j]):
                ax.text(j, i, f"{grid[i,j]*100:.0f}", ha="center", va="center",
                        fontsize=9,
                        color="#ffffff" if grid[i, j] > np.nanmax(grid)*0.55 else INK)
    ax.set_title("Acceptance (%): radius dominates; the coastal penalty is a\nnarrow-window effect that vanishes by 4,000 km",
                 color=INK, fontsize=10)
    fig.colorbar(im, ax=ax, label="accepted (%)")
    ax.tick_params(colors=INK2); ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)
    fig.savefig(PLOTS/f"filter_acceptance_grid_{args.tag}.png", dpi=150)
    plt.close(fig)

    # ---- regression -------------------------------------------------------
    m = has_graph & np.isfinite(d["reach"])
    y = d["reach"][m].astype(np.float64)
    x1 = np.log10(np.maximum(cd[m], 1.0))
    x2 = np.log10(d["radius"][m].astype(np.float64))
    X = np.column_stack([np.ones_like(y), x1, x2])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    r2 = 1 - resid.var() / y.var()
    Xr = np.column_stack([np.ones_like(y), x2])
    br, *_ = np.linalg.lstsq(Xr, y, rcond=None)
    r2_radius_only = 1 - (y - Xr @ br).var() / y.var()
    Xc = np.column_stack([np.ones_like(y), x1])
    bc, *_ = np.linalg.lstsq(Xc, y, rcond=None)
    r2_coast_only = 1 - (y - Xc @ bc).var() / y.var()
    rep["regression"] = dict(
        n=int(m.sum()), form="reach ~ 1 + log10(coast_km) + log10(radius_km)",
        intercept=float(beta[0]), b_log_coast=float(beta[1]),
        b_log_radius=float(beta[2]), r2=float(r2),
        r2_radius_only=float(r2_radius_only), r2_coast_only=float(r2_coast_only),
        coast_only_slope=float(bc[1]), radius_only_slope=float(br[1]))
    print(f"\nreach ~ 1 + log10(coast) + log10(radius)   n={m.sum():,}")
    print(f"  log10 coast   {beta[1]:+.4f} per decade")
    print(f"  log10 radius  {beta[2]:+.4f} per decade")
    print(f"  R2 {r2:.4f}   (radius alone {r2_radius_only:.4f}, "
          f"coast alone {r2_coast_only:.4f})")
    print(f"  coast slope drops {bc[1]:+.4f} -> {beta[1]:+.4f} once radius is in")

    # ---- histograms -------------------------------------------------------
    coastal = m & (cd <= COASTAL_KM)
    inland = m & (cd > COASTAL_KM)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.0), constrained_layout=True,
                           sharey=True)   # density, so the two shapes compare directly
    bins = np.linspace(0, 1, 51)
    for a, sel, nm, col in ((ax[0], coastal, f"coastal (centre <={COASTAL_KM:.0f} km)",
                             SERIES[0]),
                            (ax[1], inland, "inland", SERIES[1])):
        v = d["reach"][sel]
        a.hist(v, bins=bins, color=col, edgecolor="none", density=True)
        a.axvline(0.5, color=INK, lw=2, ls="--")
        a.text(0.5, a.get_ylim()[1]*0.95, " filter", color=INK, fontsize=9, va="top")
        a.set_title(f"{nm}   n={sel.sum():,}", color=INK, fontsize=10)
        a.set_xlabel("reachable fraction"); a.grid(alpha=.3, color=GRID)
        a.set_axisbelow(True)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
        a.tick_params(colors=INK2); a.xaxis.label.set_color(INK2)
    ax[0].set_ylabel("density"); ax[0].yaxis.label.set_color(INK2)
    fig.suptitle("Reachable fraction before the filter", color=INK)
    fig.savefig(PLOTS/f"filter_reach_hist_{args.tag}.png", dpi=150)
    plt.close(fig)

    def shape(v):
        v = v[np.isfinite(v)]
        return dict(n=int(len(v)), mean=float(v.mean()), median=float(np.median(v)),
                    frac_zero=float((v <= 0.02).mean()),
                    frac_near_one=float((v >= 0.95).mean()),
                    frac_just_below=float(((v >= 0.35) & (v < 0.5)).mean()),
                    frac_just_above=float(((v >= 0.5) & (v < 0.65)).mean()),
                    frac_below=float((v < 0.5).mean()))
    rep["reach_shape"] = dict(coastal=shape(d["reach"][coastal]),
                              inland=shape(d["reach"][inland]))
    print("\nreachable-fraction shape          coastal    inland")
    for kk in ("frac_zero", "frac_just_below", "frac_just_above", "frac_near_one",
               "frac_below", "median"):
        print(f"  {kk:22s}{rep['reach_shape']['coastal'][kk]:>10.3f}"
              f"{rep['reach_shape']['inland'][kk]:>10.3f}")

    # ---- where the surviving coastal windows are --------------------------
    # Per-centre acceptance rate rather than a two-layer scatter: each centre city is
    # drawn ~100 times, so the rate is what carries the geography. Overplotting
    # "accepted" on "attempted" hid every failure under a survivor.
    surv = acc & (cd <= COASTAL_KM)
    coastal_all = has_graph & (cd <= COASTAL_KM)
    ctr = d["centre"]
    n_try = np.bincount(ctr[coastal_all], minlength=len(lat_all))
    n_acc = np.bincount(ctr[surv], minlength=len(lat_all))
    seen = np.where(n_try >= 20)[0]
    rate = n_acc[seen] / n_try[seen]
    cmap = LinearSegmentedColormap.from_list("blues", BLUE_RAMP)
    fig, ax = plt.subplots(figsize=(10, 4.8), constrained_layout=True)
    order = np.argsort(rate)[::-1]        # draw the failures last, on top
    sc = ax.scatter(lon_all[seen][order], lat_all[seen][order], c=rate[order] * 100,
                    s=13, cmap=cmap, vmin=0, vmax=float(rate.max() * 100),
                    edgecolors="none")
    ax.set_xlim(-180, 180); ax.set_ylim(-60, 80)
    ax.set_xlabel("longitude"); ax.set_ylabel("latitude")
    fig.colorbar(sc, ax=ax, label="acceptance rate (%)")
    ax.grid(alpha=.3, color=GRID); ax.set_axisbelow(True)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    ax.tick_params(colors=INK2); ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)
    ax.set_title(f"Acceptance rate at coastal window centres "
                 f"({len(seen):,} cities with >=20 attempts)", color=INK, fontsize=11)
    fig.savefig(PLOTS/f"filter_coastal_survivors_{args.tag}.png", dpi=150)
    plt.close(fig)
    rep["coastal_centre_rate"] = dict(
        n_centres=int(len(seen)), median=float(np.median(rate)),
        frac_zero=float((rate == 0).mean()),
        frac_under_5pct=float((rate < 0.05).mean()))

    # regional breakdown of coastal acceptance
    boxes = [("Europe", 36, 72, -25, 40), ("N.America", 15, 72, -170, -52),
             ("S.America", -56, 15, -82, -34), ("Africa", -35, 36, -18, 52),
             ("S.Asia", 5, 36, 60, 92), ("E.Asia", 18, 55, 95, 146),
             ("SE.Asia", -11, 24, 92, 141), ("Oceania", -48, -10, 110, 180)]
    reg = {}
    for nm, la0, la1, lo0, lo1 in boxes:
        cin = ((lat_all[d["centre"]] >= la0) & (lat_all[d["centre"]] <= la1) &
               (lon_all[d["centre"]] >= lo0) & (lon_all[d["centre"]] <= lo1))
        mc = cin & (cd <= COASTAL_KM) & has_graph
        mi = cin & (cd > COASTAL_KM) & has_graph
        reg[nm] = dict(coastal_n=int(mc.sum()),
                       coastal_accept=float(acc[mc].mean()) if mc.sum() > 40 else None,
                       inland_n=int(mi.sum()),
                       inland_accept=float(acc[mi].mean()) if mi.sum() > 40 else None)
    rep["by_region"] = reg
    print("\ncoastal vs inland acceptance by region")
    print(f"{'region':12s}{'coastal n':>10s}{'coastal':>9s}{'inland n':>10s}{'inland':>9s}")
    for nm, v in reg.items():
        ca = "-" if v["coastal_accept"] is None else f"{v['coastal_accept']:.1%}"
        ia = "-" if v["inland_accept"] is None else f"{v['inland_accept']:.1%}"
        print(f"{nm:12s}{v['coastal_n']:>10,}{ca:>9s}{v['inland_n']:>10,}{ia:>9s}")

    (OUT/f"filter_geography_{args.tag}.json").write_text(json.dumps(rep, indent=2,
                                                                    default=float))
    print(f"\nwrote {OUT/f'filter_geography_{args.tag}.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
