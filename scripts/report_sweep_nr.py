#!/usr/bin/env python3
"""
Read one or more sweep cells and print the table Task 10 asks for.

  python3 scripts/report_sweep_nr.py --tags t10_n60_r500 t10_n60_r1500 ...

The lead number is the water-attributable share of disconnection,

    1 - (disconnection rejections at W = inf) / (disconnection rejections at W = 50)

computed on the paired draws, so numerator and denominator are the same attempts.
Seed variance is the spread across worker blocks; workers are independent RNG streams
and are grouped into `--blocks` blocks, which is the same convention §19c used.
"""
from __future__ import annotations
import argparse, glob, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"runs"/"aug19"
BANDS = np.array([0., 25., 50., 100., 200., 400., 800., 1600., 3200., 20000.])
BAND_LAB = [f"{int(BANDS[i])}-{int(BANDS[i+1])}" for i in range(len(BANDS)-1)]


def load(tag):
    fs = sorted(glob.glob(str(OUT/"sweep"/f"{tag}_w*.npz")),
                key=lambda f: int(f.split("_w")[-1].split(".")[0]))
    if not fs:
        raise SystemExit(f"no shards for {tag}")
    return [np.load(f) for f in fs]


def cell_stats(shards, blocks=3):
    per = [{} for _ in range(len(shards))]
    agg = {}
    # `capspread` was added after the first sweeps ran, so older shards lack it. A
    # missing key is reported as NaN rather than crashing the whole comparison -- these
    # runs are expensive and the older cells are still valid on every other axis.
    def cat(k):
        out = []
        for s in shards:
            out.append(s[k] if k in s.files
                       else np.full(len(s["status_w"]), np.nan, np.float32))
        return np.concatenate(out)
    stack = lambda k: np.sum([s[k] for s in shards], axis=0)

    sw, si = cat("status_w"), cat("status_i")
    have = sw != 1                       # window had enough cities
    agg["attempts"] = int(len(sw))
    agg["empty_window"] = float((sw == 1).mean())
    agg["acceptance"] = float((sw == 0).mean())
    agg["acceptance_of_nonempty"] = float((sw[have] == 0).mean()) if have.any() else np.nan
    rej_w = int((sw == 2).sum()); rej_i = int((si == 2).sum())
    agg["rej_disconnected_w"] = rej_w
    agg["rej_disconnected_inf"] = rej_i
    agg["water_share"] = 1.0 - rej_i / rej_w if rej_w else np.nan
    agg["rej_no_detour"] = float((sw == 3).mean())

    for key in ("lcc_w", "lcc_i", "reach_w", "reach_i", "mednn", "cap", "pool", "nsub",
                "capspread",
                "maxhop", "p95hop", "nedge_cand", "nedge_w", "ncomp_w"):
        v = cat(key).astype(np.float64)
        v = v[np.isfinite(v)]
        agg[key] = float(np.nanmean(v)) if v.size else np.nan
    mn = cat("mednn"); mn = mn[np.isfinite(mn)]
    # §19c reported the *median* subset NN distance and its cap; the mean runs ~10%
    # higher because sparse windows have a long right tail. Both are kept so the two
    # conventions are never silently compared.
    agg["mednn_median"] = float(np.median(mn)) if mn.size else np.nan
    agg["cap_median"] = float(np.median(cat("cap")[np.isfinite(cat("cap"))]))
    hp = cat("maxhop"); hp = hp[np.isfinite(hp)]
    agg["hop_longest"] = float(hp.max()) if hp.size else np.nan
    agg["hop_p95"] = float(np.nanmean(cat("p95hop")[np.isfinite(cat("p95hop"))]))

    # detour, accepted examples only
    acc = sw == 0
    dw = cat("det_w")[acc]; di = cat("det_i")[acc]
    agg["detour_p50"] = float(np.median(dw)) if dw.size else np.nan
    agg["detour_p90"] = float(np.percentile(dw, 90)) if dw.size else np.nan
    agg["detour_max"] = float(dw.max()) if dw.size else np.nan
    agg["accepted_still_detours_at_Winf"] = float((di >= 1.3).mean()) if di.size else np.nan

    ew = np.nansum(cat("excess_w")); ei = np.nansum(cat("excess_i"))
    agg["detour_excess_water_share"] = float(1 - ei / ew) if ew else np.nan
    agg["detour_excess_sparsity_share"] = float(ei / ew) if ew else np.nan

    num, den = stack("codraw_num"), stack("codraw_den")
    with np.errstate(divide="ignore", invalid="ignore"):
        agg["codraw"] = (num / den).tolist()
    agg["codraw_den"] = den.tolist()
    lab, drawn = stack("cov_lab"), stack("cov_drawn")
    with np.errstate(divide="ignore", invalid="ignore"):
        agg["coverage"] = (lab / drawn).tolist()
    agg["labelled_pairs"] = lab.tolist()
    agg["hop_bins"] = stack("hop_bins").tolist()
    agg["det_hist_w"] = stack("det_hist_w").tolist()
    agg["det_hist_i"] = stack("det_hist_i").tolist()
    agg["cpu_s"] = float(np.sum([s["elapsed_s"][0] for s in shards]))
    agg["cpu_s_per_accept"] = agg["cpu_s"] / max(1, int((sw == 0).sum()))

    # seed variance across worker blocks
    B = min(blocks, len(shards))
    accs, shares = [], []
    for b in range(B):
        sub = shards[b::B]
        s_w = np.concatenate([s["status_w"] for s in sub])
        s_i = np.concatenate([s["status_i"] for s in sub])
        accs.append(float((s_w == 0).mean()))
        rw = (s_w == 2).sum(); ri = (s_i == 2).sum()
        shares.append(1.0 - ri / rw if rw else np.nan)
    agg["acceptance_blocks"] = accs
    agg["water_share_blocks"] = shares
    agg["acceptance_sd"] = float(np.std(accs, ddof=1)) if B > 1 else np.nan
    agg["water_share_sd"] = float(np.nanstd(shares, ddof=1)) if B > 1 else np.nan
    return agg


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tags", nargs="+", required=True)
    p.add_argument("--blocks", type=int, default=3)
    p.add_argument("--out", default=None)
    p.add_argument("--codraw", action="store_true")
    args = p.parse_args(argv)

    res = {}
    for t in args.tags:
        res[t] = cell_stats(load(t), args.blocks)

    print(f"{'cell':>14s}{'water%':>8s}{'+-':>5s}{'accept':>8s}{'+-':>5s}{'acc|win':>8s}"
          f"{'empty':>7s}{'n':>6s}{'pool':>7s}{'lcc_w':>7s}{'lcc_inf':>8s}{'reach':>7s}"
          f"{'ncomp':>6s}{'cap':>6s}{'capsprd':>8s}{'p95hop':>7s}{'maxhop':>7s}{'s/acc':>7s}")
    print("-"*126)
    for t, a in res.items():
        print(f"{t.split('_',1)[-1]:>14s}{a['water_share']*100:>8.1f}"
              f"{a['water_share_sd']*100:>5.1f}{a['acceptance']*100:>8.2f}"
              f"{a['acceptance_sd']*100:>5.2f}{a['acceptance_of_nonempty']*100:>8.2f}"
              f"{a['empty_window']*100:>7.1f}{a['nsub']:>6.0f}{a['pool']:>7.0f}"
              f"{a['lcc_w']:>7.3f}{a['lcc_i']:>8.3f}{a['reach_w']:>7.3f}"
              f"{a['ncomp_w']:>6.1f}{a['cap_median']:>6.0f}"
              f"{(a.get('capspread') if np.isfinite(a.get('capspread', np.nan)) else 0):>8.2f}"
              f"{a['hop_p95']:>7.0f}"
              f"{a['hop_longest']:>7.0f}{a['cpu_s_per_accept']:>7.3f}")

    if args.codraw:
        print(f"\nco-draw P(both drawn | both in window), by separation band")
        print(f"{'cell':>16s}" + "".join(f"{b:>10s}" for b in BAND_LAB))
        for t, a in res.items():
            row = "".join(("%10s" % ("-" if not np.isfinite(v) else f"{v*100:.2f}%"))
                          for v in a["codraw"])
            print(f"{t.split('_',1)[-1]:>16s}{row}")
        print(f"\nlabelled-pair coverage (reachable / drawn, accepted examples)")
        print(f"{'cell':>16s}" + "".join(f"{b:>10s}" for b in BAND_LAB))
        for t, a in res.items():
            row = "".join(("%10s" % ("-" if not np.isfinite(v) else f"{v*100:.1f}%"))
                          for v in a["coverage"])
            print(f"{t.split('_',1)[-1]:>16s}{row}")

    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=2, default=float))
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
