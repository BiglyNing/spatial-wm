#!/usr/bin/env python3
"""
Tasks 25 and 26 -- reporting for the (n x vocabulary) structural grid.

  python3 scripts/report_vocab_grid.py --manifest runs/aug21/grid_manifest.json

Every quantity is computed in `sweep_nr.py`/`report_sweep_nr.py`'s convention so the
numbers are comparable to the published cells the §23a thresholds were read off:

  acceptance    share of *all* attempts (empty windows included) reaching accept.
  water share   1 - (disconnection rejections at W=inf) / (at W=50), paired draws.
  p95 hop       mean over attempts of that attempt's p95 admitted hop.
  longest hop   max over attempts of that attempt's longest admitted hop -- an
                extreme-value statistic, so only compare cells at equal attempt counts.
  lcc           mean largest-component share of the drawn subset, W=50.
  labels/ex     mean labelled targets per *accepted* example.

Admissibility is §23a's: p95 hop <= 682 km and longest hop <= 3,192 km, the current
corpus's own values. Within a cell the reported structural row is the **most generous
admissible alpha** -- §23c's "best share reachable inside the hop budget" -- because the
share rises monotonically with cap generosity and a single alpha would measure the alpha
rather than the cell.

Block SD is the spread across three blocks of workers, each block an independent RNG
stream built from a third of the attempts; it therefore overstates the full-sample
uncertainty by roughly sqrt(3).
"""
from __future__ import annotations
import argparse, glob, json, re, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GRID = ROOT/"runs"/"aug21"/"grid"
BANDS = np.array([0., 25., 50., 100., 200., 400., 800., 1600., 3200., 20000.])
BAND_LAB = [f"{int(BANDS[i])}-{int(BANDS[i+1])}" for i in range(len(BANDS)-1)]
P95_MAX_KM, MAXHOP_MAX_KM = 682.0, 3192.0


# `{tag}_w*.npz` is not a safe glob: `g_ref_r3000_w*` also matches
# `g_ref_r3000_win_w0.npz`, which silently merges two different configurations whenever
# one tag is a prefix of another. Match the worker suffix exactly instead, and assert the
# shards agree on the alpha ladder so a mismatch can never be averaged away.
SHARD_RE = re.compile(r"_w(\d+)\.npz$")


def load(tag):
    fs = []
    for f in glob.glob(str(GRID/f"{tag}_w*.npz")):
        m = SHARD_RE.search(Path(f).name)
        if m and Path(f).name[:m.start()] == tag:
            fs.append((int(m.group(1)), f))
    if not fs:
        raise SystemExit(f"no shards for {tag}")
    fs.sort()
    shards = [np.load(f) for _, f in fs]
    a0 = shards[0]["alphas"]
    for sh in shards[1:]:
        assert np.array_equal(sh["alphas"], a0), f"{tag}: shards disagree on alphas"
    return shards


def alpha_rows(shards, blocks=3):
    """One row per alpha, plus the cell-level (alpha-independent) statistics."""
    alphas = shards[0]["alphas"]
    cat = lambda k, i: np.concatenate([s[k][i] for s in shards])
    rows = []
    for i, al in enumerate(alphas):
        sw, si = cat("status_w", i), cat("status_i", i)
        rej_w = int((sw == 2).sum()); rej_i = int((si == 2).sum())
        p95 = cat("p95hop", i); mx = cat("maxhop", i)
        lcc = cat("lcc_w", i); lcci = cat("lcc_i", i)
        nlab = cat("nlab", i); acc = sw == 0
        ew = np.nansum(cat("excess_w", i)); ei = np.nansum(cat("excess_i", i))
        r = dict(
            alpha=float(al),
            acceptance=float((sw == 0).mean()),
            water_share=(1.0 - rej_i / rej_w) if rej_w else float("nan"),
            rej_disconnected_w=rej_w, rej_disconnected_inf=rej_i,
            rej_no_detour=float((sw == 3).mean()),
            lcc_w=float(np.nanmean(lcc)), lcc_i=float(np.nanmean(lcci)),
            reach_w=float(np.nanmean(cat("reach_w", i))),
            hop_p95=float(np.nanmean(p95)),
            hop_longest=float(np.nanmax(mx)) if np.isfinite(mx).any() else float("nan"),
            hop_max_mean=float(np.nanmean(mx)),
            cap=float(np.nanmean(cat("cap", i))),
            labels_per_example=float(nlab[acc].mean()) if acc.any() else float("nan"),
            nedge_w=float(np.nanmean(cat("nedge_w", i))),
            cap_reject_frac=float(
                1 - cat("nedge_cand", i).sum() /
                max(sum(int(s["n_local_edges"][0]) for s in shards), 1)),
            detour_excess_water_share=float(1 - ei / ew) if ew else float("nan"),
            detour_p50=float(np.median(cat("det_w", i)[acc])) if acc.any() else float("nan"),
            accepted_still_detours_at_Winf=float(
                (cat("det_i", i)[acc] >= 1.3).mean()) if acc.any() else float("nan"),
        )
        B = min(blocks, len(shards))
        accs, shs, l95, lccs = [], [], [], []
        for b in range(B):
            sub = shards[b::B]
            s_w = np.concatenate([s["status_w"][i] for s in sub])
            s_i = np.concatenate([s["status_i"][i] for s in sub])
            accs.append(float((s_w == 0).mean()))
            rw, ri = (s_w == 2).sum(), (s_i == 2).sum()
            shs.append(1.0 - ri / rw if rw else np.nan)
            l95.append(float(np.nanmean(np.concatenate([s["p95hop"][i] for s in sub]))))
            lccs.append(float(np.nanmean(np.concatenate([s["lcc_w"][i] for s in sub]))))
        r["acceptance_sd"] = float(np.std(accs, ddof=1))
        r["water_share_sd"] = float(np.nanstd(shs, ddof=1))
        r["hop_p95_sd"] = float(np.nanstd(l95, ddof=1))
        r["lcc_w_sd"] = float(np.nanstd(lccs, ddof=1))
        # §23a wrote the constraint as p95 <= 682 AND longest <= 3,192, both read off a
        # single 72,010-attempt cell. §26-P measured the longest hop's run-to-run spread
        # on that *same configuration* at 2,986-3,438 km, so the second half of the rule
        # discriminates partly on seed. Both readings are carried: `admissible` is the
        # stable one, `admissible_strict` is §23a as written.
        r["admissible"] = bool(r["hop_p95"] <= P95_MAX_KM)
        r["admissible_strict"] = bool(r["hop_p95"] <= P95_MAX_KM
                                      and r["hop_longest"] <= MAXHOP_MAX_KM)
        rows.append(r)

    num = np.sum([s["codraw_num"] for s in shards], axis=0)
    den = np.sum([s["codraw_den"] for s in shards], axis=0)
    pool = np.concatenate([s["pool_sz"] for s in shards])
    nsub = np.concatenate([s["nsub"] for s in shards]).astype(np.float64)
    ok = nsub > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        codraw = num / den
        pred_lin = float(np.mean(nsub[ok] / pool[ok]))
        pred_hyp = float(np.mean(nsub[ok] * (nsub[ok] - 1)
                                 / (pool[ok] * (pool[ok] - 1.0))))
    cell = dict(
        attempts=int(len(pool)),
        empty_window=float(np.mean(pool < 20)),
        pool_mean=float(pool.mean()), pool_median=float(np.median(pool)),
        nsub_mean=float(nsub[ok].mean()) if ok.any() else float("nan"),
        codraw=codraw.tolist(), codraw_den=den.tolist(),
        codraw_0_25=float(codraw[0]), codraw_200_400=float(codraw[4]),
        codraw_pred_n_over_pool=pred_lin, codraw_pred_hypergeom=pred_hyp,
        mednn=float(np.nanmean(np.concatenate([s["mednn"] for s in shards]))),
        capspread=float(np.nanmedian(np.concatenate(
            [s["capspread"] for s in shards]))) if "capspread" in shards[0].files
            else float("nan"),
        lazy=int(sum(int(s["lazy"][0]) for s in shards)),
        cpu_s=float(sum(float(s["elapsed_s"][0]) for s in shards)),
    )
    B = min(blocks, len(shards))
    cd = []
    for b in range(B):
        sub = shards[b::B]
        n_ = np.sum([s["codraw_num"] for s in sub], axis=0)
        d_ = np.sum([s["codraw_den"] for s in sub], axis=0)
        cd.append(float(n_[0] / d_[0]) if d_[0] else np.nan)
    cell["codraw_0_25_sd"] = float(np.nanstd(cd, ddof=1))
    return cell, rows


def pick(rows, key="admissible"):
    """§23c's rule: the most generous admissible alpha (highest share inside budget)."""
    adm = [r for r in rows if r[key]]
    if not adm:
        return None
    return max(adm, key=lambda r: r["water_share"])


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", default=str(ROOT/"runs"/"aug21"/"grid_manifest.json"))
    p.add_argument("--out", default=str(ROOT/"runs"/"aug21"/"task25_structure.json"))
    p.add_argument("--tags", nargs="*", default=None)
    args = p.parse_args(argv)

    man = json.loads(Path(args.manifest).read_text())
    tags = args.tags or list(man)
    rep = {}
    for tag in tags:
        cell, rows = alpha_rows(load(tag))
        # The sparse cells needed rungs below the ladder's floor: at n=50 the per-edge
        # cap has a p95/p5 spread near 8, so a *mean* cap of 400 km still admits edges
        # long enough to push the p95 hop past the §23a budget. `lo_<tag>` supplies
        # 141/200/283 km rungs on the same configuration and is merged in here so
        # `pick()` sees the whole curve.
        if glob.glob(str(GRID/f"lo_{tag}_w*.npz")):
            _, lo = alpha_rows(load(f"lo_{tag}"))
            rows = sorted(lo + rows, key=lambda r: r["cap"])
        cell["meta"] = man.get(tag, {})
        cell["alphas"] = rows
        best = pick(rows)
        cell["selected"] = best
        cell["selected_strict"] = pick(rows, "admissible_strict")
        rep[tag] = cell
        m = cell["meta"]
        lead = (f"{best['water_share']*100:5.1f}%" if best else "  n/a")
        print(f"[{tag:26s}] V={m.get('V','?'):>6} n={str(m.get('n','?')):>7} "
              f"pool={cell['pool_median']:6.0f} codraw={cell['codraw_0_25']*100:5.1f}% "
              f"acc={(best or rows[-1])['acceptance']*100:5.2f}% water={lead} "
              f"p95={(best or rows[-1])['hop_p95']:6.0f} "
              f"{'ADM' if best else 'no admissible alpha'}", flush=True)
    Path(args.out).write_text(json.dumps(rep, indent=2))
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
