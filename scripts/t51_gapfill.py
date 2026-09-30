#!/usr/bin/env python3
"""
Task 51 -- the four items the first pass did not produce.

An audit of the brief against the artifacts found five gaps. One (the T7/T8 coherence
sweep) is filled by `task46_a2_coherence.py --extra`, which already existed. The other
four are here.

  barrier    The brief specifies barrier status as "pairs whose great-circle path crosses
             water vs not". The first pass substituted SAME-LANDMASS, on the grounds that
             the wet cache is only precomputed inside 3,000 km (§13). That was too
             cautious: measured, the cache answers 100.0% of sampled sub-3,000 km pairs at
             12 us each, so the real variable costs about ten seconds. Same-landmass and
             "crosses water" are not the same question -- two cities on one landmass can
             still have a sea crossing on the straight line between them, and 40.7% of
             sub-3,000 km pairs cross water at all. Restricted to bands under 3,000 km,
             which is where the cache is exact; beyond that the cache would have to
             compute misses and the answer would no longer be free.

  residuals  Residual-vs-geographic-distance plots. Listed under Block A DIAGNOSTICS and
             not produced. They are the check that the 40-knot step basis has actually
             absorbed the distance dependence rather than leaving structure in the
             residual for another family to pick up.

  scree      c1's disparity-against-output-dimension scree plot. The numbers were
             produced; the figure the brief asks for was not.

  loss       Final HELD-OUT loss. The brief asks for "final train and held-out loss
             values"; the first pass reported only `train_loss`. `history.json` has
             carried `seenwin_eval_mse`, `heldwin_eval_mse`, both `*_eval_rmse_log_km`
             and both `*_eval_spearman` at every eval step all along.

  python3 scripts/t51_gapfill.py barrier
  python3 scripts/t51_gapfill.py residuals
  python3 scripts/t51_gapfill.py scree
  python3 scripts/t51_gapfill.py loss
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                        # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from swm import frames as F                                            # noqa: E402
from swm.cities import CityIndex                                       # noqa: E402
from swm.locks import single_writer, write_json_guarded                # noqa: E402
from t51_blockA import (BAND_NAMES, DESIGN, TALLY, Gram, build_features,  # noqa: E402
                        families, partials, rankit, similarity)
from t51_blockC import get_table                                       # noqa: E402
from task45_stage0 import CACHE, FRAME, RUNS                           # noqa: E402

OUT = ROOT / "runs" / "sep04"
FIG = OUT / "t51_figs"
LADDER = ["ck_t39_d64_transformer_seed0", "T1_global", "T3_charts", "T6_random",
          "ck_untrained"]
NICE = {"ck_t39_d64_transformer_seed0": "model (t39_d64 s0)", "T1_global": "T1 global",
        "T3_charts": "T3 charts", "T6_random": "T6 random",
        "ck_untrained": "untrained"}
W_KM = 50.0                       # the corpus's own water budget


# ------------------------------------------------------------------ barrier
def wet_for(idx, i, j):
    """Longest single over-water crossing on the great-circle path, km, per pair."""
    from swm.geo import WaterMask, WetCache
    w = WaterMask.load_or_build(ROOT / "data" / "raw", CACHE, "50m")
    local = Path("/tmp/rnx2bc_swm/wet_50m.sqlite")
    p = local if local.exists() else CACHE / "wet_50m.sqlite"
    c = WetCache.for_frame(p, w, idx, CACHE)
    c.readonly = True             # never let an analysis pass write the shared cache
    gid = idx.df["global_id"].to_numpy(np.int64)
    out = np.empty(len(i))
    for k in range(len(i)):
        out[k] = c.get(int(gid[i[k]]), int(gid[j[k]]))[2]
    return out, float(c.hit_rate), str(p), w.hash


def cmd_barrier(a):
    idx = CityIndex.load(CACHE / FRAME)
    d = dict(np.load(DESIGN))
    tz = np.load(TALLY / f"tally_{a.group}.npz")
    tally = {k: tz[k] for k in ("win", "lab", "path", "win_deg", "lab_deg", "path_deg")}
    man = json.loads((TALLY / "manifest.json").read_text())
    E, label, sha = get_table(a.table)
    E = np.asarray(E, dtype=float)

    rec = {"task": 51, "block": "A", "unit": "barrier_real", "schema": "t51.a.barrier.v1",
           "table": a.table, "checkpoint": label, "sha256": sha,
           "tally_group": a.group,
           "tally_accepted_examples": man["accepted_total"][a.group],
           "definition": "wet_max_km = longest single over-water crossing on the "
                         "great-circle path, from the production WetCache under the "
                         "50m mask; 'crosses water' is wet_max_km > 0",
           "scope": "bands under 3,000 km only -- the cache is exact there (hit rate "
                    "recorded); beyond 3,000 km it would have to compute misses",
           "w_km_reference": W_KM, "bands": {},
           "host": os.uname().nodename, "written": time.strftime("%F %T")}
    dest = OUT / "t51_a_barrier" / f"{a.table}__{a.group}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)

    for bi, bname in enumerate(BAND_NAMES):
        if bi >= 5:                       # 3000+ is out of the cache's exact range
            continue
        sel = np.nonzero(d["band_0"] == bi)[0]
        if len(sel) < 2000:
            continue
        cols, i, j, gc, fin, win, lab, pth = build_features(d, sel, 0, tally)
        t0 = time.time()
        wet, hit, path, whash = wet_for(idx, i, j)
        y = rankit(similarity(E, i, j, "cosine"))
        # the real barrier family replaces the landmass proxy
        cols = {k: v for k, v in cols.items() if not k.startswith("barr_")}
        cols["barr_crosses_water"] = (wet > 0).astype(float)
        cols["barr_wet_max_rank"] = rankit(wet)
        cols["barr_over_budget"] = (wet > W_KM).astype(float)
        blk = {"n_pairs": int(len(sel)),
               "wet_lookup_seconds": round(time.time() - t0, 1),
               "wet_cache": path, "wet_cache_hit_rate": hit, "water_sha256": whash[:16],
               "frac_crosses_water": float((wet > 0).mean()),
               "frac_over_w_budget": float((wet > W_KM).mean()),
               "median_wet_max_km_given_crossing": (float(np.median(wet[wet > 0]))
                                                    if (wet > 0).any() else None),
               "frac_same_landmass": float(d["same_landmass_0"][sel].mean()),
               "all": partials(cols, y)}
        # the disagreement the substitution was hiding
        sl = d["same_landmass_0"][sel].astype(bool)
        cw = wet > 0
        blk["cross_tab"] = {
            "same_landmass_and_crosses_water": int((sl & cw).sum()),
            "same_landmass_no_crossing": int((sl & ~cw).sum()),
            "diff_landmass_and_crosses_water": int((~sl & cw).sum()),
            "diff_landmass_no_crossing": int((~sl & ~cw).sum())}
        for tag, m in (("crosses_water", cw), ("no_crossing", ~cw),
                       ("over_w_budget", wet > W_KM)):
            if m.sum() < 2000:
                continue
            sub = {k: v[m] for k, v in cols.items() if not k.startswith("barr_")}
            blk[f"stratum_{tag}"] = {"n": int(m.sum()),
                                     "mean_cosine": float(similarity(E, i[m], j[m],
                                                                     "cosine").mean()),
                                     **partials(sub, y[m])}
        rec["bands"][bname] = blk
        print(f"  {a.table:30s} {bname:9s} crosses {blk['frac_crosses_water']:.3f} "
              f"(landmass proxy would say {1-blk['frac_same_landmass']:.3f}) "
              f"BARR partial {blk['all']['partial_R2']['BARRIER']:+.4f}", flush=True)
        rec["complete"] = False
        with single_writer(dest):
            write_json_guarded(dest, rec)
    rec["complete"] = True
    with single_writer(dest):
        write_json_guarded(dest, rec)
    print(f"wrote {dest}")
    return 0


# ------------------------------------------------------------------ residuals
def cmd_residuals(a):
    """Residual of the full multivariate fit against geographic distance, per band.

    If the 40-knot basis has done its job the residual is flat in km; a trend would mean
    distance dependence is left over for another family to absorb, which is exactly the
    failure mode the T1 control flagged in §47b."""
    d = dict(np.load(DESIGN))
    tz = np.load(TALLY / "tally_ALL.npz")
    tally = {k: tz[k] for k in ("win", "lab", "path", "win_deg", "lab_deg", "path_deg")}
    FIG.mkdir(parents=True, exist_ok=True)
    rec = {"task": 51, "block": "A", "unit": "residuals", "schema": "t51.a.resid.v1",
           "tables": {}, "host": os.uname().nodename, "written": time.strftime("%F %T")}
    fig, axes = plt.subplots(len(LADDER), len(BAND_NAMES),
                             figsize=(2.5 * len(BAND_NAMES), 1.9 * len(LADDER)),
                             squeeze=False)
    for r, name in enumerate(LADDER):
        E, label, _ = get_table(name)
        E = np.asarray(E, dtype=float)
        rec["tables"][name] = {"checkpoint": label, "bands": {}}
        for c, bname in enumerate(BAND_NAMES):
            sel = np.nonzero(d["band_0"] == c)[0]
            cols, i, j, gc, *_ = build_features(d, sel, 0, tally)
            y = rankit(similarity(E, i, j, "cosine"))
            names = list(cols)
            X = np.column_stack([cols[k] for k in names])
            X = np.c_[X, np.ones(len(X))]
            beta, *_ = np.linalg.lstsq(X, y, rcond=None)
            res = y - X @ beta
            # THE BIN COUNT HAS TO EXCEED THE BASIS RESOLUTION, or this diagnostic is
            # an identity rather than a measurement. The geography family is a 40-knot
            # step basis at the 2.5% quantiles of gc, so OLS can set a free level inside
            # each of those 40 intervals and the residual mean is exactly zero in every
            # one of them -- and therefore in any union of them. A first pass binned at
            # the 5% quantiles, i.e. two knot intervals per bin, and produced 0.000 in
            # all 30 cells including T6. That is the basis reproducing itself, not the
            # fit being clean. NBIN = 200 puts five bins inside each knot interval, so a
            # trend the step basis cannot represent has somewhere to show up.
            NBIN = 200
            q = np.quantile(gc, np.linspace(0, 1, NBIN + 1))
            q[-1] += 1e-6
            b = np.clip(np.searchsorted(q, gc, side="right") - 1, 0, NBIN - 1)
            mid = np.array([gc[b == k].mean() if (b == k).any() else np.nan
                            for k in range(NBIN)])
            mu = np.array([res[b == k].mean() if (b == k).any() else np.nan
                           for k in range(NBIN)])
            sd = np.array([res[b == k].std() if (b == k).any() else np.nan
                           for k in range(NBIN)])
            # slope of the binned residual on distance, in residual units per 1,000 km
            ok = np.isfinite(mid) & np.isfinite(mu)
            slope = float(np.polyfit(mid[ok], mu[ok], 1)[0] * 1000) if ok.sum() > 2 else None
            rec["tables"][name]["bands"][bname] = {
                "n": int(len(sel)), "n_bins": int(NBIN),
                "geo_basis_knots": int(sum(1 for k in cols if k.startswith("geo_bin"))),
                "resid_sd": float(res.std()),
                "binned_centres_km": [float(x) for x in mid],
                "binned_mean_resid": [float(x) for x in mu],
                "binned_sd_resid": [float(x) for x in sd],
                "max_abs_binned_mean": float(np.nanmax(np.abs(mu))),
                "slope_per_1000km": slope}
            ax = axes[r][c]
            ax.axhline(0, color="0.7", lw=0.8)
            ax.plot(mid, mu, "-", lw=0.9, color="#3b6ea5")
            ax.fill_between(mid, mu - sd, mu + sd, alpha=0.15, color="#3b6ea5")
            lim = max(0.02, 1.8 * float(np.nanmax(np.abs(mu))))
            ax.set_ylim(-lim, lim)
            ax.tick_params(labelsize=6)
            if r == 0:
                ax.set_title(f"{bname} km", fontsize=8)
            if c == 0:
                ax.set_ylabel(NICE[name], fontsize=7)
            ax.text(0.04, 0.06, f"max|μ| {np.nanmax(np.abs(mu)):.3f}",
                    transform=ax.transAxes, fontsize=6)
        print(f"  residuals done: {name}", flush=True)
    fig.suptitle("Block A diagnostic · residual of the full multivariate fit (cosine, "
                 "rank scale) against great-circle distance, 200 bins per band against a "
                 "40-knot geography basis. ±1 sd shaded; note the per-panel y scale.",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "a_residuals_vs_distance.png", dpi=160)
    plt.close(fig)
    with single_writer(OUT / "t51_a_residuals.json"):
        write_json_guarded(OUT / "t51_a_residuals.json", rec)
    print(f"wrote {FIG/'a_residuals_vs_distance.png'}")
    return 0


# ------------------------------------------------------------------ scree
def cmd_scree(a):
    rows = ["T1_global", "T7_redundant", "T8_nonlinear", "T8_hi", "T3_charts",
            "ck_t39_d64_transformer_seed0", "ck_t39_d64_transformer_seed1",
            "ck_t39_d64_transformer_seed2", "ck_t39_d64_pairmlp_seed0",
            "T6_random", "ck_untrained"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    got = 0
    for n in rows:
        p = OUT / "t51_c1" / f"{n}.json"
        if not p.exists():
            continue
        r = json.loads(p.read_text())
        k = r["dims"]
        g = [x["classical"]["disparity_global"] for x in r["rows"]]
        pr = [x["classical"]["disparity_per_region_median"] for x in r["rows"]]
        emph = n in ("T7_redundant", "ck_t39_d64_transformer_seed0", "T1_global")
        st = dict(lw=2.2, ms=5, zorder=3) if emph else dict(lw=1.0, ms=3, alpha=0.55)
        axes[0].plot(k, g, "o-", label=n, **st)
        axes[1].plot(k, pr, "o-", label=n, **st)
        got += 1
    for ax, t in zip(axes, ("global", "per region (median)")):
        ax.set_xlabel("MDS output dimension k")
        ax.set_ylabel("Procrustes disparity")
        ax.set_title(t, fontsize=10)
        ax.set_xscale("log"); ax.set_xticks([2, 3, 4, 6, 10, 20])
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.grid(alpha=0.25)
    axes[1].legend(fontsize=6, ncol=2)
    fig.suptitle("c1 · MDS output-dimension scree. T7 (PR 6.79) falls sharply to k≈6 and "
                 "flattens — the signature of a binding dimension constraint. The trained "
                 "tables are flat globally and rise per region: for them, 3 output "
                 "dimensions were never the constraint.", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "c1_mds_scree.png", dpi=160)
    plt.close(fig)
    print(f"wrote {FIG/'c1_mds_scree.png'} ({got} tables)")
    return 0


# ------------------------------------------------------------------ loss
def cmd_loss(a):
    """Final train AND held-out loss. `history.json` has carried both all along."""
    out = {"task": 51, "block": "D", "unit": "final_losses", "schema": "t51.d.loss.v1",
           "note": "eval_mse is the loss on the frozen exam in NORMALISED label units "
                   "(the training objective's own scale); rmse_log_km is the same "
                   "quantity back in natural-log km. Both are read from history.json "
                   "unchanged.", "seeds": {},
           "host": os.uname().nodename, "written": time.strftime("%F %T")}
    for s in (0, 1, 2):
        rd = RUNS / f"t39_d64_transformer_seed{s}"
        h = json.loads((rd / "history.json").read_text())
        tl = [e for e in h if "train_loss" in e]
        ev = [e for e in h if "seenwin_eval_mse" in e]
        last = ev[-1]
        out["seeds"][str(s)] = {
            "final_step": tl[-1]["step"], "final_train_loss": tl[-1]["train_loss"],
            "eval_step": last["step"],
            "seenwin_eval_mse": last["seenwin_eval_mse"],
            "heldwin_eval_mse": last["heldwin_eval_mse"],
            "seenwin_eval_rmse_log_km": last["seenwin_eval_rmse_log_km"],
            "heldwin_eval_rmse_log_km": last["heldwin_eval_rmse_log_km"],
            "seenwin_eval_spearman": last["seenwin_eval_spearman"],
            "heldwin_eval_spearman": last["heldwin_eval_spearman"],
            "n_eval_points": len(ev)}
    for k in ("final_train_loss", "seenwin_eval_mse", "heldwin_eval_mse",
              "seenwin_eval_rmse_log_km", "heldwin_eval_rmse_log_km"):
        v = [out["seeds"][str(s)][k] for s in (0, 1, 2)]
        out[k] = {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)),
                  "per_seed": v}
        print(f"  {k:28s} {np.mean(v):.6f} ± {np.std(v, ddof=1):.6f}")
    # the generalisation gap, which is what the pair of numbers is for
    out["heldout_minus_seen_eval_mse"] = out["heldwin_eval_mse"]["mean"] - \
        out["seenwin_eval_mse"]["mean"]
    out["complete"] = True
    dest = OUT / "t51_d_final_losses.json"
    with single_writer(dest):
        write_json_guarded(dest, out)
    print(f"wrote {dest}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("barrier")
    p.add_argument("--table", default="ck_t39_d64_transformer_seed0")
    p.add_argument("--group", default="ALL", choices=["ALL", "A", "B"])
    p.set_defaults(fn=cmd_barrier)
    sub.add_parser("residuals").set_defaults(fn=cmd_residuals)
    sub.add_parser("scree").set_defaults(fn=cmd_scree)
    sub.add_parser("loss").set_defaults(fn=cmd_loss)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
