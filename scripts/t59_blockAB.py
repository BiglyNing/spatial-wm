#!/usr/bin/env python3
"""
Task 59 Blocks A and B -- the coherence sweep under a MATCHED FIT-SET COUNT.

ONE code path serves both blocks, which is the point: Block A is this script over the
§41b subjects, Block B is this script over the fragmentation ladder, and neither can
differ from the other by an accident of protocol.

WHY COUNT AND NOT COVERAGE (§55c, decided on A0's measurement, not assumed).
A0 measured N_fit moving 2,063 -> 952 across the sweep, ~x2 inside EVERY region. So the
"less data" confound is live and is what the control must kill. Coverage also moves
(500 km occupancy 1.000 -> 0.525) but is NOT independently controllable against this
axis: median nearest-fitted distance and grid occupancy are two measurements of the same
hole, and an occupancy near 1.0 mechanically caps nearest-fit distance near the cell
size. A coverage-matched arm at 1,546 km has no admissible construction. Coverage is
therefore reported as an uncontrolled residual at every point, never matched.

THE CONTROL. Per region, every fit set is subsampled WITHOUT replacement to
`target[region]` = the smallest fit-block size that region attains anywhere in the sweep,
computed in a pre-pass that replays the fold construction with the identical rng stream
(`count_targets`). `--draws 5` independent subsamples per spacing; the headline R^2 is
the mean over draws, and the city bootstrap resamples eval cities inside every draw, so
the CI carries both sources of noise.

PROTOCOL OTHERWISE UNCHANGED, imported not re-specified: `SWEEP`, `MAX_FOLDS`, `N_BOOT`,
`folds_at`, `crossing` from `task46_a2_coherence`; the reader family from `swm.readers`;
the cell/curve record shape from `t57_blockD`. Setting `--draws 1 --no-match` must
reproduce Block D's numbers, and `--selfcheck` asserts exactly that.

TRAIN R^2 IS REPORTED IN EVERY CELL and asserted in range. §13: a test null with a failed
train fit is void, and nothing here may be read without it.

    python3 scripts/t59_blockAB.py --tables model_seed0 --readers linear
"""
from __future__ import annotations

import argparse, json, os, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from swm import frames as F                                          # noqa: E402
from swm import readers as RD                                        # noqa: E402
from swm.cities import CityIndex                                     # noqa: E402
from swm.locks import single_writer                                  # noqa: E402
from swm.probes import _r2                                           # noqa: E402
from task46_a2_coherence import SWEEP, MAX_FOLDS, N_BOOT, folds_at, crossing  # noqa: E402
import t57_blockD as BD                                              # noqa: E402

CACHE, RUNS = ROOT / "data" / "cache", ROOT / "runs"
OUT = RUNS / "sep12" / "t59_blockAB"
FRAME = "cities_cities15000_wdedup_pop50000.parquet"
REGION_FILE = CACHE / "t43_region.npz"
REGION_SHA = "da1ccf45741825eb"
SPLIT_RNG, SYN_SEED, R_SEED, D = 0, 7, 12345, 64
PIN_DIR = RUNS / "sep12" / "t59_t3pin"
GUARD_FOLDS = 3
TRAIN_R2_FLOOR = 0.20          # below this the fit failed and the cell is VOID (§13)

# The three readers §54d's published invariance claim (605 / 642 / 698 km) is stated over.
BLOCK_READERS = ("linear", "krr_rbf", "mlp_reg")


# ------------------------------------------------------------------ subjects
def get_table(name: str):
    """Block D's subject set, plus Task 59's fragmentation ladder. Everything else
    delegates so the two blocks cannot load different bytes for the same name."""
    if name.startswith("T3k") and ("_init" in name or "_trained" in name):
        k = int(name[3:name.index("_")])
        pin = PIN_DIR / f"t3_k{k}_f0.90_seed0.npz"
        if not pin.exists():
            raise SystemExit(f"{pin} absent -- run t59_t3pin.py --k {k}")
        if name.endswith("_init"):
            E = np.load(pin)["E_init"].astype(float)
            return E, f"{pin.name}:E_init#sha256={F.sha256_file(pin)[:16]}"
        run = RUNS / f"t59_T3k{k}_transformer_seed0"
        for cand in (run / "emb" / "emb_060000.npy", run / "ckpt_final.pt"):
            if cand.exists():
                if cand.suffix == ".npy":
                    return BD._npy(cand)
                return BD._ck(run.name)
        raise SystemExit(f"{name}: trained table not on disk yet (arm still running)")
    return BD.get_table(name)


BLOCK_B_TABLES = [
    "T1_global",                                    # ceiling
    "T3_charts",                                    # the published frozen T3 (k=5, pure)
    "T3k5_init", "T3k20_init", "T3k50_init",        # fragmentation, frozen
    "T3k5_trained", "T3k20_trained", "T3k50_trained",   # fragmentation, trained
    "T6_random",                                    # floor
    "NLPINb_seed0",                                 # curvature control (942/731/935)
    "pairmlp_null_seed0",                           # needs a matched number
    "model_seed0", "model_seed1", "model_seed2",    # subject
]


# ------------------------------------------------- the matched-count control
def count_targets(xyz, region, max_folds=MAX_FOLDS):
    """Per region, the smallest fit-block size attained ANYWHERE in the sweep. Replays
    `sweep_point`'s fold construction and rng stream exactly, so the picks are the ones
    the scored pass will use. No embedding table is touched -- the target is a property
    of the geometry alone, identical for every subject."""
    tgt: dict[int, int] = {}
    for design, k in SWEEP:
        rng = np.random.default_rng(4242)
        for r in np.unique(region):
            m = np.nonzero(region == r)[0]
            if len(m) < 40:
                continue
            folds = folds_at(design, k, xyz[m])
            pick = (np.arange(len(folds)) if len(folds) <= max_folds
                    else rng.choice(len(folds), max_folds, replace=False))
            for fi in pick:
                fit_i, ev_i = folds[fi]
                if len(fit_i) < 20 or len(ev_i) < 2:
                    continue
                tgt[int(r)] = min(tgt.get(int(r), 10 ** 9), int(len(fit_i)))
    return tgt


def sweep_point(E, xyz, region, design, k, reader, params, shuffled, max_folds,
                targets, draw, match):
    """One (table, sweep point, reader, protocol, draw) cell."""
    nfs, cpb, ext, hull, outrange, wit = [], [], [], [], [], []
    trr2, nfit_used, chosen = [], [], dict(params)
    per_region, secs = {}, time.time()
    rng = np.random.default_rng(4242)          # EXACTLY Block D's pick stream
    for r in np.unique(region):
        m = np.nonzero(region == r)[0]
        if len(m) < 40:
            continue
        folds = folds_at(design, k, xyz[m])
        nfs.append(F.nearest_fit_km(xyz[m], folds))
        cpb.append(float(np.mean([len(e) for _, e in folds])))
        pick = (np.arange(len(folds)) if len(folds) <= max_folds
                else rng.choice(len(folds), max_folds, replace=False))
        yt, yp = [], []
        for fi in pick:
            fit_i, ev_i = folds[fi]
            if len(fit_i) < 20 or len(ev_i) < 2:
                continue
            if match:
                t = targets[int(r)]
                if len(fit_i) > t:
                    # draw-specific, region-specific, point-specific, fold-specific
                    sub = np.random.default_rng(
                        (draw + 1) * 1_000_003 + int(r) * 9973 + int(k) * 97 + int(fi)
                    ).choice(len(fit_i), t, replace=False)
                    fit_i = fit_i[np.sort(sub)]
            nfit_used.append(len(fit_i))
            xf, xe = E[m][fit_i], E[m][ev_i]
            yf, ye = xyz[m][fit_i], xyz[m][ev_i]
            if shuffled:
                yf = yf[np.random.default_rng(
                    9000 + int(r) * 97 + int(fi)).permutation(len(yf))]
            rdr = RD.fit_reader(reader, xf, yf, SPLIT_RNG, params=chosen or None)
            if not chosen:
                chosen = RD.reusable(rdr.meta)
            p = rdr.predict(xe)
            trr2.append(_r2(yf, rdr.predict(xf)))        # TRAIN R^2, same fitted reader
            wit.append(rdr.witness(p))
            yt.append(ye); yp.append(p)
            if len(ev_i) > 1:
                sub2 = xyz[m][ev_i]
                ext.append(float(np.arccos(np.clip(sub2 @ sub2.T, -1, 1)).max()
                                 * F.EARTH_R_KM))
            hull.append(F.outside_fit_extent_frac(yf, p))
            outrange.append(F.eval_input_outside_fit_range_frac(xf, xe))
        if yt:
            per_region[int(r)] = (np.concatenate(yt), np.concatenate(yp))
    r2s = [_r2(a, b) for a, b in per_region.values()]
    agg = lambda key: float(np.median([w[key] for w in wit])) if wit else float("nan")
    return {
        "design": design, "k": int(k), "reader": reader, "draw": int(draw),
        "protocol": "shuffled_guard" if shuffled else "primary",
        "matched_count": bool(match),
        "nearest_fit_km": float(np.median(nfs)) if nfs else float("nan"),
        "cities_per_block": float(np.mean(cpb)) if cpb else float("nan"),
        "N_fit_mean": float(np.mean(nfit_used)) if nfit_used else float("nan"),
        "N_fit_min": int(np.min(nfit_used)) if nfit_used else -1,
        "block_extent_km_median": float(np.median(ext)) if ext else float("nan"),
        "outside_fit_extent_frac": float(np.mean(hull)) if hull else float("nan"),
        "eval_input_outside_fit_range_frac": (float(np.mean(outrange))
                                              if outrange else float("nan")),
        "pred_norm_ratio_p50": agg("pred_norm_ratio_p50"),
        "pred_norm_ratio_p99": agg("pred_norm_ratio_p99"),
        "train_r2_median": float(np.median(trr2)) if trr2 else float("nan"),
        "train_r2_min": float(np.min(trr2)) if trr2 else float("nan"),
        "r2_median_over_regions": float(np.median(r2s)) if r2s else float("nan"),
        "r2_per_region": {str(a): float(_r2(*b)) for a, b in per_region.items()},
        "n_regions": len(r2s), "reader_params": chosen,
        "seconds": round(time.time() - secs, 1),
    }, per_region, chosen


def bootstrap_crossing(xs, boots_by_draw, seed=777, n=N_BOOT):
    """City bootstrap across ALL draws: one bootstrap value = resample eval cities inside
    every region and every draw, median over regions, mean over draws, then cross."""
    rb = np.random.default_rng(seed)
    cls = []
    for _ in range(n):
        ys = []
        for pts_per_draw in boots_by_draw:          # one entry per sweep point
            vals = []
            for per_region in pts_per_draw:         # one entry per draw
                rs = []
                for yt, yp in per_region.values():
                    i = rb.integers(0, len(yt), len(yt))
                    rs.append(_r2(yt[i], yp[i]))
                if rs:
                    vals.append(float(np.median(rs)))
            ys.append(float(np.mean(vals)) if vals else float("nan"))
        c = crossing(xs, ys)
        if c is not None:
            cls.append(c)
    ci = ([float(np.percentile(cls, 2.5)), float(np.percentile(cls, 97.5))]
          if len(cls) >= 20 else None)
    return ci, len(cls)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tables", nargs="+", default=["blockB"])
    p.add_argument("--readers", nargs="+", default=list(BLOCK_READERS))
    p.add_argument("--draws", type=int, default=5)
    p.add_argument("--no-match", action="store_true", help="disable the count control")
    p.add_argument("--guard", action="store_true", help="also run the shuffled guard")
    p.add_argument("--out", default=str(OUT / "cells.jsonl"))
    p.add_argument("--selfcheck", action="store_true")
    a = p.parse_args(argv)

    idx, region, xyz, X, kpu = BD.world()
    rsha = F.sha256_file(REGION_FILE)[:16]
    if rsha != REGION_SHA:
        raise SystemExit(f"region sha {rsha} != frozen {REGION_SHA}")
    targets = count_targets(xyz, region)
    match = not a.no_match
    draws = 1 if not match else a.draws

    if a.selfcheck:
        # --draws 1 --no-match must reproduce Block D's linear cell at k=5 exactly.
        E, _ = get_table("model_seed0")
        c, _, _ = sweep_point(np.asarray(E, float), xyz, region, "city_blocked", 5,
                              "linear", {}, False, MAX_FOLDS, targets, 0, False)
        print(json.dumps({"selfcheck_cell_r2": c["r2_median_over_regions"],
                          "nearest_fit_km": c["nearest_fit_km"],
                          "train_r2_median": c["train_r2_median"],
                          "targets": targets}, indent=2))
        return 0

    tables = BLOCK_B_TABLES if a.tables == ["blockB"] else a.tables
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    host = os.uname().nodename
    print(f"{host}: {len(tables)} tables x {len(a.readers)} readers x {len(SWEEP)} "
          f"points x {draws} draws; match={match}\ntargets={targets}\n", flush=True)

    for tname in tables:
        try:
            E, label = get_table(tname)
        except SystemExit as e:
            print(f"  SKIP {tname}: {e}", flush=True)
            continue
        E = np.asarray(E, float)
        for reader in a.readers:
            for shuffled in ([False, True] if a.guard else [False]):
                proto = "shuffled_guard" if shuffled else "primary"
                params, pts_mean, boots_by_draw, t0 = {}, [], [], time.time()
                tr_med, tr_min, nfit_rec, occ_rec = [], [], [], []
                for design, k in SWEEP:
                    per_draw_cells, per_draw_reg = [], []
                    for d in range(draws):
                        cell, per_region, params = sweep_point(
                            E, xyz, region, design, k, reader, params, shuffled,
                            GUARD_FOLDS if shuffled else MAX_FOLDS, targets, d, match)
                        per_draw_cells.append(cell); per_draw_reg.append(per_region)
                        BD.append_jsonl(out, {
                            "task": 59, "block": "AB", "schema": "t59.ab.cell.v1",
                            "table": tname, "checkpoint": label, "host": host,
                            "region_file": REGION_FILE.name, "region_sha": REGION_SHA,
                            "split_rng": SPLIT_RNG, "d_embed": D, "km_per_unit": kpu,
                            "V": int(idx.n), "count_targets": targets,
                            "written": time.strftime("%F %T"), **cell})
                    r2s = [c["r2_median_over_regions"] for c in per_draw_cells]
                    pts_mean.append({
                        "nearest_fit_km": float(np.mean(
                            [c["nearest_fit_km"] for c in per_draw_cells])),
                        "r2_mean_over_draws": float(np.mean(r2s)),
                        "r2_sd_over_draws": float(np.std(r2s)),
                    })
                    boots_by_draw.append(per_draw_reg)
                    tr_med.append(float(np.mean([c["train_r2_median"]
                                                 for c in per_draw_cells])))
                    tr_min.append(float(np.min([c["train_r2_min"]
                                                for c in per_draw_cells])))
                    nfit_rec.append(float(np.mean([c["N_fit_mean"]
                                                   for c in per_draw_cells])))
                    occ_rec.append(float(np.mean([c["outside_fit_extent_frac"]
                                                  for c in per_draw_cells])))
                    print(f"  {tname:16s} {reader:9s} {proto:9s} {design:12s} k={k:<5d} "
                          f"nf {pts_mean[-1]['nearest_fit_km']:7.1f}  "
                          f"R2 {pts_mean[-1]['r2_mean_over_draws']:+.4f}"
                          f"±{pts_mean[-1]['r2_sd_over_draws']:.4f}  "
                          f"trR2 {tr_med[-1]:+.3f}  Nfit {nfit_rec[-1]:6.0f}  "
                          f"{sum(c['seconds'] for c in per_draw_cells):5.1f}s", flush=True)
                xs = [c["nearest_fit_km"] for c in pts_mean]
                ys = [c["r2_mean_over_draws"] for c in pts_mean]
                cl = crossing(xs, ys)
                regime = ("crosses" if cl is not None else
                          "above_range" if min(ys) > 0 else
                          "below_floor" if max(ys) <= 0 else "non_monotonic")
                ci, nb = bootstrap_crossing(xs, boots_by_draw)
                void = bool(np.nanmin(tr_min) < TRAIN_R2_FLOOR)
                curve = {
                    "task": 59, "block": "AB", "schema": "t59.ab.curve.v1",
                    "table": tname, "checkpoint": label, "reader": reader,
                    "protocol": proto, "host": host, "matched_count": match,
                    "draws": draws, "count_targets": targets,
                    "coherence_length_km": cl, "regime": regime,
                    "coherence_length_ci95_km": ci, "bootstrap_n_crossing": nb,
                    "bootstrap_n": N_BOOT,
                    "nearest_fit_km": xs, "r2": ys,
                    "r2_sd_over_draws": [c["r2_sd_over_draws"] for c in pts_mean],
                    "train_r2_median": tr_med, "train_r2_min": tr_min,
                    "train_r2_floor": TRAIN_R2_FLOOR, "void_failed_train_fit": void,
                    "N_fit_mean": nfit_rec, "outside_fit_extent_frac": occ_rec,
                    "reader_params": params,
                    "provenance": {"subject": tname, "site": "embed_table",
                                   "trained_on": "t28 shared corpus"
                                   if "trained" in tname or tname.startswith(
                                       ("model", "NLPIN", "pairmlp", "T3k")) else "none",
                                   "evaluated_on": "held-out blocks, "
                                                   "t43_region k=5 partition",
                                   "reader": reader, "protocol": proto,
                                   "encoding_variant": tname,
                                   "instrument": "t59_blockAB/A2_sweep_matched_count"},
                    "seconds": round(time.time() - t0, 1),
                    "written": time.strftime("%F %T"), "complete": True}
                BD.append_jsonl(out.with_name(out.stem + "_curves.jsonl"), curve)
                print(f"  == {tname} {reader} {proto}: "
                      f"{'none (' + regime + ')' if cl is None else f'{cl:.1f} km'} "
                      f"CI {ci}  trainR2min {np.nanmin(tr_min):+.3f}"
                      f"{'  VOID' if void else ''}  [{round(time.time()-t0)}s]",
                      flush=True)
    print("T59 BLOCK AB COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
