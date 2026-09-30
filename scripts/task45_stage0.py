#!/usr/bin/env python3
"""
Task 45, Stage 0 -- METRIC CALIBRATION GATE.

Why. The transfer metric has never been calibrated. Every cell it has produced is
negative; nobody knows what a positive reads; and §33d established that two code paths
were asking different questions at different scales. So: build embedding tables whose
geometry we *know*, push them through the **production** scoring path, and read off what
each known failure mode scores.

Nothing here scores anything itself. Cells come from `task43_transfer.transfer_matrix`
(one_fit_one) and `transfer_blocked` (four_fit_one); diagonals come from
`swm.probes.run_probe` untouched. `transfer_matrix` was verified bit-identical to
`runs/aug28/t43_transfer.json` after the Task 45 hooks were added.

Tables, all in the same 64-d subspace R (rng 12345), reused by Stage 1:
  T1 global        E = X R^T                       -- one frame, the positive control
  T2 noise ladder  E = X R^T + sigma N(0,1)        -- three sigmas
  T3 charts        E = (Q_r X) R^T                 -- per-region rotation
  T4 charts+offset       + o_r                     -- swept
  T5 charts+scale        * c_r                     -- swept
  T6 random        E ~ N(0,1), row norms matched to the real d64 table

  python3 scripts/task45_stage0.py --list
  python3 scripts/task45_stage0.py --table T1_global
  python3 scripts/task45_stage0.py --collect
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from swm import frames as F                                            # noqa: E402
from swm.cities import CityIndex                                       # noqa: E402
from swm.locks import single_writer, write_json_guarded                # noqa: E402
from swm.probes import (_fit_predict, align_from_fit, blocked_folds,   # noqa: E402
                        run_probe)
from task43_transfer import (CONNECTED, FOLD_NAME, transfer_blocked,   # noqa: E402
                             transfer_matrix)

CACHE, RUNS = ROOT / "data" / "cache", ROOT / "runs"
FRAME = "cities_cities15000_wdedup_pop50000.parquet"
REGION_FILE = CACHE / "t43_region.npz"
OUT_DIR = RUNS / "aug29" / "t45_s0"
SIGMA_FILE = OUT_DIR / "_sigmas.json"
SPLIT_RNG = 0            # the §33 fit/eval permutation, np.random.default_rng(0)
R_SEED = 12345           # the shared subspace draw
SYN_SEED = 7             # synthetic-table noise/rotation draw

# Tables that also get the expensive extras: within-region diagonals under both city-fold
# designs, and the latlon / component_id targets. The sweeps get ecef_abs and
# ecef_centroid_sub only -- they exist to trace a mechanism, not to survey targets.
FULL = {"T1_global", "T2_mid", "T3_charts", "T6_random",
        "ck_t39_d64_seed0", "ck_t39_d64_seed1", "ck_t39_d64_seed2",
        "ck_t43sk_seed0", "ck_t43dr_seed0", "ck_untrained"}

CKPTS = {
    "ck_t39_d64_seed0": ("t39_d64_transformer_seed0", 0),
    "ck_t39_d64_seed1": ("t39_d64_transformer_seed1", 1),
    "ck_t39_d64_seed2": ("t39_d64_transformer_seed2", 2),
    "ck_t43sk_seed0":   ("t43sk_transformer_seed0", 0),
    "ck_t43dr_seed0":   ("t43dr_transformer_seed0", 0),
}

OFFSETS = (0.1, 0.25, 0.5, 1.0, 2.0)
SCALES = (0.1, 0.25, 0.5, 1.0)


def table_names(sig) -> list[str]:
    return (["T1_global"] + [f"T2_{k}" for k in ("hi", "mid", "lo")] + ["T3_charts"]
            + [f"T4_off{o}" for o in OFFSETS] + [f"T5_scale{s}" for s in SCALES]
            + ["T6_random"] + sorted(CKPTS) + ["ck_untrained"])


# --------------------------------------------------------------------------
# world
# --------------------------------------------------------------------------

# Task 48: the ladder is a DIFFERENT INSTRUMENT at every width. R is (d, 3), so every
# synthetic table is built in d dimensions, and T6 matches row norms to that width's
# trained table. `d` therefore has to be a parameter, not the literal 64 this was written
# with. The default stays 64 and the d=64 path is bit-identical to Task 45 Stage 0 --
# that identity is Task 48's G2 gate and is checked against runs/aug29/t45_s0 on disk.
D_DEFAULT = 64

# Row-norm reference for T6 at each width: T6 is "isotropic noise matched row-for-row to
# the trained table at the SAME width". At widths other than 64 that checkpoint does not
# exist until the Task 48 sweep lands, so T6 is deferred rather than matched to the wrong
# width's norms.
T6_REF_RUN = {64: "t39_d64_transformer_seed0"}


def t6_ref_run(d: int) -> str:
    return T6_REF_RUN.get(d, f"t48_d{d}_transformer_seed0")


def load_world(d: int = D_DEFAULT):
    idx = CityIndex.load(CACHE / FRAME)
    region = np.load(REGION_FILE)["region"].astype(int)
    xyz = idx.xyz
    X, km_per_unit = F.unit_rms(xyz)
    R = F.random_R(d, 3, R_SEED)
    return idx, region, xyz, X, km_per_unit, R


def real_table(name: str, n_cities: int,
               d: int = D_DEFAULT) -> tuple[np.ndarray, str, object]:
    """The embedding table of a checkpoint at width `d`, or a fresh untrained one.

    The untrained row is width-specific for the same reason the synthetic tables are: an
    untrained d=8 table is not the d=64 one, and reading a d=8 model against d=64's
    untrained row would be the §44 error the ladder exists to prevent."""
    import torch
    if name == "ck_untrained":
        from swm.model import ModelConfig, SetTransformer
        cfg = json.loads((RUNS / "t39_d64_transformer_seed0" / "config.json").read_text())
        mcfg = dict(cfg["model"])
        mcfg["d_embed"] = d          # body held at 128x6; only the width moves
        torch.manual_seed(R_SEED)
        W = SetTransformer(ModelConfig(**mcfg)).embed.weight.detach().numpy().copy()
        return W, f"untrained(SetTransformer, d_embed={d}, torch.manual_seed=12345)", None
    run, seed = CKPTS[name]
    p = RUNS / run / "ckpt_final.pt"
    ck = torch.load(p, map_location="cpu", weights_only=False)
    W = ck["model"]["embed.weight"].float().numpy()
    if W.shape[0] != n_cities:
        raise SystemExit(f"{name}: {W.shape[0]} rows vs corpus {n_cities}")
    return W, f"{run}/ckpt_final.pt#sha256={F.sha256_file(p)[:16]}", seed


def build_table(name: str, world, sigmas: dict):
    """(E, checkpoint_label, seed, extra_meta)."""
    idx, region, xyz, X, km_per_unit, R = world
    if name == "T1_global":
        return F.table_global(X, R), "synthetic:T1_global", None, {}
    if name.startswith("T2_"):
        s = sigmas[name.split("_")[1]]
        return (F.table_noisy(X, R, s, SYN_SEED), f"synthetic:{name}(sigma={s:.4f})",
                None, {"sigma": s})
    if name == "T3_charts":
        E, meta = F.table_charts(X, R, region, SYN_SEED)
        return E, "synthetic:T3_charts", None, {"per_region": meta}
    if name.startswith("T4_off"):
        o = float(name.split("off")[1])
        E, meta = F.table_charts(X, R, region, SYN_SEED, offset_units=o)
        return (E, f"synthetic:{name}", None,
                {"offset_units": o, "offset_km": o * km_per_unit, "per_region": meta})
    if name.startswith("T5_scale"):
        s = float(name.split("scale")[1])
        E, meta = F.table_charts(X, R, region, SYN_SEED, scale_spread=s)
        return E, f"synthetic:{name}", None, {"scale_spread": s, "per_region": meta}
    if name == "T6_random":
        d = int(R.shape[0])
        run = t6_ref_run(d)
        p = RUNS / run / "ckpt_final.pt"
        if not p.exists():
            raise SystemExit(
                f"T6_random at d={d} needs the trained table at THAT width for its row "
                f"norms, and {p} does not exist. T6 is deferred until the d={d} sweep "
                f"lands; it must not be matched to another width's norms.")
        import torch
        ref = torch.load(p, map_location="cpu",
                         weights_only=False)["model"]["embed.weight"].float().numpy()
        if ref.shape[1] != d:
            raise SystemExit(f"T6_random: {run} is d={ref.shape[1]}, expected d={d}")
        return (F.table_random(idx.n, d, np.linalg.norm(ref, axis=1), SYN_SEED),
                f"synthetic:T6_random(row norms matched to {run})", None,
                {"ref_run": run, "ref_sha256": F.sha256_file(p)[:16]})
    W, label, seed = real_table(name, idx.n, d=int(R.shape[0]))
    return W, label, seed, {}


# --------------------------------------------------------------------------
# targets
# --------------------------------------------------------------------------

def component_labels(n: int) -> np.ndarray:
    """Connected components of the finite-travel-distance relation, from the §30a global
    proxy matrix. `D[i]` finite is exactly `i`'s component, so one row read per
    component."""
    D = np.load(CACHE / "t43_globalD.npy", mmap_mode="r")
    comp = np.full(n, -1)
    c = 0
    while (comp < 0).any():
        i = int(np.nonzero(comp < 0)[0][0])
        members = np.nonzero(np.isfinite(np.asarray(D[i])))[0]
        comp[members] = c
        comp[i] = c
        c += 1
    return comp


def targets_for(name: str, idx, xyz, region) -> dict:
    """target -> (y, task). ecef_abs is §33's target; the rest are Task 45 additions."""
    cen = np.zeros_like(xyz)
    for r in np.unique(region):
        m = region == r
        cen[m] = xyz[m].mean(0)
    t = {"ecef_abs": (xyz, "regression"),
         "ecef_centroid_sub": (xyz - cen, "regression")}
    if name in FULL:
        t["latlon"] = (idx.df[["lat", "lon"]].to_numpy(float), "regression")
    return t


# --------------------------------------------------------------------------
# health
# --------------------------------------------------------------------------

def health_one_fit_one(E, xyz, region, split_rng: int) -> dict:
    """Condition number and out-of-hull fraction per cell, linear reader, aligned.
    Cheap: the linear probe is ~0.1 s a fit."""
    uniq = [u for u in np.unique(region) if int((region == u).sum()) >= 40]
    rng = np.random.default_rng(split_rng)
    fit, ev = {}, {}
    for u in uniq:
        i = np.nonzero(region == u)[0]
        i = i[rng.permutation(len(i))]
        h = len(i) // 2
        fit[u], ev[u] = np.sort(i[:h]), np.sort(i[h:])
    out = {"split_sizes": {str(u): {"n_fit": int(len(fit[u])), "n_eval": int(len(ev[u])),
                                    "n_cities": int((region == u).sum())} for u in uniq},
           "cells": {}}
    for u in uniq:
        cond = F.design_condition(E[fit[u]])
        pf = _fit_predict(E[fit[u]], xyz[fit[u]], E[fit[u]], "regression", "linear", 0)
        for v in uniq:
            pe = _fit_predict(E[fit[u]], xyz[fit[u]], E[ev[v]], "regression", "linear", 0)
            pa = align_from_fit(pf, xyz[fit[u]], pe)
            out["cells"][f"{u}->{v}"] = {
                "cond_design": cond,
                "outside_fit_hull_frac": F.outside_hull_frac(xyz[fit[u]], pa),
                "outside_fit_extent_frac": F.outside_fit_extent_frac(xyz[fit[u]], pa),
                "eval_input_outside_fit_range_frac":
                    F.eval_input_outside_fit_range_frac(E[fit[u]], E[ev[v]]),
                "nearest_fit_km_median": F.nearest_fit_km(
                    xyz, [(fit[u], ev[v])])}
    return out


# --------------------------------------------------------------------------
# one table, the full cross
# --------------------------------------------------------------------------

def score_table(name: str, world, sigmas: dict) -> dict:
    idx, region, xyz, X, km_per_unit, R = world
    t0 = time.time()
    E, ck_label, seed, meta = build_table(name, world, sigmas)
    region_sha = F.sha256_file(REGION_FILE)
    site = "embed_table"

    rep = {"table": name, "checkpoint": ck_label, "seed": seed, "meta": meta,
           "V": int(idx.n), "d": int(E.shape[1]), "km_per_unit": km_per_unit,
           "region_file": str(REGION_FILE), "region_sha256": region_sha,
           "R_seed": R_SEED, "syn_seed": SYN_SEED, "split_rng": SPLIT_RNG,
           "fold_names": {str(k): v for k, v in FOLD_NAME.items()},
           "connected_fold_pairs": [list(p) for p in CONNECTED],
           "row_norms": F.row_norm_report(E, region),
           "pca": F.pca_spectrum(E),
           "results": {}}

    tgts = targets_for(name, idx, xyz, region)
    for target, (y, task) in tgts.items():
        for reader in ("linear", "mlp"):
            for align, aname in ((True, "align_from_fit"), (False, "none")):
                for design, fn in (("one_fit_one", transfer_matrix),
                                   ("four_fit_one", transfer_blocked)):
                    cells = fn(E, y, region, reader, seed=SPLIT_RNG, align=align)
                    key = f"{design}|{reader}|{target}|{aname}"
                    rep["results"][key] = {
                        "provenance": F.provenance(site, design, reader, target, aname,
                                                   SPLIT_RNG, REGION_FILE.name,
                                                   region_sha, ck_label, seed),
                        "cells": cells,
                        "summary": summarise(cells, design)}
                    print(f"  {name:16s} {key:52s} "
                          f"{rep['results'][key]['summary']['off_diagonal']['median']:+.3f}",
                          flush=True)

    # orientation angles -- diagnostic (c), linear only, no eval labels
    rep["orientation_angles"] = {
        t: F.orientation_angles(E, y, region, seed=0, split_rng=SPLIT_RNG)
        for t, (y, task) in tgts.items() if t == "ecef_abs"}

    rep["health"] = health_one_fit_one(E, xyz, region, SPLIT_RNG)

    if name in FULL:
        for design in ("city_random", "city_blocked"):
            rep["results"][f"{design}|both|ecef_abs|none"] = {
                "provenance": F.provenance(site, design, "linear+mlp", "ecef_abs",
                                           "none", SPLIT_RNG, REGION_FILE.name,
                                           region_sha, ck_label, seed),
                "per_region": F.diagonal(E, xyz, xyz, region, design, seed=SPLIT_RNG)}
    rep["seconds"] = time.time() - t0
    return rep


def pooled_blocked(name: str, world, sigmas: dict) -> dict:
    """
    §29e's path, verbatim: `run_probe` over `blocked_folds(xyz, k=5, seed=0)` -- which
    is bit-for-bit the partition in `t43_region.npz` -- pooling every city into ONE R^2.

    Kept separate from `four_fit_one` because it is a *different number*, not a different
    presentation of the same one. `run_probe` divides by the variance of the whole world;
    scoring each held-out region against its own variance divides by between 0.9% and
    9.4% of that. The two therefore differ by about an order of magnitude on identical
    predictions from identical fits, and §33d's account -- which attributed the whole
    §29e/§33 gap to fold design -- is incomplete without this.
    """
    idx, region, xyz, X, km_per_unit, R = world
    E, ck_label, seed, meta = build_table(name, world, sigmas)
    bf = blocked_folds(xyz, k=5, seed=SPLIT_RNG)
    lab = np.zeros(len(xyz), int)
    for f, (_, ev) in enumerate(bf):
        lab[ev] = f
    res = run_probe(E, xyz, bf, target="ecef_abs", model=name, split="four_fit_one",
                    seed=SPLIT_RNG)
    return {"table": name, "checkpoint": ck_label, "seed": seed,
            "provenance": F.provenance("embed_table", "four_fit_one", "linear+mlp",
                                       "ecef_abs", "none", SPLIT_RNG,
                                       REGION_FILE.name, F.sha256_file(REGION_FILE),
                                       ck_label, seed),
            "pooling": "pooled over all cities (run_probe): ss_tot is the GLOBAL "
                       "variance, not the held-out region's",
            "blocked_folds_match_region_file": bool((lab == region).all()),
            "pooled": res.as_dict()}


def summarise(cells: dict, design: str) -> dict:
    diag, conn, starved, off = [], [], [], []
    for key, v in cells.items():
        a, b = key.split("->")
        if design == "four_fit_one":
            off.append(v)
            continue
        if a == b:
            diag.append(v)
            continue
        off.append(v)
        pair = (min(int(a), int(b)), max(int(a), int(b)))
        (conn if pair in CONNECTED else starved).append(v)

    def f(rows):
        if not rows:
            return {"n_cells": 0}
        r2 = np.array([r["r2"] for r in rows])
        og = np.array([r["r2_offset_granted"] for r in rows])
        return {"median": float(np.median(r2)), "mean": float(r2.mean()),
                "min": float(r2.min()), "max": float(r2.max()),
                "n_cells": len(rows), "n_positive": int((r2 > 0).sum()),
                "median_offset_granted": float(np.median(og)),
                "n_positive_offset_granted": int((og > 0).sum()),
                "median_offset_km": float(np.median([r["offset_km"] for r in rows])),
                "median_pred_spread_ratio":
                    float(np.median([r["pred_spread_ratio"] for r in rows])),
                "median_km_err": float(np.median([r["km_median"] for r in rows]))}
    return {"diagonal": f(diag), "off_diagonal": f(off),
            "connected_pairs": f(conn), "starved_pairs": f(starved)}


# --------------------------------------------------------------------------
# sigma calibration for T2
# --------------------------------------------------------------------------

def calibrate_sigmas(world, targets=(0.9, 0.5, 0.1)) -> dict:
    """Pick the three sigmas by bisection on the four_fit_one median cell R^2, linear
    reader, raw (unaligned), target ecef_abs. Reported with the achieved values."""
    idx, region, xyz, X, km_per_unit, R = world

    def score(s):
        c = transfer_blocked(F.table_noisy(X, R, s, SYN_SEED), xyz, region,
                             "linear", seed=SPLIT_RNG, align=False)
        return float(np.median([v["r2"] for v in c.values()]))

    out = {}
    for tag, tgt in zip(("hi", "mid", "lo"), targets):
        lo, hi = 1e-3, 4.0
        for _ in range(18):
            mid = np.sqrt(lo * hi)
            if score(mid) > tgt:
                lo = mid
            else:
                hi = mid
        s = float(np.sqrt(lo * hi))
        out[tag] = s
        out[f"{tag}_target"] = tgt
        out[f"{tag}_achieved"] = score(s)
        print(f"  sigma {tag}: target {tgt}  sigma {s:.4f}  achieved "
              f"{out[f'{tag}_achieved']:+.4f}", flush=True)
    return out


# --------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--collect", action="store_true")
    ap.add_argument("--health", action="store_true",
                    help="recompute only the health diagnostics for --table")
    ap.add_argument("--pooled", action="store_true",
                    help="§29e's pooled run_probe variant for --table, written beside "
                         "the main result")
    ap.add_argument("--d", type=int, default=D_DEFAULT,
                    help="embedding width the ladder is built at (Task 48). The ladder "
                         "is a different instrument at every width; d=64 reproduces "
                         "Task 45 Stage 0 bit-for-bit.")
    ap.add_argument("--out-dir", default=None,
                    help="override the output directory (Task 48 writes per-width dirs; "
                         "the d=64 G2 reproduction writes to a scratch dir so the "
                         "Task 45 originals stay on disk to diff against)")
    a = ap.parse_args(argv)

    # Per-width output. Sigmas are width-specific too: the sigma that puts T2 at a
    # four_fit_one diagonal of 0.9 in 64 dimensions does not do so in 8.
    global OUT_DIR, SIGMA_FILE
    if a.out_dir:
        OUT_DIR = Path(a.out_dir)
    elif a.d != D_DEFAULT:
        OUT_DIR = RUNS / "sep02" / f"t48_ladder_d{a.d}"
    SIGMA_FILE = OUT_DIR / "_sigmas.json"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if a.calibrate:
        world = load_world(a.d)
        with single_writer(SIGMA_FILE):
            write_json_guarded(SIGMA_FILE, calibrate_sigmas(world))
        print(f"wrote {SIGMA_FILE}")
        return 0

    sig = json.loads(SIGMA_FILE.read_text()) if SIGMA_FILE.exists() else {}
    if a.list:
        for n in table_names(sig):
            print(n)
        return 0

    if a.collect:
        return collect()

    if not a.table:
        ap.error("need --table, --calibrate, --collect or --list")
    if a.health:
        out = OUT_DIR / f"{a.table}.health.json"
        with single_writer(out):
            world = load_world(a.d)
            idx, region, xyz, X, km_per_unit, R = world
            E, ck_label, seed, meta = build_table(a.table, world, sig)
            rep = {"table": a.table, "checkpoint": ck_label,
                   "health": health_one_fit_one(E, xyz, region, SPLIT_RNG),
                   "row_norms": F.row_norm_report(E, region),
                   "pca": F.pca_spectrum(E)}
            write_json_guarded(out, rep)
        print(f"wrote {out}")
        return 0
    if a.pooled:
        out = OUT_DIR / f"{a.table}.pooled.json"
        with single_writer(out):
            rep = pooled_blocked(a.table, load_world(a.d), sig)
            write_json_guarded(out, rep)
        print(f"wrote {out}: linear {rep['pooled']['linear']:+.4f}  "
              f"mlp {rep['pooled']['mlp']:+.4f}")
        return 0
    out = OUT_DIR / f"{a.table}.json"
    with single_writer(out):
        rep = score_table(a.table, load_world(a.d), sig)
        write_json_guarded(out, rep)
    print(f"wrote {out}  ({rep['seconds']/60:.1f} min)")
    return 0


def collect() -> int:
    """Merge the per-table results into one artifact plus a run manifest. Success is read
    from the manifest and from nothing else."""
    sig = json.loads(SIGMA_FILE.read_text()) if SIGMA_FILE.exists() else {}
    want = table_names(sig)
    merged, missing = {}, []
    for n in want:
        p = OUT_DIR / f"{n}.json"
        if p.exists():
            merged[n] = json.loads(p.read_text())
        else:
            missing.append(n)
        hp = OUT_DIR / f"{n}.health.json"
        if hp.exists() and n in merged:
            merged[n]["health"] = json.loads(hp.read_text())["health"]
        pp = OUT_DIR / f"{n}.pooled.json"
        if pp.exists() and n in merged:
            merged[n]["four_fit_one_pooled"] = json.loads(pp.read_text())
        elif n in FULL:
            missing.append(f"{n}.pooled")
    out = RUNS / "aug29" / "t45_stage0_calibration.json"
    manifest = RUNS / "aug29" / "t45_stage0_manifest.json"
    with single_writer(out):
        write_json_guarded(out, {"sigmas": sig, "tables": merged})
    with single_writer(manifest):
        write_json_guarded(manifest, {
            "task": "45 stage 0 metric calibration",
            "complete": not missing,
            "n_tables_expected": len(want), "n_tables_present": len(merged),
            "missing": missing,
            "artifact": str(out),
            "region_file": str(REGION_FILE),
            "region_sha256": F.sha256_file(REGION_FILE),
            "written": time.strftime("%Y-%m-%dT%H:%M:%S")})
    print(f"{len(merged)}/{len(want)} tables; missing: {missing or 'none'}")
    print(f"wrote {out}\nwrote {manifest}")
    return 0 if not missing else 1


if __name__ == "__main__":
    sys.exit(main())
