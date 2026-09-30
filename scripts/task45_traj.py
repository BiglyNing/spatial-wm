#!/usr/bin/env python3
"""
Task 45 Stage 1 -- trajectory measurement on embedding snapshots.

The trajectory is the result, not the endpoint. For each saved table this computes:

  * Procrustes disparity against the true coordinates, GLOBAL and PER REGION. Procrustes
    is the right tool *here* and the wrong tool for a probe: this compares two
    configurations directly, with no reader fitted and no labels supplied to anything.
    The central diagnostic is the pair -- global disparity rising while per-region
    disparity stays low is the model tearing a correct global map into local charts.
  * the transfer matrix under both fold designs, both readers, both alignment settings,
    with the (a)/(b)/(c) decomposition Stage 0 calibrated
  * the REGISTRATION INDEX -- median off-diagonal R² under four_fit_one -- which is the
    single number plotted against step
  * within-region diagonals under random and blocked city folds
  * row-norm distribution and PCA spectrum

`--level quick` does Procrustes plus the registration index only (linear reader,
four_fit_one, aligned) and is what the Stage 1a gain pilot needs.

  python3 scripts/task45_traj.py --run t45pi_transformer_seed0 --level full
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
from task43_transfer import transfer_blocked, transfer_matrix          # noqa: E402

CACHE, RUNS = ROOT / "data" / "cache", ROOT / "runs"
FRAME = "cities_cities15000_wdedup_pop50000.parquet"
REGION_FILE = CACHE / "t43_region.npz"
SPLIT_RNG = 0


def procrustes_disparity(a: np.ndarray, b: np.ndarray) -> float:
    """scipy's disparity: sum of squared differences after each configuration is
    centred, scaled to unit Frobenius norm, and optimally rotated onto the other. 0 is a
    perfect match up to similarity; 1 is no better than an unrelated configuration."""
    from scipy.spatial import procrustes
    if a.shape[1] != b.shape[1]:
        # compare in the 3-D coordinate space: project the table onto its top-3 PCs
        z = a - a.mean(0)
        u, s, vt = np.linalg.svd(z, full_matrices=False)
        a = z @ vt[:3].T
    try:
        return float(procrustes(b, a)[2])
    except Exception:
        return float("nan")


def measure(E: np.ndarray, xyz: np.ndarray, region: np.ndarray, level: str,
            region_sha: str, ck: str, seed) -> dict:
    out = {"registration_index": None,
           "procrustes_global": procrustes_disparity(E, xyz),
           "procrustes_per_region": {}, "row_norms": F.row_norm_report(E, region),
           "pca": F.pca_spectrum(E), "results": {}}
    for r in np.unique(region):
        m = region == r
        out["procrustes_per_region"][str(int(r))] = procrustes_disparity(E[m], xyz[m])
    pr = list(out["procrustes_per_region"].values())
    out["procrustes_per_region_median"] = float(np.median(pr))

    designs = (("four_fit_one", transfer_blocked),) if level == "quick" else \
              (("one_fit_one", transfer_matrix), ("four_fit_one", transfer_blocked))
    readers = ("linear",) if level == "quick" else ("linear", "mlp")
    aligns = ((True, "align_from_fit"),) if level == "quick" else \
             ((True, "align_from_fit"), (False, "none"))
    for design, fn in designs:
        for reader in readers:
            for al, aname in aligns:
                cells = fn(E, xyz, region, reader, seed=SPLIT_RNG, align=al)
                key = f"{design}|{reader}|ecef_abs|{aname}"
                r2 = [v["r2"] for k, v in cells.items()
                      if design == "four_fit_one" or k.split("->")[0] != k.split("->")[1]]
                dg = [v["r2"] for k, v in cells.items()
                      if design == "one_fit_one" and k.split("->")[0] == k.split("->")[1]]
                out["results"][key] = {
                    "provenance": F.provenance("embed_table", design, reader, "ecef_abs",
                                               aname, SPLIT_RNG, REGION_FILE.name,
                                               region_sha, ck, seed),
                    "off_median": float(np.median(r2)),
                    "off_min": float(np.min(r2)), "off_max": float(np.max(r2)),
                    "n_positive": int(sum(1 for z in r2 if z > 0)), "n_cells": len(r2),
                    "diag_median": float(np.median(dg)) if dg else None,
                    "off_median_offset_granted": float(np.median(
                        [v["r2_offset_granted"] for v in cells.values()])),
                    "off_median_spread_ratio": float(np.median(
                        [v["pred_spread_ratio"] for v in cells.values()])),
                    "cells": cells}
                if design == "four_fit_one" and reader == "linear" \
                        and aname == "align_from_fit":
                    out["registration_index"] = out["results"][key]["off_median"]
    if level != "quick":
        out["orientation_angles"] = F.orientation_angles(E, xyz, region, 0, SPLIT_RNG)
        for d in ("city_random", "city_blocked"):
            out["results"][f"{d}|both|ecef_abs|none"] = {
                "per_region": F.diagonal(E, xyz, xyz, region, d, seed=SPLIT_RNG)}
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--level", default="full", choices=["quick", "full"])
    p.add_argument("--steps", nargs="*", type=int, default=None)
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)

    d = RUNS / a.run
    snaps = sorted((d / "emb").glob("emb_*.npy"))
    if a.steps is not None:
        keep = set(a.steps)
        snaps = [s for s in snaps if int(s.stem.split("_")[1]) in keep]
    if not snaps:
        raise SystemExit(f"no embedding snapshots under {d/'emb'}")

    idx = CityIndex.load(CACHE / FRAME)
    region = np.load(REGION_FILE)["region"].astype(int)
    region_sha = F.sha256_file(REGION_FILE)
    hist = json.loads((d / "history.json").read_text()) if (d/"history.json").exists() \
        else []
    by_step = {int(h["step"]): h for h in hist}
    cfg = json.loads((d / "config.json").read_text()) if (d/"config.json").exists() else {}

    out = a.out or str(RUNS / "aug29" / f"t45_traj_{a.run}.json")
    rep = {"run": a.run, "level": a.level, "V": int(idx.n),
           "embed_init": cfg.get("model", {}).get("embed_init"),
           "region_file": str(REGION_FILE), "region_sha256": region_sha,
           "steps": {}}
    with single_writer(out):
        for s in snaps:
            step = int(s.stem.split("_")[1])
            t0 = time.time()
            E = np.load(s)
            m = measure(E, idx.xyz, region, a.level, region_sha,
                        f"{a.run}/emb/{s.name}", cfg.get("train", {}).get("seed"))
            h = by_step.get(step, {})
            m["train_loss"] = h.get("train_loss")
            m["grad_norm_embed"] = h.get("grad_norm_embed")
            m["grad_norm_body"] = h.get("grad_norm_body")
            m["frac_rows_norm_moved_50pct"] = h.get("frac_rows_norm_moved_50pct")
            m["gen_stall_fraction"] = h.get("gen_stall_fraction")
            m["canary_km"] = h.get("canary_km")
            m["seenwin_adv_triplet"] = h.get("seenwin_adv_triplet")
            m["heldwin_adv_triplet"] = h.get("heldwin_adv_triplet")
            m["seconds"] = time.time() - t0
            rep["steps"][str(step)] = m
            print(f"  step {step:6d}  procrustes global {m['procrustes_global']:.4f}  "
                  f"per-region {m['procrustes_per_region_median']:.4f}  "
                  f"registration {m['registration_index']:+.3f}  "
                  f"loss {m['train_loss'] if m['train_loss'] is None else round(m['train_loss'],5)}"
                  f"  [{m['seconds']:.0f}s]", flush=True)
        write_json_guarded(out, rep)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
