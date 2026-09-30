#!/usr/bin/env python3
"""
Task 47 -- registration of the seven initialisers at step 0, before any training.

This is the P4 consistency check, and it also settles a comparability question the rank
axis raises and the brief's phrasing hides.

The brief asks the rank-3 arm to reproduce "Task 46 Arm 1's step-0 registration (+0.963
territory)". Those are two different numbers. **+0.963 is `prior_injected`'s** step-0
registration (§37, Task 45 Stage 1 -- an unpinned table). **Task 46 Arm 1's own step-0
registration is +1.0000**, and §42 already says why it is an identity rather than a
measurement: the constraint holds `E R == P R`, so a linear reader recovers X exactly.

The rank axis breaks that identity on purpose. A rank-r arm pins only r of the three
coordinate directions, so an `ecef_abs` reader can recover at most r of them from the
frozen part and must find the rest -- or not -- in the free complement. The registration
CEILING is therefore rank-dependent, and registration is **not** comparable straight
across the rank axis. Measuring it at step 0 is what makes that quantitative instead of
a caveat.

Primary transfer cell throughout: (embed_table, four_fit_one, linear, ecef_abs,
align_from_fit), split_rng 0, the region file at sha da1ccf45741825eb.

    python3 scripts/task47_init_reg.py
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

from swm import frames as F                                          # noqa: E402
from swm.locks import single_writer                                  # noqa: E402
from task45_traj import measure                                      # noqa: E402
from task47_geom import geometry                                     # noqa: E402

CACHE, RUNS = ROOT / "data" / "cache", ROOT / "runs"
OUT = RUNS / "aug31"

CELLS = [("A1", 1, "0.90", 64), ("A2", 2, "0.90", 64),
         ("B1", 3, "0.30", 64), ("B2", 3, "0.60", 64),
         ("C1", 3, "0.90", 11), ("C2", 3, "0.90", 24),
         ("rank3_f0.90_d64", 3, "0.90", 64)]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)
    out_path = Path(a.out or (OUT / f"t47_init_registration_seed{a.seed}.json"))

    idx, X, Xp, V, w, R, kmpu = geometry()
    region = np.load(CACHE / "t43_region.npz")["region"]
    region_sha = F.sha256_file(CACHE / "t43_region.npz")
    xyz = idx.xyz

    rows, t0 = {}, time.time()
    for name, rank, f, de in CELLS:
        pin = RUNS / "aug31" / "t47_pin" / f"pin_r{rank}_f{f}_d{de}_seed{a.seed}.npz"
        if not pin.exists():
            print(f"  {name}: {pin.name} absent, skipped", flush=True)
            continue
        E = np.load(pin)["E_init"].astype(np.float64)
        m = measure(E, xyz, region, "quick", region_sha, str(pin), a.seed)
        rows[name] = {"rank": rank, "f_init": float(f), "d_embed": de,
                      "d_free": de - rank, "pin": str(pin),
                      "pin_sha256": F.sha256_file(pin)[:16],
                      "registration_index": m["registration_index"],
                      "procrustes_global": m["procrustes_global"],
                      "procrustes_per_region_median": m["procrustes_per_region_median"]}
        print(f"  {name:16s} rank={rank} f={f} d={de:2d}  registration "
              f"{m['registration_index']:+.4f}  procrustes_global "
              f"{m['procrustes_global']:.4f}  per-region median "
              f"{m['procrustes_per_region_median']:.4f}", flush=True)

    # Task 46 Arm 1's own initialiser, through the same code, as the reference row.
    ref = RUNS / "aug30" / "t46_pin" / f"pin_f0.90_seed{a.seed}.npz"
    if ref.exists():
        E = np.load(ref)["E_init"].astype(np.float64)
        m = measure(E, xyz, region, "quick", region_sha, str(ref), a.seed)
        rows["t46_arm1_reference"] = {
            "rank": 3, "f_init": 0.9, "d_embed": 64, "d_free": 61, "pin": str(ref),
            "pin_sha256": F.sha256_file(ref)[:16],
            "registration_index": m["registration_index"],
            "procrustes_global": m["procrustes_global"],
            "procrustes_per_region_median": m["procrustes_per_region_median"]}
        print(f"  {'t46 Arm 1 ref':16s} rank=3 f=0.90 d=64  registration "
              f"{m['registration_index']:+.4f}", flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with single_writer(out_path):
        out_path.write_text(json.dumps(
            {"task": "t47_init_registration", "seed": a.seed,
             "provenance": {"site": "embed_table", "fold_design": "four_fit_one",
                            "reader": "linear", "target": "ecef_abs",
                            "alignment": "align_from_fit", "split_rng": 0,
                            "region_file": "t43_region.npz",
                            "region_sha256": region_sha[:16], "checkpoint": "step 0"},
             "cells": rows, "total_seconds": round(time.time() - t0, 1),
             "complete": True}, indent=2, default=float))
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
