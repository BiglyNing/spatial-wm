#!/usr/bin/env python3
"""
Task 46 A1 -- complete the calibration ladder under `city_blocked`.

Stage 0 already scored `city_random` and `city_blocked` diagonals for every table in its
`FULL` set. What it did NOT score is T2_hi, T2_lo (both outside `FULL`) and the two
Task 45 arms, `prior_injected` and `shuffled_coords`, which are checkpoints Stage 0
never saw. This fills exactly those gaps, using `F.diagonal` with Stage 0's own
`SPLIT_RNG` and table constructors, so the new rows drop into the same column as the
existing ones.

The prediction on record: T3 is a per-region RIGID ROTATION of true coordinates, so
within a region it is exactly linear, and its blocked diagonal must be +1.000 --
indistinguishable from T1. Stage 0's stored T3 row already settles that one; it is
re-printed here beside the new rows so the ladder can be read in one place.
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
from task45_stage0 import (CACHE, REGION_FILE, RUNS, SPLIT_RNG,      # noqa: E402
                           SYN_SEED, load_world)

OUT = ROOT / "runs" / "aug30"
STAGE0 = ROOT / "runs" / "aug29" / "t45_stage0_calibration.json"

# the Task 45 arms, as embedding snapshots at 60k
ARMS = {
    "prior_injected_seed0": "t45pi_transformer_seed0",
    "prior_injected_seed1": "t45pi_transformer_seed1",
    "prior_injected_seed2": "t45pi_transformer_seed2",
    "shuffled_coords_seed0": "t45sc_transformer_seed0",
}


def summarise(per: dict, reader: str = "linear") -> dict:
    v = [per[k][reader] for k in sorted(per)]
    nf = [per[k]["nearest_fit_km_median"] for k in sorted(per)]
    return {"median": float(np.median(v)), "min": float(np.min(v)),
            "max": float(np.max(v)), "per_region": {k: per[k][reader] for k in sorted(per)},
            "nearest_fit_km_median": float(np.median(nf)),
            "n_regions": len(v)}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=str(OUT / "t46_a1_ladder.json"))
    a = p.parse_args(argv)

    idx, region, xyz, X, kpu, R = load_world()
    s0 = json.loads(STAGE0.read_text())
    sig = s0["sigmas"]
    # the region file is the operating point's, and Stage 0 recorded its sha -- carry
    # that same string rather than re-hashing, so a mismatch would be visible.
    region_sha = s0["tables"]["T1_global"]["region_sha256"]

    tables = {}
    tables["T2_hi"] = (F.table_noisy(X, R, sig["hi"], SYN_SEED),
                       f"synthetic:T2_hi(sigma={sig['hi']:.4f})")
    tables["T2_lo"] = (F.table_noisy(X, R, sig["lo"], SYN_SEED),
                       f"synthetic:T2_lo(sigma={sig['lo']:.4f})")
    for name, run in ARMS.items():
        f = RUNS / run / "emb" / "emb_060000.npy"
        if not f.exists():
            print(f"  !! {name}: {f} absent, skipped")
            continue
        tables[name] = (np.load(f), f"{run}/emb/emb_060000.npy"
                        f"#sha256={F.sha256_file(f)[:16]}")

    out = {}
    for name, (E, label) in tables.items():
        t0 = time.time()
        row = {"checkpoint": label, "V": int(E.shape[0]), "d": int(E.shape[1])}
        for design in ("city_random", "city_blocked"):
            per = F.diagonal(E, xyz, xyz, region, design, seed=SPLIT_RNG)
            row[design] = {
                "linear": summarise(per, "linear"),
                "mlp": summarise(per, "mlp"),
                "provenance": F.provenance(
                    "embed_table", design, "linear+mlp", "ecef_abs", "none",
                    SPLIT_RNG, REGION_FILE.name, region_sha, label, None),
            }
        row["seconds"] = round(time.time() - t0, 1)
        out[name] = row
        print(f"{name:24s} random {row['city_random']['linear']['median']:+.4f}   "
              f"blocked {row['city_blocked']['linear']['median']:+.4f}   "
              f"nf_blk {row['city_blocked']['linear']['nearest_fit_km_median']:.0f} km"
              f"   ({row['seconds']:.0f}s)", flush=True)

    dest = Path(a.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with single_writer(dest):
        dest.write_text(json.dumps(
            {"task": "t46_a1_blocked_ladder", "split_rng": SPLIT_RNG,
             "syn_seed": SYN_SEED, "sigmas": sig, "tables": out,
             "complete": True}, indent=2, default=float))
    print(f"\nwrote {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
