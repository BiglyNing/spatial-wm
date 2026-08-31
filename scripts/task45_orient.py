#!/usr/bin/env python3
"""
Task 45 Stage 0, diagnostic (c) -- the orientation measure, done properly.

The task specified (c) as "principal angles between the column spaces" of two regions'
probe weight matrices. Calibration shows that statistic cannot answer the question: a
column space is invariant to right-multiplication by a rotation, which is exactly the
chart re-orientation being tested. On the ladder, T3 -- an independent random rotation per
region -- reads 45.3 deg against T1's 48.0 deg for a single global frame.

`relative_rotation_deg` solves for the 3x3 frame change directly and reports the geodesic
angle of its orthogonal factor: T1 12.8 deg, T3 118.3 deg, T6 142.0 deg. Both are
reported; the rotation angle is the one that means what (c) was meant to mean. Neither
uses an eval label.

  python3 scripts/task45_orient.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from swm import frames as F                                        # noqa: E402
from swm.cities import CityIndex                                   # noqa: E402
from swm.locks import single_writer, write_json_guarded            # noqa: E402
from swm.probes import (linear_probe_W, principal_angles_deg,      # noqa: E402
                        relative_rotation_deg)
from task45_stage0 import (OUT_DIR, REGION_FILE, SPLIT_RNG,        # noqa: E402
                           build_table, load_world, table_names)


def main() -> int:
    world = load_world()
    idx, region, xyz, X, km_per_unit, R = world
    sig = json.loads((OUT_DIR / "_sigmas.json").read_text())
    out = ROOT / "runs" / "aug29" / "t45_orientation.json"
    rep = {"note": "diagnostic (c); no eval labels; linear reader; raw input coordinates",
           "region_file": str(REGION_FILE), "split_rng": SPLIT_RNG, "tables": {}}
    with single_writer(out):
        for name in table_names(sig):
            E, ck, seed, _ = build_table(name, world, sig)
            rng = np.random.default_rng(SPLIT_RNG)
            W = {}
            for u in np.unique(region):
                i = np.nonzero(region == u)[0]
                i = i[rng.permutation(len(i))]
                h = np.sort(i[:len(i) // 2])
                W[u] = linear_probe_W(E[h], xyz[h], 0, raw=True)
            rot, pa, cells = [], [], {}
            for u in W:
                for v in W:
                    if u == v:
                        continue
                    r = relative_rotation_deg(W[u], W[v])
                    a = float(principal_angles_deg(W[u], W[v]).mean())
                    rot.append(r); pa.append(a)
                    cells[f"{u}->{v}"] = {"rotation_deg": r, "principal_angle_deg": a}
            rep["tables"][name] = {
                "checkpoint": ck, "seed": seed, "cells": cells,
                "rotation_deg_median": float(np.median(rot)),
                "rotation_deg_min": float(np.min(rot)),
                "rotation_deg_max": float(np.max(rot)),
                "principal_angle_deg_median": float(np.median(pa))}
            print(f"  {name:20s} rotation {np.median(rot):6.1f} deg  "
                  f"(range {np.min(rot):5.1f}-{np.max(rot):5.1f})   "
                  f"principal {np.median(pa):5.1f} deg", flush=True)
        write_json_guarded(out, rep)
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
