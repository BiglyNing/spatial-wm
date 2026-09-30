#!/usr/bin/env python3
"""
Task 48 Stage 0 gates G1 and G2.

G1  T1 `four_fit_one` linear must be strongly positive AT EVERY WIDTH. A width where the
    positive control fails has no working probe, so its registration is uninterpretable
    and the width is DROPPED and reported -- not interpreted (P5). If T1 fails at d=64
    the parameterisation itself broke: STOP, launch nothing.

G2  At d=64 the parameterised ladder must REPRODUCE Task 45 Stage 0. The spec asks for
    4 dp; this checks every scored cell of every table against the stored artifacts in
    `runs/aug29/t45_s0`, which is strictly stronger than checking the eight numbers that
    reached the write-up. A parameterisation that changes the d=64 numbers is a rewrite,
    not a generalisation.

    python3 scripts/t48_gate.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
REF_DIR = RUNS / "aug29" / "t45_s0"
G2_DIR = RUNS / "sep02" / "t48_g2_d64"
PRIMARY = "four_fit_one|linear|ecef_abs|align_from_fit"
WIDTHS = (4, 8, 16, 32, 48)
TOL = 1e-4          # "at least 4 dp"

# The tables §2's G2 names explicitly. All of them must reproduce before G2 is green:
# T1 (+1.000 linear, -5.017 MLP), T3 (-19.434), T6 (-7.805), untrained (-7.802) and the
# three baselines (-9.84 / -9.57 / -10.54). T2_mid is included because it is the ladder's
# only calibrated interior rung and its sigma is width-specific.
G2_REQUIRED = ("T1_global", "T2_mid", "T3_charts", "T6_random", "ck_untrained",
               "ck_t39_d64_seed0", "ck_t39_d64_seed1", "ck_t39_d64_seed2")

# Fields carried in KILOMETRES rather than as dimensionless scores. Compared relatively.
KM_FIELDS = {"offset_km", "km_median", "median_offset_km", "median_km_err"}


def load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def walk_cells(rep: dict):
    """(key, cell_id, field) -> float, over every scored cell in a report."""
    out = {}
    for key, blk in rep.get("results", {}).items():
        for cid, cell in (blk.get("cells") or {}).items():
            if isinstance(cell, dict):
                for f, v in cell.items():
                    if isinstance(v, (int, float)) and not isinstance(v, bool):
                        out[(key, cid, f)] = float(v)
        for f, v in (blk.get("summary") or {}).get("off_diagonal", {}).items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                out[(key, "_summary_off", f)] = float(v)
    return out


def gate2(verbose: bool) -> tuple[bool, list[str]]:
    msgs, ok = [], True
    ref_files = sorted(p for p in REF_DIR.glob("*.json")
                       if p.name != "_sigmas.json" and ".health." not in p.name
                       and ".pooled." not in p.name)
    checked = 0
    for rp in ref_files:
        gp = G2_DIR / rp.name
        if not gp.exists():
            continue
        ref, got = load(rp), load(gp)
        if ref["d"] != got["d"]:
            msgs.append(f"  {rp.stem}: d {ref['d']} -> {got['d']}  MISMATCH")
            ok = False
            continue
        rc, gc = walk_cells(ref), walk_cells(got)
        common = set(rc) & set(gc)
        missing = set(rc) - set(gc)
        worst, worst_k = 0.0, None
        for k in common:
            # Unit-aware. R^2, ratios and counts are dimensionless and are held to an
            # ABSOLUTE 1e-4 ("at least 4 dp"). The km-valued diagnostics live on a
            # 100-3,000 km scale, where an absolute 1e-4 would be demanding agreement to
            # a tenth of a millimetre -- so those are held to a RELATIVE tolerance
            # instead. Judging a distance in kilometres by a tolerance meant for a
            # correlation is a units error, not a strict test.
            d = abs(rc[k] - gc[k])
            if k[2] in KM_FIELDS:
                d = d / max(1.0, abs(rc[k]))
            if d > worst:
                worst, worst_k = d, k
        checked += len(common)
        status = "OK " if worst <= TOL and not missing else "FAIL"
        if worst > TOL or missing:
            ok = False
        msgs.append(f"  {status} {rp.stem:20s} {len(common):5d} cells  "
                    f"max|delta| {worst:.2e}"
                    + (f"  worst={worst_k}" if worst > TOL else "")
                    + (f"  MISSING {len(missing)}" if missing else ""))
    # G2 is only green when the tables the spec NAMES have all been reproduced. Without
    # this, a partial re-score reads "GREEN" merely because the two cheapest tables
    # happen to match -- which is the shape of defect this project keeps retracting.
    missing_tables = [t for t in G2_REQUIRED if not (G2_DIR / f"{t}.json").exists()]
    msgs.append(f"  -- {checked:,} numeric cells compared against {REF_DIR}")
    if missing_tables:
        ok = False
        msgs.append(f"  INCOMPLETE: {len(missing_tables)} of {len(G2_REQUIRED)} required "
                    f"tables not yet scored: {', '.join(missing_tables)}")
    if checked == 0:
        ok = False
        msgs.append("  NOTHING COMPARED: the G2 re-score has not landed yet.")
    return ok, msgs


def gate1(verbose: bool) -> tuple[bool, list[str], list[int], dict]:
    msgs, ok, dropped, vals = [], True, [], {}
    # d=64 first: if the positive control fails there, the parameterisation broke.
    ref = load(REF_DIR / "T1_global.json")
    v64 = ref["results"][PRIMARY]["summary"]["off_diagonal"]["median"] if ref else None
    got64 = load(G2_DIR / "T1_global.json")
    if got64 is not None:
        v64 = got64["results"][PRIMARY]["summary"]["off_diagonal"]["median"]
    vals[64] = v64
    msgs.append(f"  d= 64  T1 {PRIMARY} = {v64:+.4f}" if v64 is not None
                else "  d= 64  T1 NOT AVAILABLE")
    if v64 is None or v64 < 0.9:
        return False, msgs + ["  d=64 POSITIVE CONTROL FAILED -> STOP, launch nothing"], [], vals
    for d in WIDTHS:
        p = RUNS / "sep02" / f"t48_ladder_d{d}" / "T1_global.json"
        r = load(p)
        if r is None:
            msgs.append(f"  d={d:3d}  T1 pending")
            vals[d] = None
            continue
        v = r["results"][PRIMARY]["summary"]["off_diagonal"]["median"]
        npos = r["results"][PRIMARY]["summary"]["off_diagonal"]["n_positive"]
        ncel = r["results"][PRIMARY]["summary"]["off_diagonal"]["n_cells"]
        vals[d] = v
        good = v >= 0.9
        msgs.append(f"  d={d:3d}  T1 {PRIMARY} = {v:+.4f}  ({npos}/{ncel} positive)"
                    + ("" if good else "   <-- FAILS, WIDTH DROPPED (P5)"))
        if not good:
            dropped.append(d)
            ok = False
    return ok, msgs, dropped, vals


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)

    print("=" * 72)
    print("G1 -- T1 positive control at every width")
    print("=" * 72)
    g1, m1, dropped, vals = gate1(a.verbose)
    for m in m1:
        print(m)

    print()
    print("=" * 72)
    print("G2 -- d=64 reproduces Task 45 Stage 0")
    print("=" * 72)
    g2, m2 = gate2(a.verbose)
    for m in m2:
        print(m)

    print()
    pend = [d for d in WIDTHS if vals.get(d) is None]
    print(f"G1: {'GREEN' if g1 and not pend else ('PENDING' if pend else 'RED')}"
          + (f"  (dropped widths: {dropped})" if dropped else "")
          + (f"  (pending: {pend})" if pend else ""))
    print(f"G2: {'GREEN' if g2 else 'RED/PENDING'}")
    both = g1 and g2 and not pend
    print(f"\nVERDICT: {'BOTH GATES GREEN -- the sweep may launch' if both else 'NOT BOTH GREEN'}")
    return 0 if both else 1


if __name__ == "__main__":
    raise SystemExit(main())
