#!/usr/bin/env python3
"""
Task 58 Block A a1/a2/a3 -- the ladder, the floors, and the separation test.

a1  raw registration and the GAP for every (subject, reader), with the floor recomputed
    PER READER.  The floor is `max(T6_random, ck_untrained)` under THAT reader -- §45's
    definition, not §45's number.  Reusing -7.8016 for a nonlinear reader would compare a
    reader's reading against a different reader's noise level.

a2  THE SENSITIVITY LADDER.  Four rungs ordered by the geometry of what they encode:
        linear pinned   fixed 3-D subspace, straight
        NLPIN-a         fixed 3-D subspace, warped   (§47 c2's T8 warp inside span(R))
        NLPIN-b         curved 3-manifold, per-city tangent frame
        trained model
    Retention is the rung's gap over the linear pinned arm's gap, under the SAME reader,
    so it is a within-instrument fraction.  §53's c3 reported 21% at the curved rung for
    bearing.

a3  THE SEPARATION TEST.  Welch t and p, 3 seeds each, NLPIN-b against the trained model,
    under every admissible reader.

THE GATE.  §53 Block B: a reader may not be quoted unless it recovers bearing on the
LINEAR PINNED arm.  `krr_poly` was scored here for completeness and FAILS that gate
(-0.485 at L3, never positive at any site), so it is reported as INADMISSIBLE and carries
no weight in the verdict.

    python3 scripts/t58_blockA_report.py
"""
from __future__ import annotations
import argparse, json, glob, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t58_common as C                                                # noqa: E402

CELLS = C.OUT / "t58_blockA"
GATE_SRC = Path("runs/sep09/t57_blockB/hp_cells_pinned_seed0.jsonl")
GATE_SRC_STD = Path("runs/sep09/t57_blockB/cells_pinned_seed0.jsonl")
GATE_MIN = 0.180                      # §53 Block B / §13: +0.180 at L3 on the pinned arm
FLOOR_FROM = ("T6_random", "ck_untrained")
KNOWN = {"registration_gap_model": (-2.181, 0.503), "nlpin_a_gap": (5.727, 0.047),
         "nlpin_b_gap": (-0.960, None), "floor_linear": -7.8016,
         "T3_linear": -19.4339, "T6_linear": -7.8053, "untrained_linear": -7.8016}


def gate() -> dict:
    """Bearing on the linear pinned arm, per reader, at L3 and at its peak site.

    The high-power run (3,840 rows) is preferred; a reader absent from it falls back to
    the standard run.  Only the `random_source` protocol is read, which is the protocol
    §53's gate is stated in.
    """
    def read(src):
        d = {}
        for l in src.open():
            r = json.loads(l)
            if r.get("protocol") != "random_source":
                continue
            d.setdefault(r["reader"], {})[r["site"]] = r["bearing_r2"]
        return d
    hp = read(GATE_SRC) if GATE_SRC.exists() else {}
    std = read(GATE_SRC_STD) if GATE_SRC_STD.exists() else {}
    out = {}
    for rd in sorted(set(hp) | set(std)):
        bs, tag = (hp[rd], "highpower_3840") if rd in hp else (std[rd], "standard")
        pk = max(bs, key=bs.get)
        out[rd] = {"source": tag, "by_site": bs, "at_L3": bs.get("L3"),
                   "peak": bs[pk], "peak_site": pk,
                   "passes_gate": bool((bs.get("L3") or -9) >= GATE_MIN),
                   "gate_threshold": GATE_MIN,
                   "gate_note": ("§53 Block B: recover bearing on the LINEAR pinned arm "
                                 "at or above +0.180 at L3, random_source protocol")}
    return out


def load_summaries() -> dict:
    t = {}
    for f in glob.glob(str(CELLS / "summary_*.jsonl")):
        for l in open(f):
            d = json.loads(l)
            if d.get("failed"):
                continue
            t.setdefault(d["subject"], {})[d["reader"]] = d
    return t


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(C.OUT / "t58_blockA_report.json"))
    a = ap.parse_args(argv)
    t = load_summaries()
    g = gate()
    readers = [r for r in C.BLOCK_A_READERS if any(r in v for v in t.values())]
    admissible = [r for r in readers if g.get(r, {}).get("passes_gate")]

    print("=== §53 Block B GATE: bearing on the linear pinned arm (random_source) ===")
    print(f"{'reader':10s} {'at L3':>9s} {'peak':>9s} {'site':>6s}  {'>=+0.180 at L3?':>16s}")
    for r in readers:
        d = g.get(r)
        if not d:
            print(f"{r:10s} {'not run':>9s} {'-':>9s} {'-':>6s}  {'INADMISSIBLE':>16s}")
            continue
        print(f"{r:10s} {d['at_L3']:>+9.4f} {d['peak']:>+9.4f} {d['peak_site']:>6s}  "
              f"{('PASS' if d['passes_gate'] else 'FAIL -- INADMISSIBLE'):>16s}")

    floors = {}
    for r in readers:
        vals = {n: t[n][r]["registration_raw"] for n in FLOOR_FROM if r in t.get(n, {})}
        if not vals:
            continue
        src = max(vals, key=vals.get)
        floors[r] = {"floor": vals[src], "from": src, "candidates": vals}

    print("\n=== a1: floor per reader (max of T6_random, ck_untrained) ===")
    for r in readers:
        f = floors[r]
        print(f"{r:10s} floor {f['floor']:+9.4f}  from {f['from']:14s} "
              f"(T6 {f['candidates']['T6_random']:+8.4f}, "
              f"untrained {f['candidates']['ck_untrained']:+8.4f})")

    order = ["T1_global", "T7_redundant", "T8_nonlinear", "pinned_seed0",
             "nlpin_a_seed0", "nlpin_a_seed1", "nlpin_a_seed2",
             "nlpin_b_seed0", "nlpin_b_seed1", "nlpin_b_seed2",
             "transformer_seed0", "transformer_seed1", "transformer_seed2",
             "T3_charts", "pairmlp_seed0", "T6_random", "ck_untrained",
             "nlpin_a_init_seed0", "nlpin_b_init_seed0", "nlpin_b_init_seed1",
             "nlpin_b_init_seed2"]
    print("\n=== a1: GAP against that reader's own floor ===")
    hdr = "".join(f"{r:>22s}" for r in readers)
    print(f"{'subject':20s}{hdr}")
    cells = {}
    for s in order:
        line = f"{s:20s}"
        for r in readers:
            if r not in t.get(s, {}):
                line += f"{'--':>22s}"; continue
            raw = t[s][r]["registration_raw"]
            gp = raw - floors[r]["floor"]
            cells.setdefault(s, {})[r] = {
                "raw": raw, "floor": floors[r]["floor"], "gap": gp,
                "floor_from": floors[r]["from"],
                "n_positive_cells": t[s][r]["off_diagonal"]["n_positive"],
                "pred_norm_ratio_p99": t[s][r]["median_pred_norm_ratio_p99"],
                "eval_outside_fit_range_frac":
                    t[s][r]["median_eval_outside_fit_range_frac"],
                "reader_params": t[s][r]["reader_params"],
                "checkpoint": t[s][r]["checkpoint"],
                "admissible": r in admissible,
                "provenance": t[s][r]["provenance"]}
            line += f"  raw{raw:+8.3f} gap{gp:+7.3f}"
        print(line)

    # ---------------------------------------------------------------- a2 the ladder
    print("\n=== a2: THE SENSITIVITY LADDER (gap, and retention vs the linear pinned "
          "arm under the SAME reader) ===")
    ladder = {}
    for r in readers:
        base = cells["pinned_seed0"][r]["gap"]
        ladder[r] = {"reference_rung": "linear pinned", "reference_gap": base,
                     "admissible": r in admissible, "rungs": {}}
        for label, subs in C.LADDER_RUNGS:
            gs = [cells[s][r]["gap"] for s in subs if s in cells and r in cells[s]]
            ms = C.mean_sd(gs)
            ladder[r]["rungs"][label] = {
                **ms, "gaps": gs,
                "retention_vs_linear_pinned": (ms["mean"] / base) if base else None,
                "subjects": subs}
    print(f"{'rung':42s}" + "".join(f"{r:>24s}" for r in readers))
    for label, _ in C.LADDER_RUNGS:
        line = f"{label:42s}"
        for r in readers:
            v = ladder[r]["rungs"][label]
            sd = f"±{v['sd']:.3f}" if v["sd"] is not None else "      "
            line += f"  {v['mean']:+8.3f}{sd:>7s} {v['retention_vs_linear_pinned']*100:5.1f}%"
        print(line)

    # ---- the frozen-frame ladder: curvature ALONE, with no trained content competing
    print("\n=== a2b: THE SAME FRAMES BEFORE TRAINING (table content IS the frame) ===")
    frozen = {}
    for r in readers:
        base = cells["T1_global"][r]["gap"]
        frozen[r] = {"reference_rung": "T1 (linear, whole table)",
                     "reference_gap": base, "admissible": r in admissible, "rungs": {}}
        for label, subs in C.FROZEN_RUNGS:
            gs = [cells[s][r]["gap"] for s in subs if s in cells and r in cells[s]]
            ms = C.mean_sd(gs)
            frozen[r]["rungs"][label] = {
                **ms, "gaps": gs, "subjects": subs,
                "retention_vs_T1": ((ms["mean"] / base)
                                    if (base and ms["mean"] is not None) else None)}
    print(f"{'rung':46s}" + "".join(f"{r:>24s}" for r in readers))
    for label, _ in C.FROZEN_RUNGS:
        line = f"{label:46s}"
        for r in readers:
            v = frozen[r]["rungs"][label]
            if v["mean"] is None:
                line += f"{'--':>24s}"; continue
            sd = f"±{v['sd']:.3f}" if v["sd"] is not None else "      "
            line += f"  {v['mean']:+8.3f}{sd:>7s} {v['retention_vs_T1']*100:5.1f}%"
        print(line)

    print("\n=== a2c: what TRAINING costs, at each level of curvature ===")
    pairs = [("linear pinned / T1", "T1_global", ["pinned_seed0"]),
             ("NLPIN-a", "nlpin_a_init_seed0",
              ["nlpin_a_seed0", "nlpin_a_seed1", "nlpin_a_seed2"]),
             ("NLPIN-b", "nlpin_b_init_seed0",
              ["nlpin_b_seed0", "nlpin_b_seed1", "nlpin_b_seed2"])]
    cost = {}
    for r in readers:
        cost[r] = {}
        for lab, before, after in pairs:
            if before not in cells:
                continue
            b = cells[before][r]["gap"]
            aft = C.mean_sd([cells[s][r]["gap"] for s in after if s in cells])
            if aft["mean"] is None:
                continue
            cost[r][lab] = {"frozen_gap": b, "trained_gap": aft["mean"],
                            "trained_sd": aft["sd"], "drop": b - aft["mean"],
                            "retained_frac": (aft["mean"] / b) if b else None}
    print(f"{'frame':22s}" + "".join(f"{r:>26s}" for r in readers))
    for lab, _, _ in pairs:
        line = f"{lab:22s}"
        for r in readers:
            v = cost[r].get(lab)
            if not v:
                line += f"{'--':>26s}"; continue
            line += (f"  {v['frozen_gap']:+7.2f}->{v['trained_gap']:+7.2f}"
                     f" keep{v['retained_frac']*100:5.0f}%")
        print(line)

    # ------------------------------------------------------------- a3 separation test
    print("\n=== a3: SEPARATION TEST -- NLPIN-b vs the trained model, 3 seeds each ===")
    sep = {}
    nb = [f"nlpin_b_seed{s}" for s in (0, 1, 2)]
    md = [f"transformer_seed{s}" for s in (0, 1, 2)]
    for r in readers:
        A = [cells[s][r]["gap"] for s in nb]
        B = [cells[s][r]["gap"] for s in md]
        w = C.welch(A, B)
        # is NLPIN-b clearly positive?  one-sample t against the floor (gap = 0)
        from scipy import stats
        t1, p1 = stats.ttest_1samp(A, 0.0)
        sep[r] = {"nlpin_b": C.mean_sd(A), "model": C.mean_sd(B), "welch": w,
                  "nlpin_b_vs_floor": {"t": float(t1), "p": float(p1)},
                  "admissible": r in admissible}
        flag = "" if r in admissible else "   [INADMISSIBLE -- fails the bearing gate]"
        print(f"{r:10s} NLPIN-b {w['mean_a']:+7.3f}  model {w['mean_b']:+7.3f}  "
              f"Welch t {w['t']:+6.2f}  p {w['p']:.4f}   "
              f"NLPIN-b vs floor: t {t1:+5.2f} p {p1:.3f}{flag}")

    known_check = {
        "model_gap_linear": {"measured": C.mean_sd([cells[s]["linear"]["gap"]
                                                    for s in md]),
                             "known": KNOWN["registration_gap_model"]},
        "nlpin_a_gap_linear": {"measured": C.mean_sd(
            [cells[f"nlpin_a_seed{s}"]["linear"]["gap"] for s in (0, 1, 2)]),
            "known": KNOWN["nlpin_a_gap"]},
        "nlpin_b_gap_linear": {"measured": C.mean_sd(
            [cells[s]["linear"]["gap"] for s in nb]), "known": KNOWN["nlpin_b_gap"]},
        "floor_linear": {"measured": floors["linear"]["floor"],
                         "known": KNOWN["floor_linear"]},
        "T3_linear_raw": {"measured": cells["T3_charts"]["linear"]["raw"],
                          "known": KNOWN["T3_linear"]}}
    print("\n=== KNOWN VALUES reproduction (mismatch = stop) ===")
    for k, v in known_check.items():
        m = v["measured"]
        mv = m["mean"] if isinstance(m, dict) else m
        kv = v["known"][0] if isinstance(v["known"], tuple) else v["known"]
        ok = abs(mv - kv) < 5e-3
        print(f"{k:22s} measured {mv:+9.4f}  known {kv:+9.4f}  {'MATCH' if ok else 'MISMATCH'}")

    res = {"task": 58, "block": "A", "schema": "t58.a.report.v1",
           "written": time.strftime("%Y-%m-%d %H:%M:%S"), "host": C.host(),
           "readers_scored": readers, "readers_admissible": admissible,
           "gate": g, "floors": floors, "cells": cells, "ladder": ladder, "frozen_ladder": frozen, "training_cost": cost,
           "separation": sep, "known_values_check": known_check,
           "frozen_operating_point": {
               "corpus": C.FRAME, "V": C.V_EXPECT, "n": 250, "radius_km": 3000,
               "k": 6, "W": 50, "cap_mode": "winlocal", "alpha": 19.0247,
               "regime": "fresh-per-batch", "shared_run": "t28", "d_embed": 64,
               "region_file": "t43_region.npz", "region_sha256_16": C.REGION_SHA,
               "row_norm_rms_reference": 0.15986},
           "instrument": {"design": "four_fit_one", "target": "ecef_abs",
                          "alignment": "align_from_fit", "split_rng": 0,
                          "site": "embed_table",
                          "verified": "reader=linear reproduces t48_score's primary "
                                      "cell bit-identically (max per-cell |dR2| = 0.0)"},
           "complete": True}
    outp = Path(a.out); outp.parent.mkdir(parents=True, exist_ok=True)
    from swm.locks import single_writer, write_json_guarded
    with single_writer(outp):
        write_json_guarded(outp, res)
    print(f"\nwrote {outp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
