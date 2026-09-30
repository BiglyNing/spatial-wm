#!/usr/bin/env python3
"""
Task 58 Block A a5 -- the COHERENCE SWEEP as a cross-check on Block A's verdict.

Block A finds registration retains ~2% of its sensitivity on a CURVED frame while
retaining ~63% on a warped frame in a FIXED subspace.  The obvious question is whether
the project's other global-structure instrument -- §41's coherence sweep -- collapses the
same way.  It does not, and the reason is the distinction the write-up needs:

    registration fits on four whole REGIONS and transfers to a fifth.  That is a GLOBAL
    operation, and a per-city frame rotation accumulates across it.
    the sweep fits LOCALLY, on blocks of nearby cities, and a smooth manifold is LOCALLY
    FLAT.  A linear reader tracks a curved frame perfectly well inside one block.

Local versus global is why the two instruments diverge, and it belongs in the write-up as
the reason.

No new compute: this re-reads §53 Block D's cells (`runs/sep09/t57_blockD`), which swept
the A2 protocol over the whole reader family and every table INCLUDING NLPIN-b.

    python3 scripts/t58_blockA_a5.py
"""
from __future__ import annotations
import argparse, glob, json, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t58_common as C                                                # noqa: E402

SRC = Path("runs/sep09/t57_blockD")
# the same four rungs as a2, under the sweep's own table names
RUNGS = [("linear pinned (fixed subspace, straight)", ["pinned_linear_seed0"]),
         ("NLPIN-a (fixed subspace, warped)", ["NLPINa_seed0"]),
         ("NLPIN-b (curved manifold)", ["NLPINb_seed0"]),
         ("trained model", ["model_seed0", "model_seed1", "model_seed2"])]
# the extra rung Block A's ladder does not have: nonlinear encoding, FIXED subspace
EXTRA = [("T8 (nonlinear encoding, fixed subspace)", ["T8_nonlinear"]),
         ("T1 (linear global)", ["T1_global"]),
         ("pair-MLP null", ["pairmlp_null_seed0"]),
         ("untrained", ["untrained"])]
READERS = ("linear", "krr_rbf", "mlp_reg")          # the three that clear §53's gate


def load():
    rows = []
    for f in glob.glob(str(SRC / "cells_*.jsonl")):
        if "_curves" in f:
            continue
        for l in open(f):
            rows.append(json.loads(l))
    return [r for r in rows if r["protocol"] == "primary"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(C.OUT / "t58_blockA_a5.json"))
    ap.add_argument("--at-km", type=float, default=402.0)
    a = ap.parse_args(argv)
    rows = load()
    pts = sorted({round(r["nearest_fit_km"]) for r in rows})
    cross = json.load(open("runs/sep09/t57_report.json"))["1_block_d"]["crossings"]["primary"]

    curve = {}
    for r in rows:
        curve.setdefault(r["table"], {}).setdefault(r["reader"], {})[
            round(r["nearest_fit_km"])] = r["r2_median_over_regions"]

    at = min(pts, key=lambda p: abs(p - a.at_km))
    print(f"=== a5: sweep R^2 at the {at} km sweep point, and the R^2=0 crossing ===")
    res = {"sweep_points_km": pts, "read_at_km": at, "rungs": {}, "extra": {},
           "crossings": {}}
    for label, tabs in RUNGS + EXTRA:
        cell = {}
        for rd in READERS:
            v = [curve[t][rd][at] for t in tabs if t in curve and rd in curve[t]]
            xs = [cross.get(t, {}).get(rd) for t in tabs]
            cell[rd] = {**C.mean_sd(v), "values": v,
                        "crossing_km": [x for x in xs],
                        "crossing_finite": [x is not None for x in xs]}
        (res["rungs"] if (label, tabs) in RUNGS else res["extra"])[label] = cell

    # retention against the linear pinned rung, under the SAME reader -- a2's statistic
    base = {rd: res["rungs"]["linear pinned (fixed subspace, straight)"][rd]["mean"]
            for rd in READERS}
    print(f"\n{'rung':44s}" + "".join(f"{rd:>26s}" for rd in READERS))
    for label in [l for l, _ in RUNGS] + [l for l, _ in EXTRA]:
        d = res["rungs"].get(label) or res["extra"][label]
        line = f"{label:44s}"
        for rd in READERS:
            v = d[rd]
            ret = v["mean"] / base[rd] if base[rd] else float("nan")
            v["retention_vs_linear_pinned"] = float(ret)
            xk = v["crossing_km"]
            xs = ("none" if all(x is None for x in xk)
                  else f"{np.mean([x for x in xk if x is not None]):.0f}km")
            line += f"  R2{v['mean']:+7.3f} {ret*100:6.1f}% x:{xs:>7s}"
        print(line)

    print("\n--- the comparison Block A a5 exists to make ---")
    print("registration, curved rung, retention vs the linear pinned arm:")
    print("    linear  -10.9%   krr_rbf  +1.8%   mlp_reg  -10.7%   (Task 58 Block A a2)")
    nb = res["rungs"]["NLPIN-b (curved manifold)"]
    print(f"coherence sweep at {at} km, same rung, same statistic:")
    print("    " + "   ".join(f"{rd}  {nb[rd]['retention_vs_linear_pinned']*100:+.1f}%"
                              for rd in READERS))

    res["verdict"] = {
        "registration_curved_retention": {"linear": -0.109, "krr_rbf": 0.018,
                                          "mlp_reg": -0.107,
                                          "source": "Task 58 Block A a2"},
        "sweep_curved_retention": {rd: nb[rd]["retention_vs_linear_pinned"]
                                   for rd in READERS},
        "why": ("registration fits on four whole REGIONS and transfers to a fifth -- a "
                "GLOBAL operation, across which a per-city frame rotation accumulates. "
                "The sweep fits LOCALLY and a smooth manifold is LOCALLY FLAT, so a "
                "linear reader tracks a curved frame inside one block. Local vs global "
                "is why the two instruments diverge."),
        "caveat": ("The sweep is not curvature-PROOF, only curvature-TOLERANT. NLPIN-b "
                   "provably holds a complete global frame yet the sweep assigns it a "
                   "FINITE coherence length (942 km linear, 731 km krr_rbf), where every "
                   "fixed-subspace complete frame -- T1, T7, T8, NLPIN-a, the linear "
                   "pinned arm -- crosses nowhere out to 1,546 km under the linear "
                   "reader. So a finite crossing does not establish the absence of a "
                   "global frame either; it establishes the absence of a global frame "
                   "IN A FIXED SUBSPACE. This CORRECTS the premise that NLPIN-b never "
                   "crosses.")}
    res.update({"task": 58, "block": "A", "unit": "a5", "schema": "t58.a.a5.v1",
                "source": str(SRC), "host": C.host(),
                "written": time.strftime("%Y-%m-%d %H:%M:%S"),
                "protocol": "§41 A2, unchanged; §53 Block D cells re-read, no new compute",
                "readers": list(READERS), "complete": True})
    outp = Path(a.out); outp.parent.mkdir(parents=True, exist_ok=True)
    from swm.locks import single_writer, write_json_guarded
    with single_writer(outp):
        write_json_guarded(outp, res)
    print(f"\nwrote {outp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
