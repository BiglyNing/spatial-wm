#!/usr/bin/env python3
"""
Task 58 Block C c1 -- score the CORRECTED c2 run.

The first c2 run built the invented row ONCE from NLPIN-b's curved frame and handed it to
every subject.  The linear pinned arm -- added specifically as the POSITIVE CALIBRATION
-- was therefore fed a frame it has never seen, read x3.50 on land against §49's x1.11,
and was indistinguishable from its own all-zero-row control at x3.33.  The corrected run
(`t57_blockC.py c2`, each subject's row built from ITS OWN frame) is scored here.

Reference, from §49 d2 and quoted not remembered:
    linear pinned   x1.11 travel on land
                    x1.11 travel / x1.43 great-circle across water
    both negative controls doing the opposite.

Median over windows is the headline (multiplicative errors are ratios and a mean is
dominated by the worst window); the bootstrap CI is over WINDOWS, the resampling unit.

    python3 scripts/t58_blockC.py
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t58_common as C                                                # noqa: E402

BROKEN = Path("runs/sep09/t57_blockC/t57_c2_calib_seed0.jsonl")
FIXED = Path("runs/sep09/t57_blockC/t57_c2_calib2_seed0.jsonl")
REFERENCE = {"source": "§49 d2",
             "linear_pinned_land_travel": 1.11,
             "linear_pinned_water_travel": 1.11,
             "linear_pinned_water_gc": 1.43}
FIELDS = ("mult_err_travel", "mult_err_gc", "mult_err_travel_null_row",
          "mult_err_travel_zero_complement", "complement_sweep_log_sd",
          "frame_sweep_log_sd")


def boot_median(v, n=2000, seed=58):
    v = np.asarray([x for x in v if np.isfinite(x)], float)
    if v.size < 3:
        return {"median": float(np.median(v)) if v.size else None, "lo": None, "hi": None,
                "n": int(v.size)}
    rng = np.random.default_rng(seed)
    b = np.median(rng.choice(v, (n, v.size), replace=True), axis=1)
    return {"median": float(np.median(v)), "lo": float(np.percentile(b, 2.5)),
            "hi": float(np.percentile(b, 97.5)), "n": int(v.size)}


def digest(path: Path):
    rows = [json.loads(l) for l in path.open()]
    out = {}
    for kind in ("land", "water_crossed"):
        sel = [r for r in rows if r["kind"] == kind]
        for sub in sorted({s for r in rows for s in r["subjects"]}):
            cell = {f: boot_median([r["subjects"][sub][f] for r in sel
                                    if sub in r["subjects"]]) for f in FIELDS}
            cell["frame_kind"] = next((r["subjects"][sub].get("frame_kind") for r in sel
                                       if sub in r["subjects"]), None)
            cell["n_windows"] = len(sel)
            out[f"{kind}|{sub}"] = cell
    return rows, out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(C.OUT / "t58_blockC_c2.json"))
    a = ap.parse_args(argv)
    res = {"task": 58, "block": "C", "unit": "c1", "schema": "t58.c.c2.v1",
           "reference": REFERENCE, "host": C.host(),
           "written": time.strftime("%Y-%m-%d %H:%M:%S"), "arms": {}}
    for tag, p in (("corrected", FIXED), ("broken_first_draft", BROKEN)):
        if not p.exists():
            res["arms"][tag] = {"absent": str(p)}
            continue
        rows, dg = digest(p)
        res["arms"][tag] = {
            "path": str(p), "sha256": C.F.sha256_file(p)[:16],
            "n_records": len(rows), "cells": dg,
            "provenance": {"subject": "see cell", "site": "forward_pass",
                           "seed": 0, "reader": "none (behavioural)",
                           "protocol": "invented_city_d2", "instrument":
                           "t57_blockC/c2"}}
        print(f"\n=== {tag}  ({p.name}, {len(rows)} records) ===")
        print(f"{'cell':38s} {'x travel':>18s} {'x gc':>10s} {'null_row':>10s} "
              f"{'zero_row_ctl':>12s}")
        for k, v in dg.items():
            t, g = v["mult_err_travel"], v["mult_err_gc"]
            print(f"{k:38s} {t['median']:>7.2f} [{t['lo']:.2f},{t['hi']:.2f}] "
                  f"{g['median']:>10.2f} {v['mult_err_travel_null_row']['median']:>10.2f} "
                  f"{v['mult_err_travel_zero_complement']['median']:>12.2f}")
    outp = Path(a.out); outp.parent.mkdir(parents=True, exist_ok=True)
    from swm.locks import single_writer, write_json_guarded
    with single_writer(outp):
        write_json_guarded(outp, res)
    print(f"\nwrote {outp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
