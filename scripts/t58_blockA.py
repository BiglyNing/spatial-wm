#!/usr/bin/env python3
"""
Task 58 Block A a1 -- registration on every subject, under every validated reader.

The deciding question: does the registration instrument read a frame, or only a
LINEARLY-ENCODED frame?  §53's c3 measured exactly this failure shape for the bearing
reader (kernel ridge retains 21% of its sensitivity on the curved rung and can no longer
separate the trained model from a model provably carrying a complete curved frame).  If
registration collapses the same way, its primary cell licenses claims about linear frames
only.

One process per subject.  Every cell is appended to the subject's JSONL the moment it is
scored, under an exclusive lock and an fsync, so a session that dies at 20% leaves 20% on
disk and readable with no memory of this one.

    python3 scripts/t58_blockA.py --subject nlpin_b_seed0
"""
from __future__ import annotations
import argparse, json, sys, time, traceback
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t58_common as C                                                   # noqa: E402
from task45_stage0 import summarise, SPLIT_RNG                           # noqa: E402

INSTR = "t58_blockA/registration_four_fit_one"
SCHEMA_CELL = "t58.a.cell.v1"
SCHEMA_SUM = "t58.a.subject_reader.v1"


def run_one(subject: str, readers, out: Path, redo: bool) -> int:
    w = C.world()
    xyz, region = w["xyz"], w["region"]
    E, label, sha = C.get_table(subject)
    if E.shape != (C.V_EXPECT, C.D):
        raise SystemExit(f"{subject}: table {E.shape}, expected {(C.V_EXPECT, C.D)}")
    cellp = out / f"cells_{subject}.jsonl"
    sump = out / f"summary_{subject}.jsonl"
    done = set()
    if sump.exists() and not redo:
        for l in sump.open():
            try:
                done.add(json.loads(l)["reader"])
            except Exception:
                pass
    rownorm_rms = float(np.sqrt((E ** 2).sum(1).mean()))
    print(f"[{subject}] {label}  rownorm_rms {rownorm_rms:.5f}  "
          f"already done: {sorted(done) or 'none'}", flush=True)
    for reader in readers:
        if reader in done:
            print(f"[{subject}] {reader}: on disk, skipped", flush=True)
            continue
        t0 = time.time()
        try:
            cells, meta, params = C.registration_cells(E, xyz, region, reader,
                                                       seed=SPLIT_RNG)
        except Exception:
            C.append_jsonl(sump, {
                "task": 58, "block": "A", "unit": "a1", "schema": SCHEMA_SUM,
                "subject": subject, "reader": reader, "failed": True,
                "error": traceback.format_exc()[-2000:], "host": C.host(),
                "provenance": C.prov(subject, reader, INSTR)})
            print(f"[{subject}] {reader}: FAILED\n{traceback.format_exc()}", flush=True)
            continue
        for key, c in cells.items():
            C.append_jsonl(cellp, {
                "task": 58, "block": "A", "unit": "a1", "schema": SCHEMA_CELL,
                "subject": subject, "reader": reader, "fold": key,
                "checkpoint": label, "sha256": sha, "d": C.D,
                "rownorm_rms": rownorm_rms, "split_rng": SPLIT_RNG,
                "provenance": C.prov(subject, reader, INSTR), "host": C.host(), **c})
        s = summarise(cells, "four_fit_one")["off_diagonal"]
        row = {"task": 58, "block": "A", "unit": "a1", "schema": SCHEMA_SUM,
               "subject": subject, "reader": reader, "failed": False,
               "checkpoint": label, "sha256": sha, "d": C.D,
               "rownorm_rms": rownorm_rms, "split_rng": SPLIT_RNG,
               "registration_raw": s["median"], "off_diagonal": s,
               "reader_params": {k: (float(v) if isinstance(v, (int, float, np.floating))
                                     else v) for k, v in (params or {}).items()},
               "median_pred_norm_ratio_p99": float(np.median(
                   [c["pred_norm_ratio_p99"] for c in cells.values()])),
               "median_eval_outside_fit_range_frac": float(np.median(
                   [c["eval_input_outside_fit_range_frac"] for c in cells.values()])),
               "seconds": time.time() - t0, "host": C.host(),
               "provenance": C.prov(subject, reader, INSTR)}
        C.append_jsonl(sump, row)
        print(f"[{subject}] {reader:9s} raw {s['median']:+9.4f}  "
              f"n_pos {s['n_positive']}/{s['n_cells']}  "
              f"p99 {row['median_pred_norm_ratio_p99']:6.2f}  "
              f"{row['seconds']:6.1f}s", flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", required=True)
    ap.add_argument("--readers", default=",".join(C.BLOCK_A_READERS))
    ap.add_argument("--out", default=str(C.OUT / "t58_blockA"))
    ap.add_argument("--redo", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    return run_one(a.subject, [r for r in a.readers.split(",") if r], out, a.redo)


if __name__ == "__main__":
    raise SystemExit(main())
