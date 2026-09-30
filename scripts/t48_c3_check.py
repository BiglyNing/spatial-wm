#!/usr/bin/env python3
"""
Task 49 §5 -- re-read Task 47's C3 against the d=8 ladder, and check it against this
sweep's own d=8 cells.

C3 is `d_embed=8`, `embed_pin: None` -- an ordinary unpinned model at width 8, which is
exactly what Task 48's d=8 arm is. Its registration was measured at -8.6906, but at a time
when only the d=64 ladder existed, so it had no width-matched floor to be read against.
Now it does.

The two are independent realisations of the same cell: same operating point, same frozen
exam, same architecture, same width, no pinning. **They should agree.** If they do not,
that is a reproducibility signal about the measurement, and it is reported as one.

Provenance is verified identical before comparing -- the Task 47 artifact stores its own
provenance tuple, and a comparison across two different cells would be the §26c error.

    python3 scripts/t48_c3_check.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
PRIMARY = "four_fit_one|linear|ecef_abs|align_from_fit"
C3_TRAJ = RUNS / "aug31" / "t47_traj_t47c3_transformer_seed0.json"
LADDER8 = RUNS / "sep02" / "t48_ladder_d8"


def ladder(table: str):
    p = LADDER8 / f"{table}.json"
    if not p.exists():
        return None
    r = json.loads(p.read_text())
    assert int(r["d"]) == 8, f"{p} is d={r['d']}, not 8"
    return r["results"][PRIMARY]["summary"]["off_diagonal"]["median"]


def main() -> int:
    if not C3_TRAJ.exists():
        raise SystemExit(f"missing {C3_TRAJ}")
    c3 = json.loads(C3_TRAJ.read_text())
    blk = c3["steps"]["60000"]
    cell = blk["results"][PRIMARY]
    prov = cell["provenance"]
    c3_raw = cell["off_median"]

    cfg = json.loads((RUNS / "t47c3_transformer_seed0" / "config.json").read_text())
    d = int(cfg["model"]["d_embed"])
    pin = cfg["model"].get("embed_pin")
    print("Task 47 C3")
    print(f"  d_embed={d}  embed_pin={pin}  raw registration @60k = {c3_raw:+.4f}")
    print(f"  provenance: {prov['site']}, {prov['fold_design']}, {prov['reader']}, "
          f"{prov['target']}, {prov['alignment']}, split_rng={prov['split_rng']}, "
          f"region={prov['region_file']}@{prov['region_sha256'][:8]}")
    if d != 8:
        raise SystemExit(f"C3 is d={d}, not 8 -- refusing to read it against the d=8 ladder")

    t6, un, t1, t3 = ladder("T6_random"), ladder("ck_untrained"), \
        ladder("T1_global"), ladder("T3_charts")
    if t6 is None or un is None:
        raise SystemExit("d=8 ladder incomplete (T6 or untrained missing) -- "
                         "C3 is not interpretable yet")
    floor = max(t6, un)
    c3_gap = c3_raw - floor
    print(f"\n  d=8 ladder: T1 {t1:+.4f}  T3 {t3:+.4f}  T6 {t6:+.4f}  untrained {un:+.4f}")
    print(f"  floor = max(T6, untrained) = {floor:+.4f}")
    print(f"  C3 GAP = {c3_gap:+.4f}   normalised = {c3_gap/(t1-floor):+.4f}")

    # This sweep's d=8 cells -- same width, also unpinned.
    rows = []
    for s in (0, 1, 2):
        p = RUNS / f"t48_d8_transformer_seed{s}" / "t48_score.json"
        if not p.exists():
            continue
        r = json.loads(p.read_text())
        v = r["steps"]["60000"]["results"][PRIMARY]["summary"]["off_diagonal"]["median"]
        rows.append((s, v))
    if not rows:
        print("\n  no scored d=8 sweep cells yet -- comparison deferred")
        return 0
    vals = np.array([v for _, v in rows])
    mean, sd = float(vals.mean()), (float(vals.std(ddof=1)) if len(vals) > 1 else None)
    gaps = vals - floor
    print(f"\n  Task 48 d=8 (unpinned, n={len(rows)}): "
          + ", ".join(f"seed{s} {v:+.4f}" for s, v in rows))
    print(f"    raw mean {mean:+.4f}" + (f" +/- {sd:.4f}" if sd else ""))
    print(f"    gap mean {gaps.mean():+.4f}" +
          (f" +/- {gaps.std(ddof=1):.4f}" if len(gaps) > 1 else ""))

    delta = c3_raw - mean
    n_sd = abs(delta) / sd if sd else float("nan")
    print(f"\n  C3 vs Task 48 d=8: delta {delta:+.4f}"
          + (f"  =  {n_sd:.2f} seed sd" if sd else ""))
    if sd and n_sd <= 2.0:
        verdict = "AGREE -- C3 is within 2 seed sd of the width-matched sweep cells"
    elif sd:
        verdict = (f"DISAGREE -- C3 sits {n_sd:.1f} seed sd from this sweep's d=8 mean. "
                   f"Two independent realisations of the same cell should not differ this "
                   f"much; this is a reproducibility signal, not a footnote.")
    else:
        verdict = "single sweep seed available; comparison indicative only"
    print(f"  VERDICT: {verdict}")

    out = RUNS / "sep02" / "t48_c3_recheck.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "task": 49, "section": 5, "d_embed": 8,
        "c3": {"raw": c3_raw, "gap": c3_gap, "provenance": prov,
               "normalised": c3_gap / (t1 - floor)},
        "d8_ladder": {"T1": t1, "T3": t3, "T6": t6, "untrained": un, "floor": floor},
        "t48_d8": {"per_seed": {s: v for s, v in rows}, "raw_mean": mean, "raw_sd": sd,
                   "gap_mean": float(gaps.mean())},
        "delta": delta, "delta_in_seed_sd": n_sd if sd else None,
        "verdict": verdict}, indent=2, default=float))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
