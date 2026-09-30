#!/usr/bin/env python3
"""
Task 59 -- assemble the deliverable from the Block A/B artifacts.

Reads ONLY `runs/sep12/t59_blockAB/*_curves.jsonl` and `runs/sep12/t59_A0.json`.
Never `check_runs.py`, never a console log.

Emits
  the subject x spacing x reader table, with R^2, city-bootstrap CI, train R^2
  the crossing point per (subject, reader), with CI and regime
  the frozen/trained delta for every synthetic that has both
  the matched-vs-unmatched comparison for the model, which is what decides whether
  §41b's 604.5 +/- 88.8 km stands, moves, or is withdrawn

    python3 scripts/t59_report.py
"""
from __future__ import annotations

import glob, json, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
AB = ROOT / "runs" / "sep12" / "t59_blockAB"
OUT = ROOT / "runs" / "sep12" / "t59_report.json"
READERS = ("linear", "krr_rbf", "mlp_reg")
PUBLISHED = {"linear": (604.5, 88.8), "krr_rbf": (642.4, 70.4), "mlp_reg": (697.8, 55.4)}
FROZEN_TRAINED = [("T3k5_init", "T3k5_trained"), ("T3k20_init", "T3k20_trained"),
                  ("T3k50_init", "T3k50_trained")]


def load_curves():
    cur = {}
    for f in sorted(glob.glob(str(AB / "*_curves.jsonl"))):
        for line in Path(f).read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("protocol") != "primary":
                continue
            key = (r["table"], r["reader"], bool(r["matched_count"]))
            # last writer wins, so a re-run supersedes cleanly
            cur[key] = r
    return cur


def fmt_cross(r):
    if r is None:
        return "—"
    if r["coherence_length_km"] is None:
        return f"none ({r['regime']})"
    ci = r["coherence_length_ci95_km"]
    s = f"{r['coherence_length_km']:.1f}"
    if ci:
        s += f" [{ci[0]:.0f}–{ci[1]:.0f}]"
    return s


def main() -> int:
    cur = load_curves()
    if not cur:
        raise SystemExit(f"no curves under {AB}")
    subjects, rep = [], {"task": "t59_report", "schema": "t59.report.v1",
                         "written": time.strftime("%F %T"), "n_curves": len(cur)}
    seen = []
    for (t, rd, m) in cur:
        if (t, m) not in seen:
            seen.append((t, m))
    # ---------------------------------------------------------------- crossings
    print("\n=== CROSSING POINT per (subject, reader) — matched count control ===")
    print(f"{'subject':18s}{'linear':>26s}{'krr_rbf':>26s}{'mlp_reg':>26s}")
    cross = {}
    for (t, m) in seen:
        if not m:
            continue
        row = {rd: cur.get((t, rd, True)) for rd in READERS}
        cross[t] = {rd: (None if row[rd] is None else row[rd]["coherence_length_km"])
                    for rd in READERS}
        cross[t]["_ci"] = {rd: (None if row[rd] is None
                                else row[rd]["coherence_length_ci95_km"])
                           for rd in READERS}
        cross[t]["_regime"] = {rd: (None if row[rd] is None else row[rd]["regime"])
                               for rd in READERS}
        print(f"{t:18s}" + "".join(f"{fmt_cross(row[rd]):>26s}" for rd in READERS))
    rep["crossings_matched"] = cross

    print("\n=== UNMATCHED (same code path), for the within-path comparison ===")
    unm = {}
    for (t, m) in seen:
        if m:
            continue
        row = {rd: cur.get((t, rd, False)) for rd in READERS}
        unm[t] = {rd: (None if row[rd] is None else row[rd]["coherence_length_km"])
                  for rd in READERS}
        print(f"{t:18s}" + "".join(f"{fmt_cross(row[rd]):>26s}" for rd in READERS))
    rep["crossings_unmatched"] = unm

    # ------------------------------------------------- model arm, matched vs not
    print("\n=== §41b DECISION: model 3-seed mean crossing, unmatched vs matched ===")
    dec = {}
    for rd in READERS:
        um = [unm[f"model_seed{s}"][rd] for s in (0, 1, 2)
              if f"model_seed{s}" in unm and unm[f"model_seed{s}"][rd] is not None]
        mm = [cross[f"model_seed{s}"][rd] for s in (0, 1, 2)
              if f"model_seed{s}" in cross and cross[f"model_seed{s}"][rd] is not None]
        d = {"unmatched_seeds": um, "matched_seeds": mm,
             "unmatched_mean": float(np.mean(um)) if um else None,
             "unmatched_sd": float(np.std(um, ddof=1)) if len(um) > 1 else None,
             "matched_mean": float(np.mean(mm)) if mm else None,
             "matched_sd": float(np.std(mm, ddof=1)) if len(mm) > 1 else None,
             "published_mean": PUBLISHED[rd][0], "published_sd": PUBLISHED[rd][1]}
        if d["matched_mean"] is not None and d["unmatched_mean"] is not None:
            d["shift_km"] = d["matched_mean"] - d["unmatched_mean"]
            pooled = np.hypot(d["unmatched_sd"] or 0, d["matched_sd"] or 0)
            d["shift_within_seed_sd"] = bool(abs(d["shift_km"]) <= (pooled or np.inf))
        dec[rd] = d
        print(f"  {rd:9s} unmatched {d['unmatched_mean'] if d['unmatched_mean'] is None else round(d['unmatched_mean'],1)}"
              f" ± {None if d['unmatched_sd'] is None else round(d['unmatched_sd'],1)}"
              f"   matched {d['matched_mean'] if d['matched_mean'] is None else round(d['matched_mean'],1)}"
              f" ± {None if d['matched_sd'] is None else round(d['matched_sd'],1)}"
              f"   published {PUBLISHED[rd][0]} ± {PUBLISHED[rd][1]}"
              f"   shift {None if d.get('shift_km') is None else round(d['shift_km'],1)} km")
    rep["decision_41b"] = dec

    # ------------------------------------------------- frozen / trained deltas
    print("\n=== FROZEN / TRAINED DELTA (matched control) ===")
    delta = {}
    for fz, tr in FROZEN_TRAINED:
        for rd in READERS:
            a, b = cur.get((fz, rd, True)), cur.get((tr, rd, True))
            if a is None or b is None:
                continue
            ka = a["coherence_length_km"]; kb = b["coherence_length_km"]
            # R^2 at the 402 km rung, the statistic §54d states its ladder over
            ia = int(np.argmin([abs(x - 401.8) for x in a["nearest_fit_km"]]))
            ib = int(np.argmin([abs(x - 401.8) for x in b["nearest_fit_km"]]))
            delta[f"{fz}->{tr}|{rd}"] = {
                "frozen_cross": ka, "trained_cross": kb,
                "frozen_regime": a["regime"], "trained_regime": b["regime"],
                "frozen_r2_at_402": a["r2"][ia], "trained_r2_at_402": b["r2"][ib],
                "delta_r2_at_402": b["r2"][ib] - a["r2"][ia],
            }
            print(f"  {fz:12s}->{tr:15s} {rd:9s} "
                  f"cross {('none' if ka is None else f'{ka:.0f}'):>6s} -> "
                  f"{('none' if kb is None else f'{kb:.0f}'):>6s}   "
                  f"R2@402 {a['r2'][ia]:+.4f} -> {b['r2'][ib]:+.4f} "
                  f"(Δ {b['r2'][ib]-a['r2'][ia]:+.4f})")
    rep["frozen_trained_delta"] = delta

    # ------------------------------------------------- the big table
    print("\n=== SUBJECT x SPACING x READER (matched control) ===")
    tbl = {}
    for (t, m) in seen:
        if not m:
            continue
        for rd in READERS:
            r = cur.get((t, rd, True))
            if r is None:
                continue
            tbl[f"{t}|{rd}"] = {
                "nearest_fit_km": r["nearest_fit_km"], "r2": r["r2"],
                "r2_sd_over_draws": r.get("r2_sd_over_draws"),
                "train_r2_median": r.get("train_r2_median"),
                "train_r2_min": r.get("train_r2_min"),
                "N_fit_mean": r.get("N_fit_mean"),
                "crossing_km": r["coherence_length_km"],
                "crossing_ci95": r["coherence_length_ci95_km"],
                "regime": r["regime"],
                "void_failed_train_fit": r.get("void_failed_train_fit"),
                "checkpoint": r["checkpoint"],
                "provenance": r.get("provenance"),
            }
    rep["table"] = tbl

    # COMPLETENESS, enforced here rather than in stage_check: `stage()` verifies that a
    # curves file EXISTS and is current, and each job appends its first reader's curve
    # long before the other two land -- so the stage reads OK on a third-finished shard.
    # The report is the right place for "every (subject, reader) cell is present".
    expected = [t for (t, m) in seen if m]
    missing = [f"{t}|{rd}" for t in expected for rd in READERS
               if (t, rd, True) not in cur]
    rep["expected_subjects_matched"] = expected
    rep["missing_cells"] = missing
    rep["complete"] = not missing
    if missing:
        print(f"\n  INCOMPLETE: {len(missing)} missing matched cells: "
              f"{missing[:8]}{'...' if len(missing) > 8 else ''}")

    voids = [k for k, v in tbl.items() if v.get("void_failed_train_fit")]
    rep["void_cells"] = voids
    print(f"  {len(tbl)} (subject, reader) curves; VOID (failed train fit): "
          f"{voids if voids else 'none'}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rep, indent=2, default=float))
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
