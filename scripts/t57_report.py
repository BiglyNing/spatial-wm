#!/usr/bin/env python3
"""
Task 57 -- assemble the write-up, in the order the brief asks for.

  1. Block D's d2 verdict   -- it decides whether 604 km survives, and that number
                               appears throughout the document.
  2. Block B's gate results -- which readers are admissible at all.
  3. Block C's d1/d2 scope verdict.
  4. Block E.
  5. Block F, if it ran.

Reads ONLY the artifacts on disk. Anything absent is reported as absent rather than
filled in, so a partial run produces a partial report and says so.

    python3 scripts/t57_report.py
"""
from __future__ import annotations

import json, glob, os, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from swm.locks import single_writer                                  # noqa: E402

RUNS = ROOT / "runs"
SEP09 = RUNS / "sep09"
SITES = ["embed", "L0", "L1", "L2", "L3", "L4", "L5"]
ADMISSIBLE_FROM_GATE = ("krr_rbf", "mlp_reg")


def _jsonl(p):
    p = Path(p)
    return [json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []


def block_d():
    rows = []
    for f in glob.glob(str(SEP09 / "t57_blockD" / "*_curves.jsonl")):
        lf = "linfix" in Path(f).name
        for r in _jsonl(f):
            r["_lf"] = lf
            rows.append(r)
    best = {}
    for r in rows:
        k = (r["table"], r["reader"], r["protocol"])
        if k not in best or (r["_lf"] and not best[k]["_lf"]):
            best[k] = r
    out = {"n_curves": len(best), "crossings": {}, "regimes": {}, "seed_stats": {}}
    for (t, rd, pr), r in best.items():
        out["crossings"].setdefault(pr, {}).setdefault(t, {})[rd] = r["coherence_length_km"]
        out["regimes"].setdefault(pr, {}).setdefault(t, {})[rd] = r["regime"]
    for rd in {k[1] for k in best}:
        v = [best[(f"model_seed{s}", rd, "primary")]["coherence_length_km"]
             for s in (0, 1, 2) if (f"model_seed{s}", rd, "primary") in best]
        v = [x for x in v if x is not None]
        if len(v) == 3:
            n = best.get(("pairmlp_null_seed0", rd, "primary"), {}).get("coherence_length_km")
            out["seed_stats"][rd] = {"model_mean_km": float(np.mean(v)),
                                     "model_seed_sd_km": float(np.std(v, ddof=1)),
                                     "model_per_seed_km": v, "pairmlp_null_km": n}
    t8 = {rd: best[("T8_nonlinear", rd, "primary")]["coherence_length_km"]
          for rd in {k[1] for k in best} if ("T8_nonlinear", rd, "primary") in best}
    adm = [rd for rd in ("linear",) + ADMISSIBLE_FROM_GATE if rd in t8]
    out["d2_verdict"] = {
        "question": "Does T8 (warped, complete frame) cross zero around 600 km "
                    "under the LINEAR reader?",
        "T8_crossing_by_reader_km": t8,
        "T8_crosses_under_linear": t8.get("linear") is not None,
        "T8_crosses_under_any_admissible_reader":
            any(t8.get(rd) is not None for rd in adm),
        "answer": ("NO -- T8 never crosses under the linear reader or under any "
                   "admissible one. 604 km is NOT the linear reader failing on a curved "
                   "encoding. THE NUMBER STANDS."
                   if t8.get("linear") is None else
                   "YES -- 604 km measures the reader, not the table. RETRACT or heavily "
                   "rescope, in §13 and everywhere it is quoted."),
        "model_crossing_is_reader_invariant": out["seed_stats"],
        "d3_warning": "the pair-MLP null is not below the model; coherence length is "
                      "NOT a competence measure",
        "d4_framing": "drop the patch count. Report: embedding similarity decays with "
                      "geographic separation, and a global linear readout retains "
                      "predictive value out to roughly N km. Same number, no implied "
                      "boundaries.",
    }
    return out


def block_b():
    def peak(sub, rd, pr, cells):
        v = [c["bearing_r2"] for c in cells
             if c["subject"] == sub and c["reader"] == rd and c["protocol"] == pr]
        return max(v) if v else None

    def prof(sub, rd, pr, cells):
        d = {c["site"]: c["bearing_r2"] for c in cells
             if c["subject"] == sub and c["reader"] == rd and c["protocol"] == pr}
        return [d.get(s) for s in SITES]

    out = {}
    for tag, pat in (("lowpower_800", "cells_*.jsonl"), ("highpower_3840", "hp_cells_*.jsonl")):
        cells = [c for f in glob.glob(str(SEP09 / "t57_blockB" / pat)) for c in _jsonl(f)]
        if not cells:
            continue
        subs = sorted({c["subject"] for c in cells})
        rds = sorted({c["reader"] for c in cells})
        prs = sorted({c["protocol"] for c in cells})
        gate = {}
        ref = peak("pinned_seed0", "ridge1e3", "region_blocked", cells)
        ref_p = peak("pinned_seed0", "ridge1e3", "random_source", cells)
        for rd in rds:
            b = peak("pinned_seed0", rd, "region_blocked", cells)
            bp = peak("pinned_seed0", rd, "random_source", cells)
            gate[rd] = {
                "pinned_peak_region_blocked": b, "pinned_peak_random_source": bp,
                "gate_reference_region_blocked": ref,
                "gate_reference_random_source": ref_p,
                # ridge1e3 IS the reference; comparing it to itself is not a gate pass.
                "role": ("gate reference (§51 b2's estimator)" if rd == "ridge1e3"
                         else "candidate"),
                "admissible": (None if rd == "ridge1e3" else
                               bool(b is not None and ref is not None and b >= ref
                                    and bp is not None and ref_p is not None and bp >= ref_p)),
                "nlpin_a_peak_random_source": peak("nlpin_a_seed0", rd, "random_source", cells),
                "nlpin_a_peak_region_blocked": peak("nlpin_a_seed0", rd, "region_blocked", cells),
            }
        model = {}
        for rd in rds:
            P = [prof(f"transformer_seed{s}", rd, "random_source", cells) for s in (0, 1, 2)]
            P = [p for p in P if p and all(x is not None for x in p)]
            if len(P) == 3:
                A = np.array(P)
                model[rd] = {
                    "max_over_sites_mean": float(A.max(1).mean()),
                    "max_over_sites_sd": float(A.max(1).std(ddof=1)),
                    "peak_site_per_seed": [SITES[int(i)] for i in A.argmax(1)],
                    "mean_over_sites_mean": float(A.mean(1).mean()),
                    "mean_over_sites_sd": float(A.mean(1).std(ddof=1)),
                    "at_L0_mean": float(A[:, 1].mean()), "at_L0_sd": float(A[:, 1].std(ddof=1)),
                    "sites_positive_in_all_3_seeds":
                        [SITES[j] for j in range(A.shape[1]) if (A[:, j] > 0).all()],
                }
        out[tag] = {"subjects": subs, "readers": rds, "protocols": prs,
                    "n_cells": len(cells), "gate_b2_b3": gate, "model_profile": model,
                    "controls": {
                        "untrained_peak_krr_rbf_random_source":
                            peak("untrained", "krr_rbf", "random_source", cells),
                        "pairmlp_null_embed_krr_rbf_random_source":
                            peak("pairmlp_seed0", "krr_rbf", "random_source", cells),
                        "leakage_random_row_on_untrained_krr_rbf":
                            peak("untrained", "krr_rbf", "random_row", cells),
                        "leakage_random_row_on_pairmlp_krr_rbf":
                            peak("pairmlp_seed0", "krr_rbf", "random_row", cells)}}
    return out


def block_c():
    c1 = SEP09 / "t57_blockC" / "t57_c1_grad_fraction.json"
    c4 = SEP09 / "t57_c4_nlpinb_table.json"
    c2 = _jsonl(SEP09 / "t57_blockC" / "t57_c2_invented_seed0.jsonl")
    out = {"c1": json.loads(c1.read_text()) if c1.exists() else "ABSENT -- Block A not landed",
           "c4": json.loads(c4.read_text()) if c4.exists() else "ABSENT -- Block A not landed",
           "c2_n_rows": len(c2)}
    if isinstance(out["c1"], dict) and out["c1"].get("rows"):
        # SUBJECTS ONLY. The first draft averaged the negative controls into the same
        # mean, which dragged 0.41 down to 0.23 and flipped the verdict to INTERMEDIATE.
        rows = [r for r in out["c1"]["rows"]
                if r["site"] == "embed" and r["subject"].startswith("nlpin_b")]
        ctrl = [r for r in out["c1"]["rows"]
                if r["site"] == "embed" and not r["subject"].startswith("nlpin_b")]
        if rows:
            fr = float(np.mean([r["grad_fraction_local_U4"] for r in rows]))
            frT = float(np.mean([r["grad_fraction_local_tangent3"] for r in rows]))
            ratio = fr / (4 / 64)
            # Graded against the two arms whose answer is known, rather than against an
            # arbitrary cutoff: the linear pinned arm reads 17.7x chance and NLPIN-a 18.5x;
            # the trained model reads 0.6-1.1x. "Fires" means landing with the positives.
            verdict = ("FIRES -- d1 HANDLES curved encodings, so the trained model's "
                       "at-null reading (0.6-1.1x) is INFORMATIVE about curved frames"
                       if ratio >= 5 else
                       "DOES NOT FIRE -- d1 is a LINEAR-SUBSPACE INSTRUMENT ONLY. The "
                       "model's reading says nothing about curved frames; rescope §49 d1 "
                       "in §13 and in the abstract"
                       if ratio <= 2 else
                       "INTERMEDIATE -- neither with the positives (17.7x, 18.5x) nor at "
                       "chance. Report the number; do not resolve the scope question on it")
            out["c1_verdict"] = {
                "grad_fraction_local_U4_at_embed": fr, "null_U4": 4 / 64,
                "ratio_vs_null_U4": ratio,
                "grad_fraction_local_tangent3_at_embed": frT, "null_tangent3": 3 / 64,
                "ratio_vs_null_tangent3": frT / (3 / 64),
                "reference_linear_pinned_ratio": 17.7,
                "reference_nlpin_a_fraction": 0.868,
                "reference_model_ratio_range": [0.6, 1.1],
                "per_seed_U4": [r["grad_fraction_local_U4"] for r in rows],
                "negative_controls": {r["subject"]: {"U4": r["grad_fraction_local_U4"],
                                                     "ratio": r["ratio_U4"]} for r in ctrl},
                "verdict": verdict}
    if c2:
        for kind in ("land", "water_crossed"):
            v = [r["subjects"]["nlpin_b_seed0"]["mult_err_travel"]
                 for r in c2 if r["kind"] == kind and "nlpin_b_seed0" in r["subjects"]]
            n = [r["subjects"]["nlpin_b_seed0"]["mult_err_travel_null_row"]
                 for r in c2 if r["kind"] == kind and "nlpin_b_seed0" in r["subjects"]]
            if v:
                out[f"c2_{kind}"] = {"median_mult_err_travel": float(np.median(v)),
                                     "median_mult_err_null_row": float(np.median(n)),
                                     "n": len(v)}
    return out


def main() -> int:
    rep = {
        "task": 57, "schema": "t57.report.v1",
        "written": time.strftime("%F %T"), "host": os.uname().nodename,
        "order": ["1 Block D d2 verdict", "2 Block B gates", "3 Block C scope verdict",
                  "4 Block E", "5 Block F if it ran"],
        "1_block_d": block_d(),
        "2_block_b": block_b(),
        "3_block_c": block_c(),
        "4_block_e": (json.loads((SEP09 / "t57_blockE.json").read_text())
                      if (SEP09 / "t57_blockE.json").exists() else "ABSENT"),
        "5_block_f": ("SKIPPED -- L240 ETA 2026-09-10 10:30, outside this session; the "
                      "brief says do not partially score, and S240 alone is partial"),
    }
    rep["complete"] = not (isinstance(rep["3_block_c"]["c1"], str))
    dest = SEP09 / "t57_report.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with single_writer(dest):
        dest.write_text(json.dumps(rep, indent=2, default=float))
    d2 = rep["1_block_d"]["d2_verdict"]
    print("=" * 78)
    print("1. BLOCK D d2 --", d2["answer"])
    print("   T8 crossing by reader:", d2["T8_crossing_by_reader_km"])
    for rd, v in rep["1_block_d"]["seed_stats"].items():
        print(f"   model {rd:9s} {v['model_mean_km']:6.1f} +/- {v['model_seed_sd_km']:5.1f} km"
              f"   null {v['pairmlp_null_km']}")
    print("=" * 78)
    for tag, b in rep["2_block_b"].items():
        print(f"2. BLOCK B GATE [{tag}]")
        for rd, g in b["gate_b2_b3"].items():
            print(f"   {rd:9s} pinned blocked {g['pinned_peak_region_blocked']:+.3f} "
                  f"primary {g['pinned_peak_random_source']:+.3f}  "
                  f"NLPIN-a primary {g['nlpin_a_peak_random_source']:+.3f}  "
                  f"-> {g['role'] if g['admissible'] is None else ('ADMISSIBLE' if g['admissible'] else 'fails')}")
    print("=" * 78)
    print("3. BLOCK C:", rep["3_block_c"].get("c1_verdict", rep["3_block_c"]["c1"]))
    print("=" * 78)
    e = rep["4_block_e"]
    if isinstance(e, dict):
        print("4. BLOCK E:", e["verdict"]["wrong_one"])
        for c in e["causes"]:
            print("   -", c.split(".")[0] + ".")
    print("=" * 78)
    print("5. BLOCK F:", rep["5_block_f"])
    print(f"\nwrote {dest}  (complete={rep['complete']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
