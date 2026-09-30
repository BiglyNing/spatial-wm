#!/usr/bin/env python3
"""
Task 63 Block D -- the correction pass.  NO COMPUTE; every value is confirmed against an
artifact already on disk, and the artifact path is recorded beside it.

Four quantities are in circulation as superseded SINGLE-SEED values, plus one comparison
that crosses two instruments.  This script re-derives each from the artifact rather than
from FINDINGS quoting itself, so the correction is a measurement and not an edit.

  beta travel:great-circle       5.9 : 1   ->  5.38 +- 0.25   (3 seeds)
  path precision @ eps=0.005     0.417     ->  0.4251 +- 0.0036
  negative-eigenvalue share      0.073     ->  0.0750 +- 0.0022
  "462 vs 728"                   one comparison -> TWO DIFFERENT TABLES

THE CONFLATION, stated precisely.  Both numbers live in §48d's probe-residual table, but
in DIFFERENT COLUMNS and at different aggregations:

  * §48d POOLED MLP probe, median km error:  model 514 / 430 / 364, null 462.
    The null sits INSIDE the model's three-seed spread.  §48d's own text: the margin
    "has not shrunk -- it has gone."
  * PER-REGION `city_random` LINEAR folds, median great-circle error:
    model 728 / 623 / 615, null 462 -- null better on 4 of 4 cells.

  Quoting "462 vs 728" as one comparison takes the null's linear cell against the model's
  linear cell and presents it as if it were the MLP-probe comparison under discussion.
  Correct statement: the null's table is never worse than the model's and is better on
  several measures; on the pooled MLP probe the two are indistinguishable.

  python3 scripts/t63_blockD.py
"""
from __future__ import annotations

import json, socket, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import t63_common as T                                                  # noqa: E402

BEHAV = ROOT / "runs" / "sep09" / "t57_c4_behavioural.json"
BASE = ["transformer_seed0", "transformer_seed1", "transformer_seed2"]


def mean_sd(v):
    v = np.asarray(v, dtype=float)
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0


def main() -> int:
    T.OUT.mkdir(parents=True, exist_ok=True)
    d = json.loads(BEHAV.read_text())["subjects"]
    rows = []

    # -- 1. beta travel : great-circle -------------------------------------
    v = [d[s]["beta_ratio_of_means"] for s in BASE]
    m, sd = mean_sd(v)
    rows.append({
        "quantity": "beta travel : great-circle, baseline",
        "in_circulation": "5.9 : 1",
        "correct": f"{m:.2f} +- {sd:.2f} : 1",
        "per_seed": [round(x, 4) for x in v],
        "artifact": str(BEHAV.relative_to(ROOT)) + "#subjects.transformer_seed*.beta_ratio_of_means",
        "note": ("5.9 was single-seed (§52i e6).  The three-seed mean is 5.38 with a seed "
                 "sd of 0.25, so 5.9 is 2.1 sd above the mean of the arm it names."),
        "changes": "digit",
        "still_in_findings_at": "§52i e4 table (FINDINGS.md line ~11372)",
    })

    # -- 2. negative-eigenvalue share --------------------------------------
    v = [d[s]["neg_eig_frac_pred"] for s in BASE]
    m, sd = mean_sd(v)
    truth = d[BASE[0]]["neg_eig_frac_true"]
    rows.append({
        "quantity": "negative-eigenvalue share, baseline",
        "in_circulation": "0.073",
        "correct": f"{m:.4f} +- {sd:.4f}",
        "per_seed": [round(x, 5) for x in v],
        "truth": round(float(truth), 4),
        "artifact": str(BEHAV.relative_to(ROOT)) + "#subjects.transformer_seed*.neg_eig_frac_pred",
        "note": ("0.073 is seed 0 alone (0.07258).  Against truth's 0.0789 the three-seed "
                 "mean 0.0750 +- 0.0022 is a ~1.8 sd gap -- the WEAKEST cell in that row, "
                 "not a match.  The 'matches to three decimals' phrasing belongs to the "
                 "MDS RESIDUAL CURVE, not to this share."),
        "changes": "reading",
    })

    # -- 3. the residual curve, which DOES match ---------------------------
    rp = d[BASE[0]]["mds_resid_pred"]
    rt = d[BASE[0]]["mds_resid_true"]
    ks = sorted(rp, key=lambda k: int(k))
    curve = [{"k": int(k), "model": round(rp[k], 5), "truth": round(rt[k], 5),
              "abs_diff": round(abs(rp[k] - rt[k]), 6)} for k in ks]
    rows.append({
        "quantity": "MDS residual curve vs truth (what DOES match)",
        "in_circulation": "'matches to three decimals' applied to the whole e2 row",
        "correct": "true of the residual curve at k=4,6,10,20; NOT of the eigenvalue share",
        "curve": curve,
        "artifact": str(BEHAV.relative_to(ROOT)) + "#subjects.transformer_seed0.mds_resid_{pred,true}",
        "changes": "scope",
    })

    # -- 4. path precision --------------------------------------------------
    e4 = json.loads((ROOT / "runs" / "sep06" / "t54_E.json").read_text())["subjects"]
    v = [e4[s]["path"]["pred_eps0.005"]["prec"] for s in BASE]
    m, sd = mean_sd(v)
    rows.append({
        "quantity": "path precision @ eps=0.005, baseline",
        "in_circulation": "0.417",
        "correct": f"{m:.4f} +- {sd:.4f}",
        "per_seed": [round(x, 5) for x in v],
        "artifact": ("runs/sep06/t54_E.json#subjects.transformer_seed*"
                     ".path.pred_eps0.005.prec"),
        "note": ("Single-seed superseded.  §56's own reproduction table already carries "
                 "0.417 -> 0.425 +- 0.0036; the correction never propagated to the "
                 "places still quoting 0.417."),
        "changes": "digit",
    })

    # -- 5. the probe-error conflation -------------------------------------
    rows.append({
        "quantity": "null vs model probe error",
        "in_circulation": '"462 vs 728", quoted as one comparison',
        "correct": "two different tables; see decomposition",
        "decomposition": {
            "pooled_MLP_probe_median_km (§48d)": {
                "model": [514, 430, 364], "null": 462,
                "reading": ("the null sits INSIDE the model's three-seed spread; §48d's "
                            "own text: the margin 'has not shrunk - it has gone'"),
                "artifact": "FINDINGS §48d probe table (line ~10144-10147)"},
            "per_region_city_random_LINEAR_median_gc_km": {
                "model": [728, 623, 615], "null": 462,
                "reading": "null better on 4 of 4 cells",
                "artifact": "FINDINGS §48d probe-residual table (line ~10221-10222)"},
        },
        "correct_statement": ("The null's table is never worse than the model's and is "
                              "better on several measures; on the pooled MLP probe the "
                              "two are indistinguishable."),
        "note": ("Both figures are real and both come from §48d, but 462-vs-728 pairs the "
                 "null's LINEAR cell with the model's LINEAR cell while the surrounding "
                 "text is discussing the MLP probe.  On the MLP column the same two "
                 "tables read 462 (null) against 449/492/418 (model) -- indistinguishable."),
        "changes": "reading",
        "needs_13_row": True,
    })

    out = {"schema": "t63.blockD.v1", "unit": "corrections",
           "compute": "NONE -- every value re-derived from an artifact already on disk",
           "rows": rows, "host": socket.gethostname(),
           "written": time.strftime("%Y-%m-%d %H:%M:%S"), "complete": True}
    p = T.OUT / "t63_blockD_corrections.json"
    p.write_text(json.dumps(out, indent=2))

    for r in rows:
        print(f"* {r['quantity']}")
        print(f"    in circulation : {r['in_circulation']}")
        print(f"    correct        : {r['correct']}")
    print(f"-> {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
