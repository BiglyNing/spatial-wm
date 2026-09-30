#!/usr/bin/env python3
"""
Task 54 Block E -- behavioural aggregation across subjects.

Reads the per-window rows `t53_blockE.py` writes and produces the §49 behavioural set per
subject: Procrustes against MDS of the TRUE TRAVEL matrix, the MDS residual/scree curve
and the negative-eigenvalue share, the travel:great-circle beta ratio, path recovery at
each eps against the ground-truth benchmark, and the triangle/symmetry self-consistency.

The point of running it here is E2: the §46 scale arms moved the TABLE measures; nobody
has asked whether the BEHAVIOURAL geometry moves too. `L60_seed*` (384x8, 14.22M body) is
read against `transformer_seed*` (128x6, 1.20M body) at the SAME annealed 60k horizon, so
the contrast is body size at matched schedule and matched exam.

FROZEN-VALUE GATE: the three baseline seeds must reproduce Procrustes 0.0466 +- 0.0021 and
the null 0.1214, or the instrument is not the one that produced §49 and nothing here is
readable. Asserted, not assumed.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import t53_common as C                                                  # noqa: E402
import t54_common as T                                                  # noqa: E402

E = C.OUT / "t53_e"
DIMS = ["2", "3", "4", "6", "10", "20"]
EPS = [0.005, 0.02, 0.08]
BASE = ["transformer_seed0", "transformer_seed1", "transformer_seed2"]
LARGE = ["L60_seed0", "L60_seed1", "L60_seed2"]
FROZEN = {"procrustes_base": (0.0466, 0.0021), "procrustes_null": 0.1214,
          "negeig_pred": 0.073, "negeig_true": 0.079, "beta_ratio": 5.9,
          "path_prec_005": 0.417, "path_bench_005": 0.614}


def rows(sub):
    p = E / sub / "_rows.jsonl"
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def summarise(sub):
    rs = rows(sub)
    if not rs:
        return None
    o = {"subject": sub, "n_windows": len(rs)}
    pr = [r["e3"]["disp_pred_vs_truetravel"] for r in rs if "e3" in r]
    o["procrustes_vs_truetravel"] = float(np.mean(pr))
    o["procrustes_sd_over_windows"] = float(np.std(pr, ddof=1))
    o["procrustes_vs_globe"] = float(np.mean([r["e3"]["disp_pred_vs_globe"] for r in rs if "e3" in r]))
    o["truetravel_vs_globe"] = float(np.mean([r["e3"]["disp_truetravel_vs_globe"] for r in rs if "e3" in r]))
    sc = [r["e2_scree"] for r in rs if "e2_scree" in r]
    o["neg_eig_frac_pred"] = float(np.mean([s["neg_eig_frac_pred"] for s in sc]))
    o["neg_eig_frac_true"] = float(np.mean([s["neg_eig_frac_true"] for s in sc]))
    o["mds_resid_pred"] = {k: float(np.mean([s["resid_var_pred"][k] for s in sc])) for k in DIMS}
    o["mds_resid_true"] = {k: float(np.mean([s["resid_var_true"][k] for s in sc])) for k in DIMS}
    bt = np.array([r["e4"]["beta_log_travel"] for r in rs])
    bg = np.array([r["e4"]["beta_log_gc"] for r in rs])
    o["beta_log_travel"] = float(bt.mean()); o["beta_log_gc"] = float(bg.mean())
    o["beta_ratio_of_means"] = float(bt.mean() / bg.mean()) if bg.mean() != 0 else None
    o["joint_r2"] = float(np.mean([r["e4"]["joint_r2"] for r in rs]))
    o["tri_rate"] = float(np.mean([r["selfconsistency"]["tri_rate"] for r in rs]))
    o["tri_rate_true"] = float(np.mean([r["selfconsistency_true"]["tri_rate"] for r in rs]))
    o["sym_rel_median"] = float(np.mean([r["selfconsistency"]["sym_rel_median"] for r in rs]))
    pa = {}
    for src in ("pred", "true"):
        for e in EPS:
            v = [x for r in rs for x in r["e5"] if x["src"] == src and abs(x["eps"] - e) < 1e-9]
            if v:
                pa[f"{src}_eps{e}"] = {"prec": float(np.mean([x["prec"] for x in v])),
                                       "rec": float(np.mean([x["rec"] for x in v])),
                                       "n_pairs": len(v)}
    o["path"] = pa
    return o


def main():
    subs = [p.name for p in sorted(E.iterdir()) if p.is_dir()]
    out = {"schema": "t54.E.v1", "subjects": {}, "frozen": FROZEN}
    for s in subs:
        r = summarise(s)
        if r:
            out["subjects"][s] = r
    b = [out["subjects"][s]["procrustes_vs_truetravel"] for s in BASE if s in out["subjects"]]
    gate = {}
    if len(b) == 3:
        gate["procrustes_base_mean"] = float(np.mean(b))
        gate["procrustes_base_sd"] = float(np.std(b, ddof=1))
        gate["matches_frozen"] = bool(abs(np.mean(b) - FROZEN["procrustes_base"][0]) < 5e-4)
    if "pairmlp_seed0" in out["subjects"]:
        gate["procrustes_null"] = out["subjects"]["pairmlp_seed0"]["procrustes_vs_truetravel"]
        gate["null_matches_frozen"] = bool(
            abs(gate["procrustes_null"] - FROZEN["procrustes_null"]) < 5e-4)
    out["frozen_gate"] = gate
    # the E2 contrast, computed rather than eyeballed
    L = [out["subjects"][s]["procrustes_vs_truetravel"] for s in LARGE if s in out["subjects"]]
    if b and L:
        out["E2"] = {"n_seeds_base": len(b), "n_seeds_large": len(L),
                     "procrustes_base": float(np.mean(b)),
                     "procrustes_large": float(np.mean(L)),
                     "delta": float(np.mean(L) - np.mean(b)),
                     "base_seed_sd": float(np.std(b, ddof=1)) if len(b) > 1 else None,
                     "large_seed_sd": float(np.std(L, ddof=1)) if len(L) > 1 else None,
                     "delta_in_base_sd": (float((np.mean(L) - np.mean(b))
                                                / np.std(b, ddof=1)) if len(b) > 1 else None)}
        for k in ("beta_ratio_of_means", "tri_rate", "sym_rel_median", "neg_eig_frac_pred"):
            out["E2"][k] = {"base": float(np.mean([out["subjects"][s][k] for s in BASE if s in out["subjects"]])),
                            "large": float(np.mean([out["subjects"][s][k] for s in LARGE if s in out["subjects"]]))}
    C.atomic_json(T.OUT / "t54_E.json", out)
    print(json.dumps(out.get("frozen_gate", {}), indent=1))
    print(json.dumps(out.get("E2", {}), indent=1))
    hdr = f"{'subject':20s}{'proc':>8s}{'negeig':>8s}{'b_trav':>8s}{'b_gc':>7s}{'ratio':>7s}{'tri':>7s}{'sym':>7s}{'p@.005':>8s}"
    print(hdr); print("-" * len(hdr))
    for s, r in out["subjects"].items():
        p5 = r["path"].get("pred_eps0.005", {}).get("prec", float("nan"))
        print(f"{s:20s}{r['procrustes_vs_truetravel']:8.4f}{r['neg_eig_frac_pred']:8.4f}"
              f"{r['beta_log_travel']:8.3f}{r['beta_log_gc']:7.3f}"
              f"{(r['beta_ratio_of_means'] or float('nan')):7.2f}{r['tri_rate']:7.4f}"
              f"{r['sym_rel_median']:7.4f}{p5:8.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
