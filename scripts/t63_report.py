#!/usr/bin/env python3
"""
Task 63 -- the deliverable.  Assembles every cell from ARTIFACTS ONLY (never
check_runs.py), evaluates the pre-registered gates, and prints the tables the brief asks
for.

  python3 scripts/t63_report.py
"""
from __future__ import annotations

import json, socket, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import t63_common as T                                                  # noqa: E402

LADDER = ["NLPINb_trained", "T3k50_trained", "T1_trained", "pairmlp_null",
          "T6perm_trained", "model_seed0", "model_seed1", "model_seed2",
          "T6frozen_trained", "untrained"]
MODELS = ["model_seed0", "model_seed1", "model_seed2"]
BANDS = ["0-1k", "1-2k", "2-3k", "3-4.5k", "4.5k+"]


def load(p):
    q = T.OUT / p
    return json.loads(q.read_text()) if q.exists() else None


def main() -> int:
    A = {s: load(f"t63_blockA_{s}.json") for s in LADDER}
    Agc = {s: load(f"t63_blockA_{s}_gc.json") for s in LADDER}
    B = {s: load(f"t63_blockB_{s}.json") for s in LADDER}
    C2 = load("t63_blockC2_mds.json")
    D = load("t63_blockD_corrections.json")
    rep = {"schema": "t63.report.v1", "task": 63}

    # ---------------- Block A: the power gate ----------------------------
    t1 = A["T1_trained"]["readers"]["bilinear"]
    t6 = A["T6frozen_trained"]["readers"]["bilinear"]
    gate = {
        "T1_pair_holdout_r2": t1["pair_holdout"]["r2"],
        "T1_city_holdout_r2": t1["city_holdout"]["r2"],
        "T1_fit_r2": t1["fit"]["fit_r2"],
        "T6frozen_pair_holdout_r2": t6["pair_holdout"]["r2"],
        "separation_r2": t1["pair_holdout"]["r2"] - t6["pair_holdout"]["r2"],
        "T1_median_km": t1["pair_holdout"]["median_km_err"],
        "T6_median_km": t6["pair_holdout"]["median_km_err"],
        "fired": bool(t1["pair_holdout"]["r2"] - t6["pair_holdout"]["r2"] > 0.2),
    }
    gate["verdict"] = ("FIRED -- T1 clears the T6 floor by %.3f R2 (%.0f km vs %.0f km); "
                       "Block B authorised" % (gate["separation_r2"], gate["T1_median_km"],
                                               gate["T6_median_km"])) if gate["fired"] \
        else "DID NOT FIRE -- instrument has no power; Block B withdrawn"
    rep["power_gate"] = gate

    print("=" * 78)
    print("BLOCK A POWER GATE  (run first, reported before anything else)")
    print("=" * 78)
    print(f"  T1        pair-holdout R2 = {gate['T1_pair_holdout_r2']:+.4f}   "
          f"median km err = {gate['T1_median_km']:.0f}")
    print(f"  T6-frozen pair-holdout R2 = {gate['T6frozen_pair_holdout_r2']:+.4f}   "
          f"median km err = {gate['T6_median_km']:.0f}")
    print(f"  -> {gate['verdict']}")

    # ---------------- Block A table --------------------------------------
    print()
    print("=" * 78)
    print("BLOCK A -- subject x holdout design x reader")
    print("=" * 78)
    print(f"{'subject':<20}{'fitR2':>8}{'pair R2':>10}{'city R2':>10}{'gap':>8}"
          f"{'km(p/c)':>12}{'kernel p/c':>18}")
    rows = {}
    for s in LADDER:
        if not A[s]:
            continue
        b = A[s]["readers"]["bilinear"]
        k = A[s]["readers"].get("kernel_rbf")
        rows[s] = {
            "fit_r2": b["fit"]["fit_r2"], "n_params": b["fit"]["n_params"],
            "n_fit_pairs": b["fit"]["n_fit_pairs"],
            "pair_holdout": b["pair_holdout"], "city_holdout": b["city_holdout"],
            "gap": b["gap_r2_pair_minus_city"],
            "kernel": ({"pair": k["pair_holdout"]["r2"], "city": k["city_holdout"]["r2"],
                        "fit_r2": k["fit"]["fit_r2"]} if k else None),
            "trained_on": A[s]["trained_on"], "table_sha16": A[s]["table_sha16"],
        }
        ker = (f"{k['pair_holdout']['r2']:+.4f}/{k['city_holdout']['r2']:+.4f}"
               if k else "--")
        print(f"{s:<20}{b['fit']['fit_r2']:>8.4f}{b['pair_holdout']['r2']:>+10.4f}"
              f"{b['city_holdout']['r2']:>+10.4f}{b['gap_r2_pair_minus_city']:>+8.4f}"
              f"{b['pair_holdout']['median_km_err']:>6.0f}/"
              f"{b['city_holdout']['median_km_err']:<5.0f}{ker:>18}")
    rep["blockA"] = rows
    mm = np.array([rows[s]["pair_holdout"]["r2"] for s in MODELS])
    mc = np.array([rows[s]["city_holdout"]["r2"] for s in MODELS])
    rep["model_mean"] = {"pair_holdout_r2": float(mm.mean()),
                         "pair_holdout_sd": float(mm.std(ddof=1)),
                         "city_holdout_r2": float(mc.mean()),
                         "city_holdout_sd": float(mc.std(ddof=1))}
    print(f"{'model mean':<20}{'':>8}{mm.mean():>+10.4f}{mc.mean():>+10.4f}"
          f"   (sd {mm.std(ddof=1):.4f} / {mc.std(ddof=1):.4f})")
    print(f"\n  memorisation: {rows['T1_trained']['n_params']} free parameters against "
          f"{rows['T1_trained']['n_fit_pairs']:,} fitted pairs "
          f"({rows['T1_trained']['n_fit_pairs']/rows['T1_trained']['n_params']:.0f}:1)")

    # ---------------- Block B --------------------------------------------
    print()
    print("=" * 78)
    print("BLOCK B -- separation curve, MEDIAN RELATIVE ERROR (scale-free)")
    print("=" * 78)
    print("  Within-band R2 is NOT the statistic: the target sd falls 0.728 -> 0.116 in")
    print("  log units across the bands, so R2 punishes a band for being narrow and T1")
    print("  -- a provably perfect frame -- goes negative above 1,000 km on that metric.")
    print()
    print(f"{'subject':<20}" + "".join(f"{h:>10}" for h in BANDS))
    bb = {}
    for s in LADDER:
        if not B[s]:
            continue
        bb[s] = B[s]["bands"]
        print(f"{s:<20}" + "".join(f"{x['median_rel_err']:>10.4f}" for x in B[s]["bands"]))
    rep["blockB"] = bb

    if B["T1_trained"] and all(B[s] for s in MODELS):
        t1r = np.array([x["median_rel_err"] for x in B["T1_trained"]["bands"]])
        mr = np.array([[x["median_rel_err"] for x in B[s]["bands"]] for s in MODELS])
        ratio = mr.mean(0) / t1r
        steps = np.diff(ratio)
        rep["blockB_gate"] = {
            "T1_rel_err": t1r.tolist(), "model_rel_err_mean": mr.mean(0).tolist(),
            "model_over_T1_ratio": ratio.tolist(),
            "ratio_steps": steps.tolist(),
            "step_at_window_radius_2to3k_to_3to45k": float(steps[2]),
            "step_beyond_4500": float(steps[3]),
            "T1_flat": bool(t1r.max() / t1r.min() < 2.0),
        }
        print()
        print("  model/T1 ratio : " + " ".join(f"{x:9.3f}" for x in ratio))
        print(f"  step across the 3,000 km window radius: {steps[2]:+.3f}")
        print(f"  step in the outermost band            : {steps[3]:+.3f}")
        branch = ("model degrades SHARPLY at the window radius"
                  if steps[2] > 2 * steps[3] and steps[2] > 0.3 else
                  "model decays SMOOTHLY with no feature at 3,000 km -- consistent with "
                  "BOTH accounts")
        rep["blockB_gate"]["branch"] = branch
        print(f"  PRE-REGISTERED BRANCH: {branch}")
        co = [x.get("cooccur_frac") for x in B["T1_trained"]["bands"]]
        cm = [x.get("cooccur_median_count") for x in B["T1_trained"]["bands"]]
        lm = [x.get("labelled_median_count") for x in B["T1_trained"]["bands"]]
        rep["blockB_gate"]["cooccur_frac"] = co
        rep["blockB_gate"]["cooccur_median_count"] = cm
        rep["blockB_gate"]["labelled_median_count"] = lm
        print(f"  co-occurrence fraction : " + " ".join(f"{x:9.4f}" for x in co))
        print(f"  co-occurrence median n : " + " ".join(f"{x:9.0f}" for x in cm))
        print(f"  labelled median n      : " + " ".join(f"{x:9.0f}" for x in lm))

    # ---------------- C1 -------------------------------------------------
    print()
    print("=" * 78)
    print("BLOCK C1 -- great-circle as the alternative target")
    print("=" * 78)
    c1 = {}
    print(f"{'subject':<20}{'travel':>10}{'great-circle':>14}{'gc - travel':>13}")
    for s in LADDER:
        if not (A[s] and Agc[s]):
            continue
        a = A[s]["readers"]["bilinear"]["pair_holdout"]["r2"]
        g = Agc[s]["readers"]["bilinear"]["pair_holdout"]["r2"]
        c1[s] = {"travel_r2": a, "gc_r2": g, "margin": g - a}
        print(f"{s:<20}{a:>+10.4f}{g:>+14.4f}{g - a:>+13.4f}")
    rep["blockC1"] = c1
    if all(s in c1 for s in MODELS):
        mg = np.array([c1[s]["margin"] for s in MODELS])
        rep["blockC1_summary"] = {"model_margin_mean": float(mg.mean()),
                                  "model_margin_sd": float(mg.std(ddof=1))}
        for ref in ("T1_trained", "pairmlp_null"):
            if ref in c1:
                z = (c1[ref]["margin"] - mg.mean()) / mg.std(ddof=1)
                rep["blockC1_summary"][f"{ref}_sd_from_model"] = float(z)
                print(f"  {ref}'s margin is {z:+.2f} model-seed-sd from the model's mean")

    # ---------------- C2 -------------------------------------------------
    if C2:
        print()
        print("=" * 78)
        print("BLOCK C2 -- classical MDS (UNSUPERVISED) on every table")
        print("=" * 78)
        print(f"{'subject':<20}{'disparity':>12}{'R2 vs true xyz':>17}")
        for s in LADDER:
            r = C2["subjects"].get(s)
            if r:
                print(f"{s:<20}{r['procrustes_disparity']:>12.4f}"
                      f"{r['r2_vs_true_xyz']:>+17.4f}")
        rep["blockC2"] = C2["subjects"]

    # ---------------- C3 -------------------------------------------------
    e = ROOT / "runs" / "sep06" / "t54_E.json"
    if e.exists():
        d = json.loads(e.read_text())["subjects"]
        ks = ["2", "3", "4", "6", "10", "20"]
        base = ["transformer_seed0", "transformer_seed1", "transformer_seed2"]
        sd = {k: np.std([d[s]["mds_resid_pred"][k] for s in base], ddof=1) for k in ks}
        tr = d[base[0]]["mds_resid_true"]
        print()
        print("=" * 78)
        print("BLOCK C3 -- the behavioural ladder (MDS residual curve, 64 windows)")
        print("=" * 78)
        print(f"{'subject':<20}{'negeig':>9}" + "".join(f"{'k='+k:>9}" for k in ks))
        print(f"{'TRUTH':<20}{d[base[0]]['neg_eig_frac_true']:>9.4f}"
              + "".join(f"{tr[k]:>9.4f}" for k in ks))
        c3 = {}
        for s in ["transformer_seed0", "transformer_seed1", "transformer_seed2",
                  "t3k50_seed0", "nlpin_b_seed0", "pinned_seed0", "t6frozen_seed0",
                  "pairmlp_seed0", "untrained"]:
            if s not in d:
                continue
            r = d[s]
            c3[s] = {"neg_eig": r["neg_eig_frac_pred"], "curve": r["mds_resid_pred"],
                     "sd_from_truth": {k: float((r["mds_resid_pred"][k] - tr[k]) / sd[k])
                                       for k in ks if sd[k] > 0}}
            print(f"{s:<20}{r['neg_eig_frac_pred']:>9.4f}"
                  + "".join(f"{r['mds_resid_pred'][k]:>9.4f}" for k in ks))
        rep["blockC3"] = {"truth_curve": tr,
                          "truth_neg_eig": d[base[0]]["neg_eig_frac_true"],
                          "model_seed_sd": {k: float(sd[k]) for k in ks},
                          "subjects": c3}
        print()
        print("  deviation from TRUTH in units of the model's own seed sd:")
        for s in ["t6frozen_seed0", "pairmlp_seed0", "pinned_seed0", "nlpin_b_seed0",
                  "t3k50_seed0"]:
            if s in c3:
                v = [c3[s]["sd_from_truth"][k] for k in ks]
                print(f"    {s:<18}" + " ".join(f"{x:>+8.1f}" for x in v))
        mv = [float(np.mean([c3[b]["sd_from_truth"][k] for b in base])) for k in ks]
        print(f"    {'model (mean)':<18}" + " ".join(f"{x:>+8.1f}" for x in mv))
        rep["blockC3"]["model_sd_from_truth"] = mv
        rep["blockC3"]["gate"] = (
            "SURVIVES -- T6-frozen does NOT reproduce the curve"
            if abs(c3["t6frozen_seed0"]["sd_from_truth"]["3"]) > 5 * abs(mv[1])
            else "DOES NOT SURVIVE -- T6-frozen reproduces the curve")
        print(f"\n  PRE-REGISTERED GATE: {rep['blockC3']['gate']}")

    # ---------------- D --------------------------------------------------
    if D:
        print()
        print("=" * 78)
        print("BLOCK D -- corrections")
        print("=" * 78)
        for r in D["rows"]:
            print(f"  * {r['quantity']}")
            print(f"      in circulation : {r['in_circulation']}")
            print(f"      correct        : {r['correct']}")
        rep["blockD"] = D["rows"]

    rep["host"] = socket.gethostname()
    rep["written"] = time.strftime("%Y-%m-%d %H:%M:%S")
    rep["complete"] = True
    p = T.OUT / "t63_report.json"
    p.write_text(json.dumps(rep, indent=2))
    print(f"\n-> {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
