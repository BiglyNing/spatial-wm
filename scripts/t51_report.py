#!/usr/bin/env python3
"""
Task 51 -- assemble every unit's artifact into one report. Reads artifacts only; nothing
here recomputes a number, so a stale or missing unit shows up as a gap rather than as a
silently different figure.

  python3 scripts/t51_report.py
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from swm.locks import single_writer, write_json_guarded                # noqa: E402

OUT = ROOT / "runs" / "sep04"
MODEL = "ck_t39_d64_transformer_seed0"


def jload(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def main() -> int:
    rep = {"task": 51, "schema": "t51.report.v1", "written": time.strftime("%F %T"),
           "host": os.uname().nodename, "units": {}}

    # ---------------- Block A ----------------
    man = jload(OUT / "t51_replay_merged" / "manifest.json")
    A = {"replay": None, "tables": {}}
    if man:
        A["replay"] = {"accepted": man["accepted_total"], "n_shards": man["n_shards"],
                       "verify_failures": man["verify_failures_total"],
                       "verify_calls": man["verify_calls_total"],
                       "all_shards_complete": man["all_complete"]}
    dsg = jload(OUT / "t51_blockA_design.json")
    if dsg:
        A["design"] = {k: dsg[k] for k in ("bands", "band_population",
                                           "total_upper_triangle_pairs", "n_sampled",
                                           "cliff_bands", "cliff_population")}
    for f in sorted(glob.glob(str(OUT / "t51_a_fit" / "*.json"))):
        r = jload(f)
        key = f"{r['table']}__{r['tally_group']}"
        t = {"complete": r["complete"], "bands": {}, "cliff": {},
             "tally_accepted": r["tally_accepted_examples"]}
        for b, v in r["bands"].items():
            blk = v.get("rep0")
            if not blk or "cosine" not in blk:
                continue
            c = blk["cosine"]
            row = {"n_pairs": blk["n_pairs"],
                   "band_population": blk["band_population"],
                   "fully_enumerated": v.get("_sampling", {}).get("fully_enumerated"),
                   "R2_full": c["R2_full"], "partial_R2": c["partial_R2"],
                   "nested": c["nested"],
                   "bootstrap": {k: {kk: vv[kk] for kk in ("mean", "p2.5", "p97.5", "sd")}
                                 for k, vv in c.get("city_bootstrap", {}).items()
                                 if isinstance(vv, dict)},
                   "gbm": c.get("gbm", {}).get("by_family"),
                   "gbm_test_r2": c.get("gbm", {}).get("test_r2"),
                   "frac_zero_window_cooccurrence": blk["frac_zero_window_cooccurrence"],
                   "frac_zero_onpath": blk["frac_zero_onpath"],
                   "frac_ever_labelled": blk["frac_ever_labelled"],
                   "frac_travel_finite": blk["frac_travel_finite"]}
            # do the five similarity measures agree?
            row["by_similarity_partial_R2"] = {
                s: blk[s]["partial_R2"] for s in blk if s in
                ("cosine", "neg_euclidean", "neg_euclidean_centred", "dot",
                 "rank_cosine")}
            for st in ("stratum_same_landmass", "stratum_cross_landmass",
                       "stratum_same_region", "stratum_cross_region"):
                if st in blk:
                    row[st] = {"n": blk[st]["n"], "partial_R2": blk[st]["partial_R2"],
                               "R2_full": blk[st]["R2_full"]}
            if "rep1" in v and "cosine" in v["rep1"]:
                row["replicate1_partial_R2"] = v["rep1"]["cosine"]["partial_R2"]
                row["replicate1_R2_full"] = v["rep1"]["cosine"]["R2_full"]
            if "vif" in blk:
                row["vif_max"] = max(blk["vif"].values())
                row["vif"] = blk["vif"]
            t["bands"][b] = row
        for cb, v in r.get("cliff", {}).items():
            blk = v.get("rep0")
            if blk:
                t["cliff"][cb] = {k: blk[k] for k in
                                  ("n", "mean_cosine", "median_cosine",
                                   "frac_zero_window_cooccurrence",
                                   "mean_window_count", "frac_ever_labelled",
                                   "R2_full") if k in blk}
                t["cliff"][cb]["partial_R2"] = blk["partial_R2"]
        A["tables"][key] = t
    rep["units"]["A"] = A

    # ---------------- Block B ----------------
    rep["units"]["B"] = jload(OUT / "t51_blockB.json")

    # ---------------- Block C ----------------
    C = {"tables": jload(OUT / "t51_c2_tables.json"), "c1": {}, "c2": {}, "c3": {}}
    for sub, key in (("t51_c1", "c1"), ("t51_c2", "c2"), ("t51_c3", "c3")):
        for f in sorted(glob.glob(str(OUT / sub / "*.json"))):
            r = jload(f)
            n = r["table"]
            if key == "c1":
                C[key][n] = {"dims": r["dims"],
                             "classical_global": [x["classical"]["disparity_global"]
                                                  for x in r["rows"]],
                             "classical_per_region": [
                                 x["classical"]["disparity_per_region_median"]
                                 for x in r["rows"]],
                             "smacof_global": [x["smacof"].get("disparity_global")
                                               for x in r["rows"]],
                             "isomap_global": [x["isomap"].get("disparity_global")
                                               for x in r["rows"]]}
            elif key == "c2":
                C[key][n] = {k: r[k] for k in
                             ("raw", "gap", "floor", "blocked_diagonal_linear_median",
                              "blocked_diagonal_mlp_median",
                              "random_diagonal_linear_median",
                              "random_diagonal_mlp_median",
                              "procrustes_disparity_global", "checkpoint")}
                C[key][n]["pca"] = {k: r["pca"][k] for k in
                                    ("participation_ratio", "dim_95", "var_frac_top3")}
                C[key][n]["procrustes_per_region_median"] = float(np.median(
                    list(r["procrustes_disparity_per_region"].values())))
            else:
                C[key][n] = {"linear": {k: r["results"]["linear"][k] for k in
                                        ("mean", "sd", "median_km_mean")},
                             "mlp": {k: r["results"]["mlp"][k] for k in
                                     ("mean", "sd", "median_km_mean")},
                             "capacity": r["capacity_argument"]}
    rep["units"]["C"] = C

    # ---------------- Block D ----------------
    D = {"d1": jload(OUT / "t51_d1_metrics.json"), "d2": {}, "d3": None}
    for f in sorted(glob.glob(str(OUT / "t51_d2" / "*.json"))):
        r = jload(f)
        D["d2"][r["table"]] = {dz: {"median_km": r["results"][dz]["median_km_over_regions"],
                                    "r2": r["results"][dz]["r2_median_over_regions"],
                                    "per_region": {k: {rd: v[rd]["median_km"]
                                                       for rd in ("linear", "mlp")}
                                                   for k, v in
                                                   r["results"][dz]["per_region"].items()}}
                               for dz in r["results"]}
    shards = [jload(f) for f in sorted(glob.glob(str(OUT / "t51_d3" / "*.json")))]
    if shards:
        tot = {k: sum(s["counts"][k] for s in shards) for k in shards[0]["counts"]}
        bands = {}
        for s in shards:
            for b, v in s["adv_by_band"].items():
                d = bands.setdefault(b, {"n": 0, "agree": 0, "lo_ratio": v["lo_ratio"],
                                         "hi_ratio": v["hi_ratio"]})
                d["n"] += v["n"]; d["agree"] += v["agree"]
        for b in bands:
            bands[b]["agree_frac"] = (bands[b]["agree"] / bands[b]["n"]
                                      if bands[b]["n"] else None)
        # binomial interval on the pooled adversarial count, examples as the unit is not
        # available here so this is the triple-level interval and is stated as such
        p = tot["adv_agree"] / max(1, tot["adv"])
        se = float(np.sqrt(max(p * (1 - p), 0) / max(1, tot["adv"])))
        D["d3"] = {"n_shards": len(shards), "counts": tot,
                   "ceiling_adversarial": p,
                   "ceiling_adversarial_se_triple_level": se,
                   "ceiling_all_triples": tot["all_agree"] / max(1, tot["triples"]),
                   "by_margin": bands,
                   "shards_complete": sum(1 for s in shards if s["complete"]),
                   "interval_note": "triple-level binomial SE; triples within an example "
                                    "are not independent, so this UNDERSTATES the width"}
    rep["units"]["D"] = D

    dest = OUT / "t51_report.json"
    with single_writer(dest):
        write_json_guarded(dest, rep)
    print(f"wrote {dest}")
    for k, v in rep["units"].items():
        print(f"  block {k}: {'present' if v else 'MISSING'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
