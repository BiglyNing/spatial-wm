#!/usr/bin/env python3
"""
Task 58 Block B -- assemble L240 and S240 from every unit that wrote a cell.

  t50_score.py            registration (linear), both city diagonals, PCA, loss curve,
                          steps-to-0.10, TAIL SLOPE, in-training accuracy curve
  t58_blockB_extra.py acc exam accuracy by forward pass, both splits
  t58_blockB_extra.py reg2 registration under Block A's admissible nonlinear reader
  task46_a2_coherence.py  the A2 sweep, R^2=0 crossing, outside_fit_extent_frac
  t53_blockE.py           the §49/§52 behavioural set at the final checkpoint

SINGLE SEED, BY DESIGN.  Every cell is labelled against the relevant seed sd and anything
smaller is reported as a NON-DIFFERENCE.  §52's C2 is the precedent: a single-seed draft
claimed 5 of 5 behavioural measures moving and three seeds cut it to 3.

    python3 scripts/t58_blockB_report.py
"""
from __future__ import annotations
import argparse, glob, json, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t58_common as C                                                # noqa: E402

ARMS = {"L240": ("t50_L240_transformer_seed0", "384x8", 14_200_000),
        "S240": ("t50_S240_transformer_seed0", "128x6", None)}
SEED_SD = {"accuracy": 0.0033, "registration_gap": 0.503,
           "large_arm_registration_gap": 0.302,
           "coherence_km": 88.8, "procrustes": 0.0021,
           "source": "§45e (accuracy, registration), §46 (L60 3 seeds), §41b (coherence), "
                     "§49 (Procrustes)"}
REF = {"accuracy_seen": 0.8243, "registration_gap": -2.181, "coherence_km": 604.5,
       "procrustes": 0.0466, "procrustes_null": 0.1214, "procrustes_nlpinb": 0.0470,
       "neg_eig_model": 0.073, "neg_eig_truth": 0.079, "beta_ratio": 5.9,
       "beta_ratio_null": 0.9, "path_prec_tight": 0.417, "path_rec_tight": 0.35,
       "path_prec_benchmark": 0.614, "path_rec_benchmark": 1.00,
       "tail_slope_band_per_1k": [-2.4e-5, -1.8e-4]}


def slope_per_30k(pairs):
    """OLS slope of gap against step, expressed per 30,000 steps -- §46's unit."""
    if len(pairs) < 3:
        return None
    s = np.array([p[0] for p in pairs], float)
    g = np.array([p[1] for p in pairs], float)
    return float(np.polyfit(s, g, 1)[0] * 30000)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(C.OUT / "t58_blockB_report.json"))
    a = ap.parse_args(argv)
    res = {"task": 58, "block": "B", "schema": "t58.b.report.v1",
           "written": time.strftime("%Y-%m-%d %H:%M:%S"), "host": C.host(),
           "single_seed": True, "seed_sd": SEED_SD, "reference": REF, "arms": {}}

    reg2 = {}
    p = C.OUT / "t58_blockB" / "registration_readers.jsonl"
    if p.exists():
        for l in p.open():
            d = json.loads(l)
            reg2.setdefault(d["arm"], {}).setdefault(d["step"], {})[d["reader"]] = d
    acc = {}
    p = C.OUT / "t58_blockB" / "accuracy.jsonl"
    if p.exists():
        for l in p.open():
            d = json.loads(l)
            acc.setdefault(d["arm"], {})[d["step"]] = d
    coh = {}
    for f in glob.glob(str(C.OUT / "t58_coherence" / "*.json")):
        d = json.loads(Path(f).read_text())
        nm = Path(f).stem                    # e.g. L240s0_030000
        arm, st = nm.split("_")[0].replace("s0", ""), int(nm.split("_")[1])
        for k, v in (d.get("tables") or {}).items():
            pts = v.get("points") or []
            coh.setdefault(arm, {})[st] = {
                "coherence_length_km": v.get("coherence_length_km"),
                "ci95_km": v.get("coherence_length_ci95_km"),
                "regime": v.get("regime"),
                "bootstrap_n_crossing": v.get("bootstrap_n_crossing"),
                "bootstrap_n": v.get("bootstrap_n"),
                "checkpoint": v.get("checkpoint"),
                "outside_fit_extent_frac": {
                    round(pt["nearest_fit_km"]): pt["outside_fit_extent_frac"]
                    for pt in pts},
                "r2_curve": {round(pt["nearest_fit_km"]):
                             pt["r2_median_over_regions"] for pt in pts}}

    for arm, (run, body, params) in ARMS.items():
        rd = C.RUNS / run
        steps = {}
        for f in sorted(glob.glob(str(rd / "t58_score_*.json"))):
            d = json.loads(Path(f).read_text())
            for st, b in d["steps"].items():
                st = int(st)
                steps.setdefault(st, {}).update({
                    "registration_raw_linear": b["raw"],
                    "registration_gap_linear": b["gap"],
                    "normalised": b.get("normalised"),
                    "emb_sha256_16": b["emb_sha256"][:16], "source": b["source"],
                    "city_blocked_diagonal": b["diagonals"]["city_blocked"],
                    "city_random_diagonal": b["diagonals"]["city_random"],
                    "pca": {"participation_ratio": b["pca"]["participation_ratio"],
                            "dim_95": b["pca"].get("dim_95"),
                            "entropy_dim": b["pca"].get("entropy_dim")},
                    "procrustes_disparity_global": b["procrustes_disparity_global"],
                    "run_complete_at_score_time": b["run_complete_at_score_time"]})
                res.setdefault("_perf", {})[arm] = d.get("performance")
        for st, v in (reg2.get(arm) or {}).items():
            for reader, d in v.items():
                steps.setdefault(st, {})[f"registration_gap_{reader}"] = \
                    d["registration_gap"]
                steps[st][f"registration_raw_{reader}"] = d["registration_raw"]
        for st, d in (acc.get(arm) or {}).items():
            steps.setdefault(st, {})["accuracy"] = d["accuracy"]
            steps[st]["accuracy_labels"] = d["accuracy_labels"]
        for st, v in (coh.get(arm) or {}).items():
            steps.setdefault(st, {})["coherence"] = v
        perf = dict(res.get("_perf", {}).get(arm) or {})
        # §46's band is -2.4e-5 to -1.8e-4 per 1k. `t50_score`'s own `flattened` flag
        # thresholds at 1e-4/1k, which sits INSIDE that band and so labels ordinary
        # ongoing descent as flattened. Refit over three windows and report all of them.
        hist_p = rd / "history.json"
        if hist_p.exists():
            hist = json.loads(hist_p.read_text())
            L = [(h["step"], h["train_loss"]) for h in hist if "train_loss" in h]
            if len(L) > 20:
                S = np.array([x[0] for x in L], float)
                Y = np.array([x[1] for x in L], float)
                w = {}
                for tag, sel in (("last_20pct", S >= S[int(len(S) * 0.8)]),
                                 ("last_20k", S >= S[-1] - 20000),
                                 ("last_10k", S >= S[-1] - 10000)):
                    if sel.sum() > 3:
                        w[tag] = {"slope_per_1k":
                                  float(np.polyfit(S[sel], Y[sel], 1)[0] * 1000),
                                  "window": [int(S[sel][0]), int(S[sel][-1])],
                                  "n": int(sel.sum())}
                perf["tail_slope_windows"] = w
                perf["in_46_band"] = {
                    t: bool(-1.8e-4 <= v["slope_per_1k"] <= -2.4e-5)
                    for t, v in w.items()}
                perf["still_falling"] = {t: bool(v["slope_per_1k"] < 0)
                                         for t, v in w.items()}
        gaps = [(s, v["registration_gap_linear"]) for s, v in sorted(steps.items())
                if "registration_gap_linear" in v]
        res["arms"][arm] = {
            "run": run, "body": body, "params_body": params, "seed": 0,
            "single_seed": True,
            "steps": {str(k): v for k, v in sorted(steps.items())},
            "registration_drift_per_30k_linear": slope_per_30k(gaps),
            "registration_gaps_linear": dict(gaps),
            "performance": {k: perf.get(k) for k in
                            ("final_train_loss", "steps_to_loss_0.10",
                             "tail_loss_slope_per_1k", "tail_window", "flattened",
                             "tail_slope_windows", "in_46_band", "still_falling",
                             "last_step_in_history")},
            "provenance": {"subject": arm, "site": "embed_table", "seed": 0,
                           "reader": "linear + krr_rbf",
                           "protocol": "four_fit_one|ecef_abs|align_from_fit",
                           "encoding_variant": "trained",
                           "instrument": "t50_score + t58_blockB_extra"}}

    # ---- behavioural set at the final checkpoint
    beh = {}
    for arm in ARMS:
        d = Path("runs/sep05/t53_e") / f"{arm}_seed0"
        if (d / "_meta.json").exists():
            beh[arm] = {"dir": str(d), "meta": json.loads((d / "_meta.json").read_text())}
    res["behavioural_dirs"] = beh
    res.pop("_perf", None)

    print(f"{'arm':5s}{'step':>8s}{'gap lin':>9s}{'gap krr':>9s}"
          f"{'seen':>8s}{'held':>8s}{'PR':>7s}{'dim95':>7s}{'coh km':>9s}")
    for arm in ARMS:
        for st, v in sorted(res["arms"][arm]["steps"].items(), key=lambda kv: int(kv[0])):
            ac = v.get("accuracy") or {}
            co = (v.get("coherence") or {}).get("coherence_length_km")
            print(f"{arm:5s}{int(st):>8d}"
                  f"{v.get('registration_gap_linear', float('nan')):>9.3f}"
                  f"{v.get('registration_gap_krr_rbf', float('nan')):>9.3f}"
                  f"{ac.get('seenwin', float('nan')):>8.4f}"
                  f"{ac.get('heldwin', float('nan')):>8.4f}"
                  f"{(v.get('pca') or {}).get('participation_ratio', float('nan')):>7.2f}"
                  f"{(v.get('pca') or {}).get('dim_95', float('nan')) or float('nan'):>7.0f}"
                  f"{(co if co is not None else float('nan')):>9.1f}")
        d = res["arms"][arm]
        print(f"  {arm} registration drift "
              f"{d['registration_drift_per_30k_linear']}/30k against a {SEED_SD['registration_gap']} "
              f"seed sd; final loss {d['performance']['final_train_loss']}, "
              f"tail slope {d['performance']['tail_loss_slope_per_1k']}/1k, "
              f"flattened={d['performance']['flattened']}")

    outp = Path(a.out); outp.parent.mkdir(parents=True, exist_ok=True)
    from swm.locks import single_writer, write_json_guarded
    with single_writer(outp):
        write_json_guarded(outp, res)
    print(f"\nwrote {outp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
