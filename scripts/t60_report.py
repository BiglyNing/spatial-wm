#!/usr/bin/env python3
"""
Task 60 -- assemble the deliverable: subject x site x reader, the gate decision, and
the old-corpus column.

The GATE, stated as code so the decision is reproducible rather than narrated:

  discriminates := at least one Block B calibration subject reads MATERIALLY BELOW the
                   model at L4 under the `linear` reader, where "materially below" means
                   (i) the subject's mean sits below model_mean - one seed sd, AND
                   (ii) the subject's city-bootstrap CI does not overlap the model's
                        3-seed range.
  T6 branch     := if T6 reads WITHIN one seed sd of the model at L4 under `linear`,
                   the curve does not discriminate and every claim resting on it is
                   withdrawn (pre-registered, §56a).

Both halves are evaluated and both are reported with the numbers that drove them.

    python3 scripts/t60_report.py
"""
from __future__ import annotations

import json, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from t60_common import OUT, SUBJECTS                                   # noqa: E402

CELLS = OUT / "t60_cells"
SITES = ["embedding", "L1", "L2", "L3", "L4", "L5", "L6"]
PM_SITES = ["input(e_src|e_dst)", "h1", "h2", "h3"]
MODELS = ["model_seed0", "model_seed1", "model_seed2"]
LADDER = ["T1_trained", "T3k50_trained", "NLPINb_trained",
          "T6frozen_trained", "T6perm_trained"]

# §11 / §11a / §11b, all at V=2,092 under the OLD water rule. Carried as a column only.
OLD = {
    "transformer_mlp": {"embedding": 0.265, "L1": 0.676, "L2": 0.689, "L3": 0.728,
                        "L4": 0.752, "L5": 0.722, "L6": 0.715},
    "transformer_linear": {"embedding": 0.066, "L1": 0.243, "L2": 0.284, "L3": 0.279,
                           "L4": 0.300, "L6": 0.275},
    "pairmlp_mlp": {"input(e_src|e_dst)": 0.341, "h1": 0.354, "h2": 0.245, "h3": 0.101},
    "pairmlp_mlp_pca128": {"input(e_src|e_dst)": 0.389, "h1": 0.321, "h2": 0.305,
                           "h3": 0.200},
    "pairmlp_linear_pca128": {"input(e_src|e_dst)": 0.079, "h1": 0.195, "h2": 0.167,
                              "h3": 0.084},
    "untrained_mlp": {"embedding": -0.301, "L1": -0.377, "L2": -0.371, "L3": -0.377,
                      "L4": -0.382, "L5": -0.347, "L6": -0.367},
    "set_centroid_vs_absolute": 0.944,
    "set_centroid_vs_centroid_subtracted": 0.082,
}


def load():
    rows = []
    for p in sorted(CELLS.glob("*.jsonl")):
        for ln in p.read_text().splitlines():
            if ln.strip():
                r = json.loads(ln)
                r["_file"] = p.name
                rows.append(r)
    return rows


def pick(rows, subject, site, reader, target="pos_vs_setmean", pref=None):
    for r in rows:
        if (r["subject"] == subject and r["site"] == site and r["reader"] == reader
                and r["target"] == target
                and (pref is None or r["_file"].startswith(pref))):
            return r
    return None


def cellstr(r):
    if r is None:
        return "—"
    s = f"{r['test_r2']:+.3f} [{r['ci_lo']:+.3f},{r['ci_hi']:+.3f}] tr {r['train_r2']:.3f}"
    return s + " VOID" if r["void"] else s


def main() -> int:
    rows = load()
    done = {}
    for p in sorted(CELLS.glob("*.jsonl")):
        lg = ROOT / "logs" / "t60" / f"probe_{p.stem}.log"
        if p.stem.startswith("c4_"):
            lg = ROOT / "logs" / "t60" / f"{p.stem}.log"
        done[p.stem] = bool(lg.exists() and "COMPLETE" in lg.read_text())

    # ---------- the main table ------------------------------------------------------
    table = {}
    for subj in MODELS + ["pairmlp_null", "untrained"] + LADDER:
        sites = PM_SITES if subj == "pairmlp_null" else SITES
        table[subj] = {}
        for site in sites:
            table[subj][site] = {}
            for reader in ("linear", "mlp"):
                r = pick(rows, subj, site, reader)
                table[subj][site][reader] = (
                    None if r is None else
                    {k: r[k] for k in ("test_r2", "ci_lo", "ci_hi", "train_r2",
                                       "train_r2_min", "n_fit", "n_eval",
                                       "n_fit_cities", "n_eval_cities", "void",
                                       "width", "pca_dims", "test_r2_fold_sd",
                                       "checkpoint", "trained_on", "evaluated_on")})

    # ---------- the gate ------------------------------------------------------------
    mL4 = [pick(rows, s, "L4", "linear") for s in MODELS]
    have_model = all(x is not None for x in mL4)
    gate = {"rule": "a Block B subject reads materially below the model at L4 under "
                    "`linear`: mean below (model mean - 1 seed sd) AND bootstrap CI "
                    "disjoint from the model's 3-seed range",
            "model_L4_linear_per_seed": None, "decision": None, "numbers": {}}
    if have_model:
        vals = [x["test_r2"] for x in mL4]
        mu, sd = float(np.mean(vals)), float(np.std(vals, ddof=1))
        lo_m, hi_m = float(min(vals)), float(max(vals))
        gate["model_L4_linear_per_seed"] = vals
        gate["model_L4_linear_mean"] = mu
        gate["model_L4_linear_seed_sd"] = sd
        gate["model_L4_linear_range"] = [lo_m, hi_m]
        below = []
        for subj in LADDER:
            r = pick(rows, subj, "L4", "linear")
            if r is None:
                gate["numbers"][subj] = "NOT YET SCORED"
                continue
            material = bool(r["test_r2"] < mu - sd and r["ci_hi"] < lo_m)
            within = bool(abs(r["test_r2"] - mu) <= sd)
            gate["numbers"][subj] = {
                "test_r2": r["test_r2"], "ci": [r["ci_lo"], r["ci_hi"]],
                "train_r2": r["train_r2"], "void": r["void"],
                "delta_vs_model_mean": r["test_r2"] - mu,
                "delta_in_seed_sd": (r["test_r2"] - mu) / sd if sd else None,
                "materially_below": material, "within_one_seed_sd": within}
            if material and not r["void"]:
                below.append(subj)
        scored = [s for s in LADDER if isinstance(gate["numbers"].get(s), dict)]
        if len(scored) < len(LADDER):
            gate["decision"] = "PENDING - ladder incomplete"
        else:
            gate["decision"] = ("FIRE Block D" if below else
                                "DO NOT FIRE - curve does not discriminate")
        gate["materially_below"] = below
        # the pre-registered T6 branch, evaluated on BOTH T6 arms
        gate["T6_branch"] = {}
        for t6 in ("T6frozen_trained", "T6perm_trained"):
            n = gate["numbers"].get(t6)
            if isinstance(n, dict):
                gate["T6_branch"][t6] = (
                    "DEGENERATE - T6 within one seed sd of the model; the depth curve "
                    "does not discriminate" if n["within_one_seed_sd"] else
                    "DISCRIMINATES - T6 sits outside one seed sd of the model")

    # ---------- VOID triage -----------------------------------------------------------
    # §55h marks a cell VOID when train R2 < 0.05, because "a test null with a failed
    # train fit is void". But a low train fit has TWO causes and only one of them voids
    # the cell: (a) the optimiser failed, or (b) there is genuinely nothing to fit. They
    # are separable without any new measurement -- if the MORE flexible reader achieves a
    # HIGHER train R2 than the linear one, the reader family is fitting fine and the low
    # score is the honest answer; if it achieves a LOWER one, that is §11a's failed-fit
    # signature and the cell is void. Every flagged cell is triaged here rather than
    # being reported under one undifferentiated label.
    triage = {}
    for r in rows:
        if not r.get("void"):
            continue
        other = pick(rows, r["subject"], r["site"],
                     "mlp" if r["reader"] == "linear" else "linear", r["target"],
                     pref="c4_" if r["_file"].startswith("c4_") else None)
        key = f"{r['subject']}|{r['site']}|{r['target']}|{r['reader']}"
        if other is None:
            triage[key] = {"verdict": "UNTRIAGED (no companion reader)"}
            continue
        lin = r if r["reader"] == "linear" else other
        mlp = r if r["reader"] == "mlp" else other
        failed = mlp["train_r2"] < lin["train_r2"]
        triage[key] = {
            "train_r2": r["train_r2"], "test_r2": r["test_r2"],
            "linear_train_r2": lin["train_r2"], "mlp_train_r2": mlp["train_r2"],
            "verdict": ("VOID - failed fit (the more flexible reader fits WORSE on train)"
                        if failed else
                        "NO SIGNAL - honest null (the more flexible reader fits better on "
                        "train and still fails on test, i.e. it overfits noise)")}

    rep = {
        "task": "t60_report", "schema": "t60.report.v1",
        "void_triage": triage,
        "written": time.strftime("%F %T"),
        "operating_point": {
            "corpus": "cities_cities15000_wdedup_pop50000.parquet", "V": 9521,
            "n": 250, "radius_km": 3000, "k": 6, "W_km": 50, "cap_mode": "winlocal",
            "alpha": 19.0247, "shared_run": "t28", "d_embed": 64, "body": "128x6",
            "eval_set": "t28_heldwin", "target": "pos_vs_setmean (centroid-subtracted)",
            "readers": ["linear (RidgeCV)", "mlp (MLPRegressor 128x128)"],
            "matched_budget": "sites wider than 128 PCA'd to 128, fitted on fit tokens only",
        },
        "subjects_complete": done,
        "blockA": {s: table[s] for s in MODELS + ["pairmlp_null", "untrained"]},
        "blockB": {s: table[s] for s in LADDER},
        "references": {
            "set_composition_vs_absolute_position": {
                rd: (pick(rows, "set_centroid", "other_set_mean", rd,
                          "position_xyz") or {}).get("test_r2")
                for rd in ("linear", "mlp")},
            "set_composition_vs_centroid_subtracted": {
                rd: (pick(rows, "set_centroid", "other_set_mean", rd,
                          "pos_vs_setmean") or {}).get("test_r2")
                for rd in ("linear", "mlp")},
            # THE IDENTITY FLOOR, added mid-pass (§56e). Centroid subtraction removes
            # leakage from SET COMPOSITION; it does not remove the fact that the target
            # is largely predictable from the two city IDENTITIES, because the source is
            # a uniformly-drawn set member and therefore a one-sample estimate of the
            # centroid. These are no-model references on TRUE coordinates.
            "city_identity_vs_centroid_subtracted": {
                rd: (pick(rows, "city_identity", "true_xyz(token city)", rd,
                          "pos_vs_setmean") or {}).get("test_r2")
                for rd in ("linear", "mlp")},
            "city_plus_source_vs_centroid_subtracted": {
                rd: (pick(rows, "city_plus_source", "true_xyz(token city | source city)",
                          rd, "pos_vs_setmean") or {}).get("test_r2")
                for rd in ("linear", "mlp")},
        },
        "blockC_separability": {
            "source_rel_xyz": {s: {site: {rd: (pick(rows, s, site, rd, "source_rel_xyz",
                                                    pref="c4_") or {}).get("test_r2")
                                          for rd in ("linear", "mlp")}
                                   for site in SITES} for s in MODELS},
        },
        "gate": gate,
        "old_corpus": OLD,
    }
    bc = OUT / "t60_blockC.json"
    if bc.exists():
        rep["blockC"] = json.loads(bc.read_text())
    gc = OUT / "t60_gradcheck.json"
    if gc.exists():
        rep["gradcheck"] = json.loads(gc.read_text())
    for site in (4, 1):
        for s in MODELS:
            bd = OUT / f"t60_blockD_L{site}_{s}.json"
            if bd.exists():
                rep.setdefault("blockD", {}).setdefault(f"L{site}", {})[s] = \
                    json.loads(bd.read_text())

    p = OUT / "t60_report.json"
    p.write_text(json.dumps(rep, indent=2))

    # ---------- console table --------------------------------------------------------
    print(f"\n{'='*112}\nTASK 60 -- depth curve, centroid-subtracted target, V=9,521, "
          f"eval t28_heldwin\n{'='*112}")
    for reader in ("linear", "mlp"):
        print(f"\n--- reader = {reader} "
              f"(test R2 [city-bootstrap 95% CI] train R2) ---")
        print(f"{'subject':18s} " + " ".join(f"{s:>28s}" for s in SITES[:4]))
        for subj in MODELS + ["untrained"] + LADDER:
            cells = [cellstr(pick(rows, subj, s, reader)) for s in SITES[:4]]
            print(f"{subj:18s} " + " ".join(f"{c:>28s}" for c in cells))
        print(f"{'subject':18s} " + " ".join(f"{s:>28s}" for s in SITES[4:]))
        for subj in MODELS + ["untrained"] + LADDER:
            cells = [cellstr(pick(rows, subj, s, reader)) for s in SITES[4:]]
            print(f"{subj:18s} " + " ".join(f"{c:>28s}" for c in cells))
        print(f"{'pairmlp_null':18s} " +
              " ".join(f"{cellstr(pick(rows, 'pairmlp_null', s, reader)):>28s}"
                       for s in PM_SITES))
    print(f"\nGATE: {gate.get('decision')}")
    for k, v in (gate.get("numbers") or {}).items():
        print(f"   {k:20s} {v if isinstance(v, str) else json.dumps(v)}")
    for k, v in (gate.get("T6_branch") or {}).items():
        print(f"   T6 branch {k:20s} {v}")
    print(f"\nwrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
