#!/usr/bin/env python3
"""
Task 57 Block E -- WHY §41b SAYS 604 km AND §50k SAYS 332 km.

The brief says: find the CAUSE, do not resolve it by picking one. §52l's recorded
hypothesis was "a different sweep point-set or fold construction behind §50k's crossing."
That hypothesis is REFUTED here. The two runs used the same script, the same sweep list,
the same fold construction, the same bootstrap and the same crossing interpolation, and
produced the same nearest-fitted x-axis to 0.1 km.

The disagreement is entirely in WHAT WAS MEASURED and HOW IT WAS SUMMARISED. Purely
artifact forensics -- nothing is refitted, and both numbers are reproduced from the JSON
that produced them.

    python3 scripts/t57_blockE.py
"""
from __future__ import annotations

import json, os, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from swm import frames as F                                          # noqa: E402
from swm.locks import single_writer, write_json_guarded              # noqa: E402

RUNS = ROOT / "runs"
A2 = RUNS / "aug30" / "t46_a2_coherence.json"
T50 = RUNS / "sep03" / "t50_coherence.json"
OUT = RUNS / "sep09" / "t57_blockE.json"


def main() -> int:
    a, b = json.loads(A2.read_text()), json.loads(T50.read_text())
    base = {s: a["tables"][f"baseline_seed{s}"] for s in (0, 1, 2)}
    s60 = {s: b["tables"][f"Ss{s}_060000"] for s in (0, 1, 2)}
    bl = [base[s]["coherence_length_km"] for s in (0, 1, 2)]
    sl = [s60[s]["coherence_length_km"] for s in (0, 1, 2)]

    proto = {k: {"a2": a.get(k), "t50": b.get(k), "identical": a.get(k) == b.get(k)}
             for k in ("sweep", "max_folds_per_region", "n_boot", "split_rng")}
    xa = [round(p["nearest_fit_km"], 1) for p in base[0]["points"]]
    xb = [round(p["nearest_fit_km"], 1) for p in s60[0]["points"]]
    proto["nearest_fit_km_axis"] = {"a2": xa, "t50": xb, "identical": xa == xb}

    cfg = {}
    for run in ("t39_d64_transformer_seed0", "t50_S_transformer_seed0"):
        c = json.loads((RUNS / run / "config.json").read_text())
        cfg[run] = {"d_model": c["model"].get("d_model"),
                    "n_layers": c["model"].get("n_layers"),
                    "d_embed": c["model"].get("d_embed"),
                    "steps_in_schedule": c["train"].get("steps")}

    man = {
        "task": 57, "block": "E", "schema": "t57.e.forensics.v1",
        "question": "§41b 604 +/- 88 km vs §50k 332 km [279-408], same nominal subject",
        "sources": {"a2": f"{A2.relative_to(ROOT)}#sha256={F.sha256_file(A2)[:16]}",
                    "t50": f"{T50.relative_to(ROOT)}#sha256={F.sha256_file(T50)[:16]}"},
        "protocol_comparison": proto,
        "protocol_identical": all(v["identical"] for v in proto.values()),
        "s52l_hypothesis": "different sweep point-set or fold construction",
        "s52l_hypothesis_verdict": "REFUTED -- every protocol field is identical",
        "configs": cfg,
        "sec41b_subject": "t39_d64_transformer_seed{0,1,2}, 60k schedule, read at 60k",
        "sec41b_per_seed_km": bl,
        "sec41b_mean_km": float(np.mean(bl)),
        "sec41b_seed_sd_km": float(np.std(bl, ddof=1)),
        "sec50k_subject": "t50_S_transformer_seed0, 120k schedule, read at the 60k ckpt",
        "sec50k_quoted_km": s60[0]["coherence_length_km"],
        "sec50k_quoted_ci95_km": s60[0]["coherence_length_ci95_km"],
        "sec50k_ci_is": "within-seed bootstrap over CITIES, not a seed sd",
        "s_arm_per_seed_km": sl,
        "s_arm_mean_km": float(np.mean(sl)),
        "s_arm_seed_sd_km": float(np.std(sl, ddof=1)),
        "causes": [
            "DIFFERENT RUNS. §41b measures t39_d64 (a 60k schedule, read at its end); "
            "§50k measures t50_S (a 120k schedule, read at its 60k checkpoint, i.e. "
            "mid-anneal). Same architecture, different training run, both labelled "
            "'the 128x6 baseline at 60k'. §50's own Q4 table distinguishes them as "
            "'S@120k' and 'BASE60@60k'; the coherence sentence does not.",
            "SINGLE SEED QUOTED AS AN ARM. 332 km is t50_S SEED 0 alone. The S arm's "
            "three seeds at 60k are 332 / 466 / 558 km, mean 452 +/- 114. §41b's "
            "604 +/- 88 is a three-seed mean. A single seed was compared to an arm.",
            "INCOMPATIBLE UNCERTAINTY UNITS. §41b's +/- 88 is the SEED sd over three "
            "seeds; §50k's [279-408] is a WITHIN-SEED bootstrap over cities. The two "
            "intervals measure different things and were read as if they were the same.",
        ],
        "verdict": {
            "wrong_one": "§50k's sentence, on its LABEL not its arithmetic",
            "sec50k_correct_statement":
                "t50_S seed 0, read at the 60k checkpoint of a 120k schedule: 332 km "
                "[279-408] city-bootstrap. The S arm over three seeds is 452 +/- 114 km.",
            "sec41b_stands": "604.5 +/- 88.8 km for t39_d64 over three seeds, unchanged.",
            "sections_affected": ["§50k", "§13 (the open-inconsistency row)",
                                  "§51 (quotes §50k's ~300 km)", "§52l (hypothesis)"],
        },
        "methodological_finding":
            "Coherence length has a very large seed spread: 511-687 km across t39_d64's "
            "three seeds and 332-558 km across t50_S's. A single-seed coherence length "
            "carries almost no information about its arm, and no cell of it should be "
            "quoted without its seed sd.",
        "host": os.uname().nodename, "written": time.strftime("%F %T"), "complete": True,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with single_writer(OUT):
        write_json_guarded(OUT, man)
    print(json.dumps(man, indent=2, default=float))
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
