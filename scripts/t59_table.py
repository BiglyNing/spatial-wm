#!/usr/bin/env python3
"""Task 59 -- the full subject x spacing x reader grid, from the curve artifacts only."""
import json, glob, sys
from pathlib import Path
import numpy as np

AB = Path('/bigtemp/rnx2bc/spatial-wm/runs/sep12/t59_blockAB')
READERS = ("linear", "krr_rbf", "mlp_reg")
ORDER = ["T1_global", "T3_charts", "T3k5_init", "T3k5_trained", "T3k20_init",
         "T3k20_trained", "T3k50_init", "T3k50_trained", "T6_random",
         "NLPINb_seed0", "pairmlp_null_seed0",
         "model_seed0", "model_seed1", "model_seed2"]
LABEL = {"T1_global": "T1 (ceiling)", "T3_charts": "T3_charts (pure k=5)",
         "T3k5_init": "T3-5 frozen", "T3k5_trained": "T3-5 trained",
         "T3k20_init": "T3-20 frozen", "T3k20_trained": "T3-20 trained",
         "T3k50_init": "T3-50 frozen", "T3k50_trained": "T3-50 trained",
         "T6_random": "T6 (floor)", "NLPINb_seed0": "NLPIN-b trained",
         "pairmlp_null_seed0": "pair-MLP null", "model_seed0": "model seed0",
         "model_seed1": "model seed1", "model_seed2": "model seed2"}

cur = {}
for f in glob.glob(str(AB / "*_curves.jsonl")):
    for line in Path(f).read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("protocol") != "primary":
            continue
        cur[(r["table"], r["reader"], bool(r["matched_count"]))] = r

out = []
ref = cur[("model_seed0", "linear", True)]
sp = [f"{x:.0f}" for x in ref["nearest_fit_km"]]
out.append("## Full grid — test R² per spacing (matched count control, mean of 5 draws)\n")
out.append("Spacings are median nearest-fitted distance in km. `x` marks a VOID cell "
           "(train fit failed).\n")
hdr = "| subject | reader | " + " | ".join(sp) + " | train R² med | crossing km [CI95] |"
out.append(hdr)
out.append("|" + "---|" * (len(sp) + 4))
for t in ORDER:
    for rd in READERS:
        r = cur.get((t, rd, True))
        if r is None:
            continue
        cl = r["coherence_length_km"]
        ci = r["coherence_length_ci95_km"]
        cs = (f"none ({r['regime'].replace('_',' ')})" if cl is None
              else f"{cl:.1f} [{ci[0]:.0f}–{ci[1]:.0f}]" if ci else f"{cl:.1f}")
        v = "x " if r.get("void_failed_train_fit") else ""
        out.append(f"| {LABEL[t]} | `{rd}` | "
                   + " | ".join(f"{y:+.3f}" for y in r["r2"])
                   + f" | {np.median(r['train_r2_median']):.3f} | {v}{cs} |")

out.append("\n## Same grid, train R² per spacing\n")
out.append(hdr.replace(" | train R² med | crossing km [CI95] |", " | train R² min |"))
out.append("|" + "---|" * (len(sp) + 3))
for t in ORDER:
    for rd in READERS:
        r = cur.get((t, rd, True))
        if r is None:
            continue
        out.append(f"| {LABEL[t]} | `{rd}` | "
                   + " | ".join(f"{y:.3f}" for y in r["train_r2_median"])
                   + f" | {min(r['train_r2_min']):.3f} |")

out.append("\n## Draw-to-draw SD of test R² (the control's own noise)\n")
out.append("| subject | reader | " + " | ".join(sp) + " |")
out.append("|" + "---|" * (len(sp) + 2))
for t in ORDER:
    r = cur.get((t, "linear", True))
    if r is None:
        continue
    out.append(f"| {LABEL[t]} | `linear` | "
               + " | ".join(f"{y:.3f}" for y in r["r2_sd_over_draws"]) + " |")

out.append("\n## Unmatched reference (control OFF, same code path)\n")
out.append("| subject | reader | " + " | ".join(sp) + " | crossing km [CI95] |")
out.append("|" + "---|" * (len(sp) + 3))
for s in (0, 1, 2):
    for rd in READERS:
        r = cur.get((f"model_seed{s}", rd, False))
        if r is None:
            continue
        cl, ci = r["coherence_length_km"], r["coherence_length_ci95_km"]
        out.append(f"| model seed{s} | `{rd}` | "
                   + " | ".join(f"{y:+.3f}" for y in r["r2"])
                   + f" | {cl:.1f} [{ci[0]:.0f}–{ci[1]:.0f}] |")
print("\n".join(out))
