#!/usr/bin/env python3
"""
Task 60 -- emit the deliverable table as markdown, straight from the cell artifacts.

Written as a generator rather than typed by hand: 266 cells is well past the point where
transcription is the most likely source of a wrong number in the report.

    python3 scripts/t60_table.py >> runs/sep13/TASK60_RESULTS.md
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CELLS = ROOT / "runs" / "sep13" / "t60_cells"
SITES = ["embedding", "L1", "L2", "L3", "L4", "L5", "L6"]
PM = ["input(e_src|e_dst)", "h1", "h2", "h3"]
# the input site's name contains a pipe, which would break the markdown table
PM_MD = [n.replace("|", r"\|") for n in PM]
MODELS = [f"model_seed{i}" for i in range(3)]
ORDER = MODELS + ["untrained", "T1_trained", "T3k50_trained", "NLPINb_trained",
                  "T6frozen_trained", "T6perm_trained"]
LABEL = {"model_seed0": "model seed 0", "model_seed1": "model seed 1",
         "model_seed2": "model seed 2", "untrained": "untrained transformer",
         "T1_trained": "**T1** ceiling (global linear frame)",
         "T3k50_trained": "**T3-50** fragmented (~547 km charts)",
         "NLPINb_trained": "**NLPIN-b** complete curved frame",
         "T6frozen_trained": "**T6-frozen** floor (table frozen whole)",
         "T6perm_trained": "**T6-perm** floor (shuffled T1, ladder-matched)",
         "pairmlp_null": "pair-MLP null (SET-BLIND)"}


def load(sub):
    p = CELLS / f"{sub}.jsonl"
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def cell(sub, site, rd, tgt="pos_vs_setmean"):
    r = [c for c in load(sub) if c["site"] == site and c["reader"] == rd
         and c["target"] == tgt]
    return r[0] if r else None


def fmt(c):
    if c is None:
        return "—"
    s = f"{c['test_r2']:+.3f} [{c['ci_lo']:+.3f}, {c['ci_hi']:+.3f}] / {c['train_r2']:.3f}"
    return s + " **VOID**" if c["void"] else s


def main():
    out = []
    out.append("## The table — subject × site × reader\n")
    out.append("Each cell: **test R² [city-bootstrap 95% CI] / train R²**, "
               "target `pos_vs_setmean` (centroid-subtracted). "
               "N_fit 20,000 tokens, N_eval 10,000 tokens, 3 folds, 300 bootstrap draws "
               "in every cell.\n")
    for rd in ("linear", "mlp"):
        out.append(f"\n### reader = `{rd}`\n")
        out.append("| subject | " + " | ".join(SITES) + " |")
        out.append("|---|" + "---|" * len(SITES))
        for sub in ORDER:
            cs = [fmt(cell(sub, s, rd)) for s in SITES]
            out.append(f"| {LABEL[sub]} | " + " | ".join(cs) + " |")
        out.append("")
        out.append("| subject | " + " | ".join(PM_MD) + " |")
        out.append("|---|" + "---|" * len(PM))
        out.append(f"| {LABEL['pairmlp_null']} | " +
                   " | ".join(fmt(cell("pairmlp_null", s, rd)) for s in PM) + " |")
    # references
    out.append("\n### No-model references (same path, same folds, same target)\n")
    out.append("| reference | `linear` | `mlp` |")
    out.append("|---|---|---|")
    refs = [("set composition only → **absolute** position", "set_centroid",
             "other_set_mean", "position_xyz"),
            ("set composition only → centroid-subtracted", "set_centroid",
             "other_set_mean", "pos_vs_setmean"),
            ("true xyz of **token city** → centroid-subtracted", "city_identity",
             "true_xyz(token city)", "pos_vs_setmean"),
            ("true xyz of **token + source city** → centroid-subtracted",
             "city_plus_source", "true_xyz(token city | source city)", "pos_vs_setmean")]
    for lab, sub, site, tgt in refs:
        cs = [cell(sub, site, rd, tgt) for rd in ("linear", "mlp")]
        out.append(f"| {lab} | " +
                   " | ".join(f"{c['test_r2']:+.3f}" if c else "—" for c in cs) + " |")
    # seed summary at every site
    out.append("\n### Model, 3-seed mean ± seed sd, and the old-corpus column\n")
    OLDm = {"embedding": 0.265, "L1": 0.676, "L2": 0.689, "L3": 0.728, "L4": 0.752,
            "L5": 0.722, "L6": 0.715}
    OLDl = {"embedding": 0.066, "L1": 0.243, "L2": 0.284, "L3": 0.279, "L4": 0.300,
            "L6": 0.275}
    out.append("| site | `linear` new | `linear` old (V=2,092) | `mlp` new | "
               "`mlp` old (V=2,092) |")
    out.append("|---|---|---|---|---|")
    for s in SITES:
        row = [s]
        for rd, old in (("linear", OLDl), ("mlp", OLDm)):
            v = [cell(m, s, rd)["test_r2"] for m in MODELS if cell(m, s, rd)]
            row.append(f"**{np.mean(v):+.3f} ± {np.std(v, ddof=1):.3f}**" if v else "—")
            row.append(f"{old[s]:+.3f}" if s in old else "—")
        out.append("| " + " | ".join(row) + " |")
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
