#!/usr/bin/env python3
"""
Task 45 Stage 2 -- render the residual-stream replication as §37's tables.

Reads `runs/aug29/t45_stage2_seed{0,1,2}.json` and reports mean ± seed sd everywhere,
per §34's rule that a difference under the seed spread is a non-difference.

  python3 scripts/task45_s2_report.py > runs/aug29/t45_stage2_report.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs" / "aug29"
MODELS = ["transformer", "pair_mlp", "untrained", "set_centroid"]
LABEL = {"transformer": "transformer", "pair_mlp": "pair-MLP null",
         "untrained": "untrained", "set_centroid": "set centroid"}


def load():
    out = {}
    for s in (0, 1, 2):
        p = RUNS / f"t45_stage2_seed{s}.json"
        if p.exists():
            out[s] = json.loads(p.read_text())
    return out


def agg(D, model, layer, target, design, field):
    v = []
    for s, d in D.items():
        for r in d["results"]:
            if (r["model"] == model and r["layer"] == layer
                    and r["target"] == target and r["design"] == design
                    and field in r):
                v.append(r[field])
    if not v:
        return None, None, 0
    return (float(np.mean(v)),
            float(np.std(v, ddof=1)) if len(v) > 1 else float("nan"), len(v))


def cell(D, model, layer, target, design, field="mlp", p=3):
    m, sd, n = agg(D, model, layer, target, design, field)
    if m is None:
        return "—"
    return f"{m:+.{p}f}" + (f" ±{sd:.3f}" if n > 1 and np.isfinite(sd) else "")


def main() -> int:
    D = load()
    if not D:
        print("no Stage 2 artifacts yet")
        return 1
    d0 = next(iter(D.values()))
    layers = sorted({r["layer"] for r in d0["results"] if r["model"] == "transformer"})
    targets = [t for t in ("pos_vs_setmean", "position_xyz", "source_rel_xyz",
                           "water_barrier", "next_hop_xyz")
               if any(r["target"] == t for r in d0["results"])]
    designs = sorted({r["design"] for r in d0["results"]})
    adm = {r["target"]: r["layer0_admissible"] for r in d0["results"]}
    out = []
    P = out.append
    P(f"Seeds present: {sorted(D)}. Tokens per seed: {d0['n_tokens']:,}. "
      f"Fit/eval tokens: {d0['fit_tokens']:,}/{d0['eval_tokens']:,}. "
      f"Shuffled control on: {', '.join(d0.get('shuffle_models', []))}.\n")
    P(f"*Provenance: (site=`resid_L{{n}}_pos_dest`; fold_design as column; "
      f"reader=linear and MLP; target as row; alignment=`none`; split_rng=0; "
      f"region_file=`t43_region.npz`@`{d0['region_sha256'][:16]}`; "
      f"checkpoint=`t39_d64_transformer_seed{{0,1,2}}`; seeds 0–2). "
      f"Mean ± seed sd.*\n")

    for target in targets:
        P(f"\n#### {target}" + ("" if adm.get(target, True)
                                else "  — layer 0 inadmissible by construction "
                                     "(outline §7.2): a function of the SOURCE, which a "
                                     "pure-identity embedding cannot know. L0 is a "
                                     "pipeline check, never a null.") + "\n")
        for design in designs:
            P(f"**{design}**, MLP reader\n")
            P("| model | " + " | ".join(f"L{l}" for l in layers) + " |")
            P("|---" * (len(layers) + 1) + "|")
            for m in MODELS:
                ls = sorted({r["layer"] for r in d0["results"] if r["model"] == m})
                if not ls:
                    continue
                row = " | ".join(cell(D, m, l, target, design) if l in ls else "—"
                                 for l in layers)
                P(f"| {LABEL[m]} | {row} |")
            P("")
            P("| model | " + " | ".join(f"L{l}" for l in layers) + " |  *(linear)*")
            P("|---" * (len(layers) + 1) + "|---|")
            for m in MODELS:
                ls = sorted({r["layer"] for r in d0["results"] if r["model"] == m})
                if not ls:
                    continue
                row = " | ".join(cell(D, m, l, target, design, "linear") if l in ls
                                 else "—" for l in layers)
                P(f"| {LABEL[m]} | {row} | |")
            P("")
        # selectivity
        have = [(m, l) for m in ("transformer", "pair_mlp")
                for l in sorted({r["layer"] for r in d0["results"] if r["model"] == m})
                if agg(D, m, l, target, "city_random", "mlp_shuffled")[0] is not None]
        if have:
            P("**Shuffled-label control** (`city_random`; selectivity = real − shuffled)\n")
            P("| model | layer | MLP real | MLP shuffled | MLP selectivity | "
              "linear selectivity |")
            P("|---|---|---|---|---|---|")
            for m, l in have:
                P(f"| {LABEL[m]} | L{l} | {cell(D,m,l,target,'city_random','mlp')} | "
                  f"{cell(D,m,l,target,'city_random','mlp_shuffled')} | "
                  f"{cell(D,m,l,target,'city_random','mlp_selectivity')} | "
                  f"{cell(D,m,l,target,'city_random','linear_selectivity')} |")
            P("")
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
