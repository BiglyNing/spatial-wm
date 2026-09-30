#!/usr/bin/env python3
"""
Task 61 Block A -- assemble the subject x site table and evaluate the PRE-REGISTERED
GATE from the artifacts on disk.

THE GATE, as written in the brief before any number was seen:
    run Block B only if T6-frozen's slope profile differs from the model's by more than
    2 SEED SD at a MAJORITY of sites.
`materially_differs` is therefore |slope(T6frozen) - mean slope(model)| > 2 * sd over the
three model seeds, counted over the readable sites, and the decision is recorded with the
numbers that produced it rather than asserted in prose.

    python3 scripts/t61_table.py
"""
from __future__ import annotations

import json, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import t61_common as T61                                                # noqa: E402

AD = T61.OUT / "t61_blockA"
ORDER = ["model_seed0", "model_seed1", "model_seed2", "untrained", "T1_trained",
         "T3k50_trained", "NLPINb_trained", "T6frozen_trained", "T6perm_trained",
         "pairmlp_null"]
NICE = {"model_seed0": "model seed 0", "model_seed1": "model seed 1",
        "model_seed2": "model seed 2", "untrained": "untrained",
        "T1_trained": "T1 trained (ceiling)", "T3k50_trained": "T3-50 trained",
        "NLPINb_trained": "NLPIN-b trained", "T6frozen_trained": "T6-frozen trained",
        "T6perm_trained": "T6-perm trained", "pairmlp_null": "pair-MLP null"}
WALK_SITES = ["embed", "L0", "L1", "L2", "L3", "L4", "L5"]
FIT_FLOOR = 0.05          # §55h's VOID rule, carried over: a slope off a fit this bad
                          # is not a slope.


def load(which="heldwin"):
    out = {}
    for f in sorted(AD.glob(f"*__{which}.json")):
        d = json.loads(f.read_text())
        for k, v in d["subjects"].items():
            out[k] = v
    return out


def cell(subj, site, reg="travel_km"):
    for r in subj["sites"]:
        if r["site"] == site:
            return r, r.get(reg)
    return None, None


def main() -> int:
    rep = {"task": "t61_blockA_table", "schema": "t61.table.v1",
           "written": time.strftime("%F %T"),
           "gate_rule": ("Block B runs only if |slope(T6-frozen) - mean slope(model)| > "
                         "2 * seed sd at a MAJORITY of readable sites."),
           "fit_floor": FIT_FLOOR}
    for which in ("heldwin", "seenwin"):
        S = load(which)
        if not S:
            continue
        block = {"subjects_present": sorted(S)}
        for reg in ("travel_km", "gc_km", "pred_km"):
            tab = {}
            for name in ORDER:
                if name not in S:
                    continue
                row = {}
                for r in S[name]["sites"]:
                    c = r.get(reg)
                    if c is None:
                        continue
                    row[r["site"]] = {
                        "slope": c["slope"], "ci": [c["ci_lo"], c["ci_hi"]],
                        "fit_r2": c["fit_r2"], "n_pairs": r["n_pairs"],
                        "n_windows": r["n_windows"],
                        "sep_range_km": [c["sep_lo_km"], c["sep_hi_km"]],
                        "sep_p5_p95_km": [c["sep_p5_km"], c["sep_p95_km"]],
                        "grad_norm_mean": r["grad_norm_mean"],
                        "structurally_zero": r["structurally_zero"],
                        "structurally_constant": r.get("structurally_constant", False),
                        "void_bad_fit": bool(np.isfinite(c["fit_r2"])
                                             and c["fit_r2"] < FIT_FLOOR),
                        "slot": r.get("slot", "source"),
                        "d": r["d"],
                    }
                tab[name] = row
            block[reg] = tab
        # --------- the gate, on the primary regressor and the readable sites ---------
        tab = block.get("travel_km", {})
        seeds = [f"model_seed{i}" for i in range(3) if f"model_seed{i}" in tab]
        if len(seeds) == 3 and "T6frozen_trained" in tab:
            per = {}
            for site in WALK_SITES:
                sl = [tab[s][site]["slope"] for s in seeds if site in tab[s]]
                if len(sl) < 3 or site not in tab["T6frozen_trained"]:
                    continue
                mu, sd = float(np.mean(sl)), float(np.std(sl, ddof=1))
                t6 = tab["T6frozen_trained"][site]["slope"]
                per[site] = {"model_mean": mu, "model_seed_sd": sd,
                             "t6frozen": t6, "delta": t6 - mu,
                             "delta_in_seed_sd": (t6 - mu) / sd if sd > 0 else float("inf"),
                             "materially_differs": bool(abs(t6 - mu) > 2.0 * sd)}
            n_diff = sum(1 for v in per.values() if v["materially_differs"])
            n_tot = len(per)
            block["gate"] = {
                "eval_set": which, "regressor": "travel_km",
                "sites_scored": list(per), "per_site": per,
                "n_sites": n_tot, "n_materially_differs": n_diff,
                "majority_threshold": n_tot / 2.0,
                "decision": ("FIRE - run Block B" if n_diff > n_tot / 2.0
                             else "DO NOT FIRE - walk does not discriminate"),
            }
        rep[which] = block
    dest = T61.OUT / "t61_blockA_table.json"
    dest.write_text(json.dumps(rep, indent=2, default=float))

    # ---------------------------------------------------------------- console
    for which in ("heldwin", "seenwin"):
        if which not in rep:
            continue
        for reg in ("travel_km", "pred_km"):
            tab = rep[which][reg]
            if not tab:
                continue
            print(f"\n===== {which} · regressor = {reg} · slope [95% CI] (fit R2) =====")
            hdr = "subject".ljust(22) + "".join(s.rjust(24) for s in WALK_SITES)
            print(hdr)
            for name in ORDER:
                if name not in tab:
                    continue
                line = NICE[name].ljust(22)
                for site in WALK_SITES:
                    c = tab[name].get(site)
                    if c is None:
                        line += "n/a".rjust(24)
                    elif c["structurally_zero"]:
                        line += "ZERO".rjust(24)
                    else:
                        line += (f"{c['slope']:+.3f}[{c['ci'][0]:+.2f},"
                                 f"{c['ci'][1]:+.2f}]({c['fit_r2']:.2f})").rjust(24)
                print(line)
            if tab.get("pairmlp_null"):
                pm = tab["pairmlp_null"]
                print("  pair-MLP null (set-blind; hidden sites are PAIR slots, not "
                      "source slots): " + "  ".join(
                          f"{k}={'CONST' if v['structurally_constant'] else format(v['slope'], '+.3f')}"
                          f"(R2 {v['fit_r2']:.2f})" for k, v in pm.items()))
    g = rep.get("heldwin", {}).get("gate")
    if g:
        print(f"\n===== GATE ({g['eval_set']}, {g['regressor']}) =====")
        print(f"  {'site':7s} {'model mean':>11s} {'seed sd':>9s} {'T6-frozen':>11s} "
              f"{'delta':>8s} {'in sd':>8s}  >2sd?")
        for s, v in g["per_site"].items():
            print(f"  {s:7s} {v['model_mean']:+11.3f} {v['model_seed_sd']:9.3f} "
                  f"{v['t6frozen']:+11.3f} {v['delta']:+8.3f} "
                  f"{v['delta_in_seed_sd']:+8.2f}  "
                  f"{'YES' if v['materially_differs'] else 'no'}")
        print(f"  {g['n_materially_differs']} of {g['n_sites']} sites differ by >2 seed sd"
              f"  ->  {g['decision']}")
    print(f"\nwrote {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
