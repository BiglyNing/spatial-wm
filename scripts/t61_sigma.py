#!/usr/bin/env python3
"""
Task 61 Block A -- the ladder in units of the model's own 3-seed sd, at every site, and
the §51 b3 reproduction check.  §56i's presentation, applied to the gradient walk.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import t61_common as T61                                               # noqa: E402

SITES = ["embed", "L0", "L1", "L2", "L3", "L4", "L5"]
FOILS = ["untrained", "T1_trained", "T3k50_trained", "NLPINb_trained",
         "T6frozen_trained", "T6perm_trained"]
NICE = {"untrained": "untrained", "T1_trained": "T1 (perfect linear frame)",
        "T3k50_trained": "T3-50 (fragmented ~547 km)",
        "NLPINb_trained": "NLPIN-b (complete curved)",
        "T6frozen_trained": "T6-frozen (NO position)",
        "T6perm_trained": "T6-perm (scrambled frame)"}
PUB = {"embed": -0.792, "L0": -0.646, "L1": -0.931, "L2": -0.984, "L3": -1.020,
       "L4": -1.182, "L5": -1.351}
PUB_SD = {"embed": 0.027, "L0": 0.032, "L1": 0.077, "L2": 0.003, "L3": 0.060,
          "L4": 0.121, "L5": 0.237}


def main() -> int:
    rep = json.loads((T61.OUT / "t61_blockA_table.json").read_text())
    out = {"task": "t61_sigma", "schema": "t61.sigma.v1"}
    for which in ("heldwin", "seenwin"):
        if which not in rep:
            continue
        for reg in ("travel_km", "pred_km"):
            tab = rep[which][reg]
            seeds = [f"model_seed{i}" for i in range(3) if f"model_seed{i}" in tab]
            if len(seeds) < 3:
                continue
            mu = {s: float(np.mean([tab[k][s]["slope"] for k in seeds])) for s in SITES}
            sd = {s: float(np.std([tab[k][s]["slope"] for k in seeds], ddof=1))
                  for s in SITES}
            blk = {"model_mean": mu, "model_seed_sd": sd, "foils": {}}
            for f in FOILS:
                if f not in tab:
                    continue
                blk["foils"][f] = {s: {"slope": tab[f][s]["slope"],
                                       "sigma": (tab[f][s]["slope"] - mu[s]) / sd[s],
                                       "fit_r2": tab[f][s]["fit_r2"]}
                                   for s in SITES if s in tab[f]}
            out[f"{which}__{reg}"] = blk
    # --------- §51 b3 reproduction: its own eval set and its own regressor ---------
    k = "seenwin__pred_km"
    if k in out:
        b = out[k]
        rows = []
        for s in SITES:
            rows.append({"site": s, "published": PUB[s], "published_sd": PUB_SD[s],
                         "here": b["model_mean"][s], "here_sd": b["model_seed_sd"][s],
                         "delta": b["model_mean"][s] - PUB[s],
                         "within_published_sd": bool(
                             abs(b["model_mean"][s] - PUB[s]) <=
                             max(PUB_SD[s], b["model_seed_sd"][s]))})
        out["s51_reproduction"] = {
            "note": ("§51 b3 measured on seenwin, 40 windows x 24 targets, regressed on "
                     "the model's OWN PREDICTED distance. This row is the same eval set "
                     "and the same regressor at 600 windows x 40 targets."),
            "rows": rows,
            "n_within": sum(r["within_published_sd"] for r in rows), "n": len(rows)}
    (T61.OUT / "t61_sigma.json").write_text(json.dumps(out, indent=2, default=float))

    print("===== §51 b3 REPRODUCTION (seenwin, pred_km regressor, 3-seed mean) =====")
    print(f"  {'site':7s} {'published':>12s} {'(sd)':>8s} {'here':>10s} {'(sd)':>8s} "
          f"{'delta':>8s}  within sd?")
    for r in out["s51_reproduction"]["rows"]:
        print(f"  {r['site']:7s} {r['published']:+12.3f} {r['published_sd']:8.3f} "
              f"{r['here']:+10.3f} {r['here_sd']:8.3f} {r['delta']:+8.3f}  "
              f"{'yes' if r['within_published_sd'] else 'NO'}")
    print(f"  {out['s51_reproduction']['n_within']} of "
          f"{out['s51_reproduction']['n']} sites reproduce within one sd")

    for key in ("heldwin__travel_km", "heldwin__pred_km"):
        if key not in out:
            continue
        b = out[key]
        print(f"\n===== LADDER MINUS MODEL, in model seed sd ({key}) =====")
        print("  " + "subject".ljust(28) + "".join(s.rjust(9) for s in SITES))
        print("  " + "model mean".ljust(28)
              + "".join(f"{b['model_mean'][s]:+9.3f}" for s in SITES))
        print("  " + "model seed sd".ljust(28)
              + "".join(f"{b['model_seed_sd'][s]:9.3f}" for s in SITES))
        for f, v in b["foils"].items():
            print("  " + NICE[f].ljust(28)
                  + "".join(f"{v[s]['sigma']:+9.1f}" for s in SITES))
        print("  " + "(slopes)".ljust(28))
        for f, v in b["foils"].items():
            print("  " + ("  " + NICE[f]).ljust(28)
                  + "".join(f"{v[s]['slope']:+9.3f}" for s in SITES))
    return 0


if __name__ == "__main__":
    sys.exit(main())
