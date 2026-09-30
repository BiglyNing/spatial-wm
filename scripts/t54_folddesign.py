#!/usr/bin/env python3
"""
Task 54 addendum -- IS THE REGISTRATION FOLD DESIGN THE RIGHT ONE?

The objection (raised directly, and it is a fair one): `four_fit_one` fits the probe on
four regions and evaluates on a fifth, so the probe has no incentive to represent the
held-out region and will learn whatever is easiest on the four it sees. The proposed
alternative is to fit on ALL regions with a random subset of cities held out.

That is a question about the INSTRUMENT, so it is settled the way this project settles
instrument questions: run every candidate design on tables whose answer is known.

    T1_global   x @ R.T                  -- ONE global frame. A design that cannot score
                                            this highly is broken.
    T3_charts   per-region rotations     -- each region internally perfect, mutually
                                            misregistered. NO global frame exists.
    T6_random   isotropic, norm-matched  -- no structure at all.
    untrained   the real init            -- the floor.
    + the trained models.

The discriminating question is not "which design gives the model a higher score". It is
**can the design tell T1_global apart from T3_charts?** That is the exact distinction the
whole project turns on -- "one chart" versus "many local charts, no global registration".
A design that scores T3_charts as highly as T1_global cannot see the thing being claimed,
however reasonable it looks.

Five designs, same tables, same probe code (`swm.probes.run_probe`, unmodified):

  four_fit_one    current PRIMARY: fit 4 regions, evaluate the 5th
  region_random   within-region, random held-out cities        (existing `city_random`)
  region_blocked  within-region, spatially contiguous holdout  (existing `city_blocked`)
  pooled_random   THE PROPOSAL: fit on all regions pooled, random 20% of cities held out
  pooled_blocked  pooled, but the holdout is a contiguous spatial block

`nearest_fit_km` is reported for every design: the median great-circle distance from a
held-out city to the nearest city the probe was FITTED on. It is the number that decides
how much of a score is a chart and how much is interpolation between fitted neighbours.

  python scripts/t54_folddesign.py
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import torch                                                            # noqa: E402
from swm import frames as F                                             # noqa: E402
from swm.cities import CityIndex                                        # noqa: E402
from swm.probes import blocked_folds, city_folds, run_probe             # noqa: E402
from task43_transfer import transfer_blocked                            # noqa: E402
from swm.model import ModelConfig, SetTransformer                       # noqa: E402

CACHE = ROOT / "data" / "cache"
RUNS = ROOT / "runs"
FRAME = "cities_cities15000_wdedup_pop50000.parquet"
SPLIT_RNG = 0
K = 5


def load_world():
    idx = CityIndex.load(CACHE / FRAME)
    region = np.load(CACHE / "t43_region.npz")["region"].astype(int)
    return idx, idx.xyz.astype(float), region


def tables(xyz, region):
    """Every table on one d=64 basis, so the designs are compared on identical geometry."""
    out = {}
    # the ladder's own basis constructor and seed, so T1/T3 here are the tables §47 used
    R = F.random_R(64, 3, seed=12345)              # [64, 3], orthonormal columns
    out["T1_global"] = F.table_global(xyz, R)      # x [n,3] @ R.T [3,64] -> [n,64]
    t3, _ = F.table_charts(xyz, R, region, seed=7)
    out["T3_charts"] = t3
    for name, run in (("model_seed0", "t39_d64_transformer_seed0"),
                      ("model_seed1", "t39_d64_transformer_seed1"),
                      ("model_seed2", "t39_d64_transformer_seed2"),
                      ("L60_seed0", "t50_L60_transformer_seed0")):
        p = RUNS / run / "ckpt_final.pt"
        if p.exists():
            ck = torch.load(p, map_location="cpu", weights_only=False)
            out[name] = ck["model"]["embed.weight"].float().numpy().astype(float)
    cfg = json.loads((RUNS / "t39_d64_transformer_seed0" / "config.json").read_text())
    torch.manual_seed(12345)
    out["untrained"] = SetTransformer(ModelConfig(**cfg["model"])).embed.weight.detach().numpy().astype(float)
    rn = np.linalg.norm(out["model_seed0"], axis=1)
    out["T6_random"] = F.table_random(len(xyz), 64, rn, seed=7)
    return out


def pooled_folds(xyz, design, seed=SPLIT_RNG, k=K):
    return (city_folds(len(xyz), k=k, seed=seed) if design == "pooled_random"
            else blocked_folds(xyz, k=k, seed=seed))


def score_design(E, xyz, region, design):
    """R^2, median km error, and how far a held-out city is from a fitted one."""
    if design == "four_fit_one":
        cells = transfer_blocked(E, xyz, region, "linear", seed=SPLIT_RNG, align=True)
        r2 = [c["r2"] for c in cells.values() if c.get("r2") is not None]
        km = [c["km_median"] for c in cells.values() if c.get("km_median") is not None]
        return {"r2": float(np.median(r2)), "km_median": float(np.median(km)),
                "nearest_fit_km": None, "n_cells": len(r2)}
    if design.startswith("region_"):
        sub = "city_random" if design == "region_random" else "city_blocked"
        d = F.diagonal(E, xyz, xyz, region, sub, seed=SPLIT_RNG, k=K)
        return {"r2": float(np.mean([v["linear"] for v in d.values()])),
                "km_median": float(np.median([v["km_median"] for v in d.values()])),
                "nearest_fit_km": float(np.median([v["nearest_fit_km_median"] for v in d.values()])),
                "n_cells": len(d)}
    folds = pooled_folds(xyz, design)
    res = run_probe(E, xyz, folds, target="position_xyz", model="table",
                    split=design, seed=SPLIT_RNG).as_dict()
    return {"r2": float(res["linear"]), "km_median": float(res["km_median"]),
            "nearest_fit_km": F.nearest_fit_km(xyz, folds), "n_cells": len(folds)}


def main():
    idx, xyz, region = load_world()
    T = tables(xyz, region)
    designs = ["four_fit_one", "region_blocked", "region_random",
               "pooled_blocked", "pooled_random"]
    out = {"schema": "t54.folddesign.v1", "split_rng": SPLIT_RNG, "k": K,
           "designs": designs, "results": {}}
    t0 = time.time()
    for name, E in T.items():
        out["results"][name] = {}
        for dsg in designs:
            r = score_design(E, xyz, region, dsg)
            out["results"][name][dsg] = r
            print(f"  {name:12s} {dsg:15s} R2 {r['r2']:+8.3f}  err {r['km_median']:7.0f} km"
                  f"  nearest-fitted {('%6.0f km' % r['nearest_fit_km']) if r['nearest_fit_km'] else '     n/a'}"
                  f"  ({time.time()-t0:.0f}s)", flush=True)
    (RUNS / "sep06" / "t54_folddesign.json").write_text(json.dumps(out, indent=1))

    print("\n=== R^2 by design (linear probe, ecef_abs) ===")
    hdr = f"{'table':13s}" + "".join(f"{d[:14]:>16s}" for d in designs)
    print(hdr); print("-" * len(hdr))
    for name in T:
        print(f"{name:13s}" + "".join(f"{out['results'][name][d]['r2']:>16.3f}" for d in designs))
    print("\n=== THE DISCRIMINATION TEST: T1_global (frame exists) minus T3_charts (no frame) ===")
    for d in designs:
        a = out["results"]["T1_global"][d]["r2"]; b = out["results"]["T3_charts"][d]["r2"]
        print(f"  {d:15s} T1 {a:+7.3f}   T3 {b:+8.3f}   separation {a-b:8.3f}")
    print("\n=== median km from a held-out city to the nearest FITTED city ===")
    for d in designs:
        v = out["results"]["T1_global"][d]["nearest_fit_km"]
        print(f"  {d:15s} {('%.0f km' % v) if v else 'n/a (whole region held out)'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
