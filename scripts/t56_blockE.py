#!/usr/bin/env python3
"""
Task 56 Block E -- finish the PC ablation on the REPRESENTATIONAL axis, and add the null.

§51f established the accuracy half on 3 model seeds: removing PC1 drops 0.824 -> 0.586
(+0.2385 +/- 0.0245), 19x a random direction and 72 sd against the 0.0033 seed sd, so PC1
is causally load-bearing -- but PC2 costs MORE (+0.2820) on LESS variance (0.187 vs 0.287),
so "the table's leading subspace is load-bearing" is supported and "PC1 is special" is not.

Never run, and this file runs it:
  e1  after ablating each direction: registration (four_fit_one primary cell), the two
      city diagonals, Procrustes, PR/dim95 -- i.e. the representational measures, on the
      ablated TABLE.
  e2  §50k's question. The table is ANTI-correlated with competence: the pair-MLP null, at
      chance on the task, carries MORE local structure than the model (city_random 462 km
      vs 728/623/615). So does ablating a direction IMPROVE a representational measure even
      where it hurts accuracy? §51 got a clean negative on accuracy; this is the untested
      axis. A NEGATIVE drop here is a result, not a bug, and is reported unfiltered.
  e3  THE NULL ARM. `task46_b_ablate.ARMS` has no pair-MLP entry, which is why §51 skipped
      it. Every measure here is a function of the TABLE ALONE, so the null needs no
      arch-aware forward pass and drops straight in. Its table is better than the model's,
      so whether its leading subspace is similarly load-bearing is the discriminating
      question.
  e4  The matched-variance control is NOT rebuilt. §51 was right that it is
      unconstructible: PC1 IS the maximum-variance direction, so by the Rayleigh quotient
      no direction orthogonal to it can carry more than PC2's share, and any "matched"
      control would be partly PC1 and therefore circular. PC2/PC3 are the substitute and
      the stronger test. Recorded here and in §13 rather than silently omitted.

Coherence length and local patch scale are NOT computed here -- they come from §41's A2
protocol, which is a separate instrument with its own fold construction and bootstrap.
This script WRITES THE ABLATED TABLES to disk so `task46_a2_coherence.py --extra` can read
them unchanged (t56_coherenceE.sh).

    python3 scripts/t56_blockE.py
"""
from __future__ import annotations

import argparse, json, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))

from swm import frames as F                                          # noqa: E402
from swm.cities import CityIndex                                     # noqa: E402
from swm.locks import single_writer                                  # noqa: E402
from t48_score import score_table_at, PRIMARY                        # noqa: E402
from task45_stage0 import CACHE, FRAME, REGION_FILE, SPLIT_RNG       # noqa: E402

RUNS = ROOT / "runs"
OUT = RUNS / "sep08"
TABDIR = OUT / "t56_ablated_tables"

SUBJECTS = {
    "baseline_seed0": "t39_d64_transformer_seed0",
    "baseline_seed1": "t39_d64_transformer_seed1",
    "baseline_seed2": "t39_d64_transformer_seed2",
    "pairmlp_null":   "t39_d64_pairmlp_seed0",          # e3
}
ARM_KEYS = ("run", "checkpoint_sha256", "table_var_frac", "conditions")
COND_KEYS = ("registration_gap", "registration_raw", "city_random_median_km",
             "city_blocked_median_km", "procrustes", "pr", "dim95", "table_energy")


def load_table(run: str):
    import torch
    p = RUNS / run / "ckpt_final.pt"
    ck = torch.load(p, map_location="cpu", weights_only=False)
    E = ck["model"]["embed.weight"].float().numpy().astype(np.float64)
    return E, F.sha256_file(p)[:16]


def pcs(E, n):
    mu = E.mean(0, keepdims=True)
    Xc = E - mu
    U, S, Vh = np.linalg.svd(Xc, full_matrices=False)
    var = S ** 2
    return mu, Vh[:n].T, (var / var.sum())


def ablate(E, mu, q):
    Xc = E - mu
    return mu + (Xc - (Xc @ q) @ q.T)


def energy(E, mu, q):
    Xc = E - mu
    return float(((Xc @ q) ** 2).sum() / (Xc ** 2).sum())


def diag_km(s, design):
    """`F.diagonal` returns ONE probe result PER REGION, not a pooled scalar. The reported
    figure in §49/§50k (city_random 462 km for the null, 728/623/615 for the model) is the
    median over regions, so that is what is taken here. Reading
    `diagonals[design]["median_km"]` -- a key that does not exist -- would raise, but the
    per-region structure is easy to mistake for a summary and is stated explicitly."""
    v = [r["km_median"] for r in s["diagonals"][design].values()
         if np.isfinite(r.get("km_median", np.nan))]
    return float(np.median(v)) if v else float("nan")


def measures(E, xyz, region, floor):
    s = score_table_at(E, xyz, region, 64)
    raw = s["results"][PRIMARY]["summary"]["off_diagonal"]["median"]
    return {
        "registration_raw": float(raw),
        "registration_gap": float(raw - floor),
        "city_random_median_km": diag_km(s, "city_random"),
        "city_blocked_median_km": diag_km(s, "city_blocked"),
        "procrustes": float(s["procrustes_disparity_global"]),
        "pr": float(s["pca"]["participation_ratio"]),
        "dim95": int(s["pca"]["dim_95"]),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subjects", nargs="+", default=list(SUBJECTS),
                    help="run one subject per process: score_table_at is ~25-30 min per "
                         "table, so 4 subjects x 6 tables serially is ~11 h. Split by "
                         "subject and it is ~2.8 h wall on one 40-core host.")
    ap.add_argument("--n-pc", type=int, default=3)
    ap.add_argument("--n-random", type=int, default=2)
    ap.add_argument("--floor", type=float, default=-7.8016,
                    help="registration floor; the brief states -7.8016")
    ap.add_argument("--out", default=str(OUT / "t56_blockE_ablation_repr.json"))
    a = ap.parse_args(argv)

    idx = CityIndex.load(CACHE / FRAME)
    xyz = idx.xyz
    region = np.load(REGION_FILE)["region"].astype(int)
    TABDIR.mkdir(parents=True, exist_ok=True)

    res, t0 = {}, time.time()
    for name in a.subjects:
        run = SUBJECTS[name]
        if not (RUNS / run / "ckpt_final.pt").exists():
            print(f"  {name}: absent, skipped", flush=True); continue
        E0, sha = load_table(run)
        mu, Q, frac = pcs(E0, a.n_pc)
        row = {"run": run, "checkpoint_sha256": sha,
               "table_var_frac": frac[:10].tolist(), "conditions": {}}

        base = measures(E0, xyz, region, a.floor)
        base["table_energy"] = 0.0
        row["conditions"]["none"] = base
        np.save(TABDIR / f"{name}__none.npy", E0.astype(np.float32))

        for j in range(a.n_pc):
            q = Q[:, j:j + 1]
            Ea = ablate(E0, mu, q)
            m = measures(Ea, xyz, region, a.floor)
            m["table_energy"] = energy(E0, mu, q)
            row["conditions"][f"pc{j+1}"] = m
            np.save(TABDIR / f"{name}__pc{j+1}.npy", Ea.astype(np.float32))

        rnd = []
        for k in range(a.n_random):
            g = np.random.default_rng(9100 + k).normal(size=(E0.shape[1], 1))
            q = g / np.linalg.norm(g)
            Ea = ablate(E0, mu, q)
            m = measures(Ea, xyz, region, a.floor)
            m["table_energy"] = energy(E0, mu, q)
            rnd.append(m)
            if k == 0:
                np.save(TABDIR / f"{name}__random.npy", Ea.astype(np.float32))
        row["conditions"]["random"] = {
            k: float(np.mean([r[k] for r in rnd])) for k in rnd[0]}
        row["conditions"]["random_sd"] = {
            k: float(np.std([r[k] for r in rnd])) for k in rnd[0]}

        res[name] = row
        b = row["conditions"]["none"]
        print(f"\n=== {name} ({run}) sha {sha} ===", flush=True)
        print(f"  {'cond':8s} {'reg_gap':>9s} {'cityrand':>9s} {'cityblk':>9s} "
              f"{'procr':>8s} {'PR':>7s} {'E':>7s}", flush=True)
        for cond in ["none"] + [f"pc{j+1}" for j in range(a.n_pc)] + ["random"]:
            c = row["conditions"][cond]
            print(f"  {cond:8s} {c['registration_gap']:9.3f} "
                  f"{c['city_random_median_km']:9.1f} {c['city_blocked_median_km']:9.1f} "
                  f"{c['procrustes']:8.4f} {c['pr']:7.3f} {c['table_energy']:7.4f}",
                  flush=True)
        dest = Path(a.out); dest.parent.mkdir(parents=True, exist_ok=True)
        with single_writer(dest):
            dest.write_text(json.dumps(
                {"task": "t56_blockE_pc_ablation_representational",
                 "arm_keys": list(ARM_KEYS), "cond_keys": list(COND_KEYS),
                 "floor": a.floor, "primary_cell": PRIMARY, "split_rng": SPLIT_RNG,
                 "e4_matched_control": (
                     "NOT rebuilt, and not an omission. PC1 is the maximum-variance "
                     "direction, so by the Rayleigh quotient no direction orthogonal to "
                     "it can carry more table energy than PC2's share. Any 'matched' "
                     "control would therefore be partly PC1 and circular. PC2/PC3 are "
                     "the substitute and the stronger test."),
                 "table_dir": str(TABDIR.relative_to(ROOT)),
                 "subjects": res, "total_seconds": round(time.time() - t0, 1),
                 "requested": list(a.subjects),
                 "complete": len(res) == len(a.subjects)}, indent=2, default=float))
    print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
