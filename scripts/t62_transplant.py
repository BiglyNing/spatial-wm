#!/usr/bin/env python3
"""
Task 62 Block A4 -- the TABLE TRANSPLANT.

Takes the parameter-matched pair-MLP null's learned embedding table, freezes it WHOLE,
and trains a transformer body on top at the frozen operating point.

MECHANISM. `train.py`'s `--embed-pin` takes (P, R) and applies
    E <- E - (E R) R^T + P
after every optimizer step. With R a FULL orthonormal basis of R^64 this collapses to
E <- P exactly, so the table is bit-frozen for the whole run. This is the same device
`t60_t6pin.py --mode frozen` used to freeze T6 (pin residual 2.6e-07 over 60k steps);
the ONLY change here is the identity of P -- the pair-MLP null's TRAINED table instead
of a random one.

WHY THIS BLOCK. The null's table probes AS WELL AS OR BETTER THAN the model's on every
representational measure in the project -- and BETTER wherever the probe has to GENERALISE
to held-out cities. Stated with the fold design named, because the same quantity under a
different design says something weaker (§49, §47i, §48d, §13 row 128):
  * probe median error, `city_random` folds: null 462 km vs model 728 / 623 / 615 -- the
    null BEATS the model;
  * probe median error, `city_blocked` folds: null 1,406 km vs 1,821 / 1,511 / 1,774 --
    the null BEATS the model;
  * global fit, nothing held out: null 462 km vs model 364-514, i.e. INSIDE the model's
    own three-seed spread (the V=2,092 MLP margin of +0.058 is now +0.007);
  * coherence readout distance: null 875 km vs 604.5 +/- 88.8 -- null reads FURTHER;
  * UMAP region purity: null 0.810-0.812 vs 0.664-0.704, above the model's three-seed max.
All of this from a model that is AT CHANCE on the task (0.5084 adversarial vs 0.8243).
§49's sharp form: the table's location structure is real, local, and ANTI-correlated with
task competence. This block asks the only question that separates a readable table from a
useful one. The references already on disk are baseline 0.8243 +/- 0.0033, T6-frozen
(random table) 0.6632 and T6-perm 0.8137.

    python3 scripts/t62_transplant.py --seed 0
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from swm import frames as F                                       # noqa: E402
from swm.cities import CityIndex                                  # noqa: E402

CACHE, RUNS = ROOT / "data" / "cache", ROOT / "runs"
FRAME = "cities_cities15000_wdedup_pop50000.parquet"
OUT_DIR = RUNS / "sep15" / "t62_transplant"
R_SEED = 12345        # the SAME basis seed as §42/§45/§56/§59/§60
NULL_TABLE = RUNS / "t39_d64_pairmlp_seed0" / "embedding_table.npy"


def build(seed: int):
    idx = CityIndex.load(CACHE / FRAME)
    P = np.asarray(np.load(NULL_TABLE), dtype=np.float64)
    if P.shape != (idx.n, 64):
        raise SystemExit(f"null table is {P.shape}, expected {(idx.n, 64)}")

    # Full orthonormal basis of R^64 => the pin is an exact assignment E <- P.
    R = F.random_R(64, 64, R_SEED)
    orth = float(np.abs(R.T @ R - np.eye(64)).max())
    if orth > 1e-10:
        raise SystemExit(f"R is not orthonormal: max|R^T R - I| = {orth:g}")

    # Witness that the pin really is an identity map on ANY table, which is what makes
    # "the table is frozen" a property of the construction rather than a hope.
    probe = np.random.default_rng(999).normal(size=P.shape)
    collapsed = probe - (probe @ R) @ R.T + P
    collapse_err = float(np.abs(collapsed - P).max())
    if collapse_err > 1e-9:
        raise SystemExit(f"pin does not collapse to P: max err {collapse_err:g}")

    E = P.copy()
    rn = np.linalg.norm(E, axis=1)

    # How much TRUE position a global linear reader gets out of the transplanted table --
    # the quantity this block is testing the usefulness of.
    X, km_per_unit = F.unit_rms(idx.xyz)
    Z = np.hstack([X, np.ones((X.shape[0], 1))])
    W_ls, *_ = np.linalg.lstsq(Z, E, rcond=None)
    lin_r2_true = float(1.0 - ((E - Z @ W_ls) ** 2).sum() / ((E - E.mean(0)) ** 2).sum())

    meta = {
        "arm": "t62_transplant", "encoding_variant": "PAIRMLP-frozen",
        "mode": "frozen_whole", "n_pinned_dims": 64, "seed": seed,
        "R_seed": R_SEED,
        "source_table": str(NULL_TABLE.relative_to(ROOT)),
        "source_run": "t39_d64_pairmlp_seed0",
        "source_sha16": F.sha16(P) if hasattr(F, "sha16") else None,
        "row_norm_rms": float(np.sqrt((rn ** 2).mean())),
        "row_norm_mean": float(rn.mean()), "row_norm_sd": float(rn.std()),
        "pin_collapse_max_err": collapse_err,
        "R_orthonormality_max_err": orth,
        "global_linear_reader_r2_on_TRUE_coords": lin_r2_true,
        "km_per_unit": km_per_unit,
        "pca": F.pca_spectrum(E),
        "references_on_disk": {
            "baseline_learned_table": 0.8243, "baseline_sd": 0.0033,
            "T6_frozen_random_table": 0.6632, "T6_perm": 0.8137,
        },
    }
    return E, P, R, meta


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)

    E, P, R, meta = build(a.seed)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"transplant_seed{a.seed}.npz"
    np.savez(out, E_init=E.astype(np.float32), P=P.astype(np.float32),
             R=R.astype(np.float32), meta=json.dumps(meta))
    print(json.dumps(meta, indent=2))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
