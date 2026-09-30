#!/usr/bin/env python3
"""
Task 64 Block B -- the model's OWN table, FROZEN.

This is `t62_transplant.py` with ONE change: the identity of the source table P.
Task 62 A4 froze the pair-MLP NULL's learned table and trained a fresh body on it,
reaching 0.7926 against the co-trained baseline's 0.8243. That comparison mixes TWO
differences -- whose table it is, AND that it is frozen rather than co-trained -- so the
3.2-point gap cannot be attributed. This arm holds the freezing fixed and varies only
the table's identity: the MODEL's own trained table, frozen the same way.

  FROZEN-OWN ~ baseline  -> freezing costs nothing; the null's table really is worse.
  FROZEN-OWN ~ 0.79      -> the gap was the COST OF FREEZING; the tables are equally useful.
  in between             -> the gap splits, and this arm says how.

MECHANISM (unchanged from t62_transplant.py). `train.py`'s `--embed-pin` takes (P, R)
and applies E <- E - (E R) R^T + P after every optimizer step. With R a FULL orthonormal
basis of R^64 this collapses to E <- P exactly, so the table is bit-frozen for the run.
Same R_SEED as the transplant arm, so the two differ in P alone.

    python3 scripts/t64_frozenown.py --seed 0
"""
from __future__ import annotations

import argparse, hashlib, json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from swm import frames as F                                       # noqa: E402
from swm.cities import CityIndex                                  # noqa: E402

CACHE, RUNS = ROOT / "data" / "cache", ROOT / "runs"
FRAME = "cities_cities15000_wdedup_pop50000.parquet"
OUT_DIR = RUNS / "sep25" / "t64_frozenown"
R_SEED = 12345        # the SAME basis seed as t62_transplant / §42/§45/§56/§59/§60
# THE ONE CHANGE against t62_transplant.py: the model's own table, not the null's.
OWN_CKPT = RUNS / "t39_d64_transformer_seed0" / "ckpt_final.pt"


def load_own_table() -> tuple[np.ndarray, dict]:
    """Extract embed.weight from the baseline checkpoint, with provenance."""
    import torch
    ck = torch.load(OWN_CKPT, map_location="cpu", weights_only=False)
    step = int(ck.get("step", -1))
    if step != 60000:
        raise SystemExit(f"expected the 60k checkpoint, got step={step}")
    W = ck["model"]["embed.weight"]
    P = np.asarray(W.detach().cpu().numpy(), dtype=np.float64)
    prov = {
        "source_ckpt": str(OWN_CKPT.relative_to(ROOT)),
        "source_run": "t39_d64_transformer_seed0",
        "source_step": step,
        "source_dtype": str(W.dtype),
        # sha of the float32 bytes actually written, so the frozen table can be
        # re-verified against the checkpoint at every snapshot.
        "table_sha256_f32": hashlib.sha256(
            P.astype(np.float32).tobytes()).hexdigest()[:16],
    }
    return P, prov


def build(seed: int):
    idx = CityIndex.load(CACHE / FRAME)
    P, prov = load_own_table()
    if P.shape != (idx.n, 64):
        raise SystemExit(f"own table is {P.shape}, expected {(idx.n, 64)}")

    # Full orthonormal basis of R^64 => the pin is an exact assignment E <- P.
    R = F.random_R(64, 64, R_SEED)
    orth = float(np.abs(R.T @ R - np.eye(64)).max())
    if orth > 1e-10:
        raise SystemExit(f"R is not orthonormal: max|R^T R - I| = {orth:g}")

    # Witness that the pin is an identity map on ANY table.
    probe = np.random.default_rng(999).normal(size=P.shape)
    collapsed = probe - (probe @ R) @ R.T + P
    collapse_err = float(np.abs(collapsed - P).max())
    if collapse_err > 1e-9:
        raise SystemExit(f"pin does not collapse to P: max err {collapse_err:g}")

    E = P.copy()
    rn = np.linalg.norm(E, axis=1)

    X, km_per_unit = F.unit_rms(idx.xyz)
    Z = np.hstack([X, np.ones((X.shape[0], 1))])
    W_ls, *_ = np.linalg.lstsq(Z, E, rcond=None)
    lin_r2_true = float(1.0 - ((E - Z @ W_ls) ** 2).sum() / ((E - E.mean(0)) ** 2).sum())

    meta = {
        "arm": "t64_frozenown", "encoding_variant": "OWN-frozen",
        "mode": "frozen_whole", "n_pinned_dims": 64, "seed": seed,
        "R_seed": R_SEED,
        **prov,
        "row_norm_rms": float(np.sqrt((rn ** 2).mean())),
        "row_norm_mean": float(rn.mean()), "row_norm_sd": float(rn.std()),
        "pin_collapse_max_err": collapse_err,
        "R_orthonormality_max_err": orth,
        "global_linear_reader_r2_on_TRUE_coords": lin_r2_true,
        "km_per_unit": km_per_unit,
        "pca": F.pca_spectrum(E),
        "references_on_disk": {
            "baseline_learned_cotrained": 0.8243, "baseline_sd": 0.0033,
            "A4_transplant_null_frozen": 0.7926,
            "T6_frozen_random_table": 0.6632, "T6_perm": 0.8137,
        },
        # share above the random table, (x - 0.6632) / (0.8243 - 0.6632); NEVER a raw ratio
        "table_usefulness_denominator": 0.8243 - 0.6632,
    }
    return E, P, R, meta


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)

    E, P, R, meta = build(a.seed)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"frozenown_seed{a.seed}.npz"
    np.savez(out, E_init=E.astype(np.float32), P=P.astype(np.float32),
             R=R.astype(np.float32), meta=json.dumps(meta))
    print(json.dumps(meta, indent=2))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
