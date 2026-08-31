#!/usr/bin/env python3
"""
Task 45 Stage 1 -- build the prior-injected embedding initialiser.

    E_init = sqrt(f) * a * (X R^T)  +  sqrt(1-f) * b * N(0,1)

X is the mean-centred, unit-RMS ECEF coordinate table and R is the SAME 64x3 orthonormal
draw Stage 0 calibrated in (`frames.random_R`, rng 12345), so the injected map and the
calibration ladder live in one subspace and a Stage 1 trajectory can be read straight off
Stage 0's scale.

`a` and `b` are set so the row-norm RMS of `E_init` equals the row-norm RMS the baseline's
own random init produces -- measured from a real `SetTransformer(ModelConfig(**baseline
config))`, not assumed -- so the arm and its baseline start at the same scale and the only
difference is *where the rows are*. `f` is the share of row variance carried by the
coordinate subspace. Rows stay fully trainable; nothing is frozen.

`--shuffled` permutes the city -> coordinate assignment before injection and changes
nothing else: same R, same f, same row norms, same spectrum. It is the control that
separates "a coordinate-shaped init eases optimisation" from "correct geography does".

    python3 scripts/task45_init.py --f 0.6 --seed 0
    python3 scripts/task45_init.py --f 0.6 --seed 0 --shuffled
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from swm import frames as F                                       # noqa: E402
from swm.cities import CityIndex                                  # noqa: E402
from swm.locks import single_writer                               # noqa: E402

CACHE, RUNS = ROOT / "data" / "cache", ROOT / "runs"
FRAME = "cities_cities15000_wdedup_pop50000.parquet"
BASELINE = RUNS / "t39_d64_transformer_seed0"
OUT_DIR = RUNS / "aug29" / "t45_init"


def baseline_row_norm_rms() -> tuple[float, dict]:
    """Measured, not assumed: build the baseline's model and look at its table."""
    import torch
    from swm.model import ModelConfig, SetTransformer
    cfg = json.loads((BASELINE / "config.json").read_text())
    mcfg = ModelConfig(**cfg["model"])
    torch.manual_seed(cfg["train"]["seed"])
    W = SetTransformer(mcfg).embed.weight.detach().numpy()
    n = np.linalg.norm(W, axis=1)
    return float(np.sqrt((n ** 2).mean())), {
        "embed_init_std": mcfg.embed_init_std, "d_embed": mcfg.d_embed,
        "row_norm_mean": float(n.mean()), "row_norm_sd": float(n.std())}


def build(f: float, seed: int, shuffled: bool) -> tuple[np.ndarray, dict]:
    idx = CityIndex.load(CACHE / FRAME)
    X, km_per_unit = F.unit_rms(idx.xyz)
    R = F.random_R(64, 3, 12345)
    S = X @ R.T
    S = S / np.sqrt((S ** 2).sum(1).mean())                 # row-RMS exactly 1
    if shuffled:
        perm = np.random.default_rng(9000 + seed).permutation(len(S))
        S = S[perm]
    else:
        perm = None

    N = np.random.default_rng(1000 + seed).normal(size=S.shape)
    N = N * np.sqrt(N.shape[1]) / np.sqrt((N ** 2).sum(1).mean())   # row-RMS = sqrt(d)

    c, base_meta = baseline_row_norm_rms()
    a = c                                   # so sqrt(f)*a*S has row-RMS sqrt(f)*c
    b = c / np.sqrt(S.shape[1])             # so sqrt(1-f)*b*N has row-RMS sqrt(1-f)*c
    E = np.sqrt(f) * a * S + np.sqrt(1.0 - f) * b * N

    rn = np.linalg.norm(E, axis=1)
    proj = E @ R                            # component inside the coordinate subspace
    meta = {
        "f_nominal": f, "a": float(a), "b": float(b), "seed": seed,
        "shuffled_coords": shuffled,
        "R_seed": 12345, "noise_seed": 1000 + seed,
        "perm_seed": (9000 + seed) if shuffled else None,
        "baseline_run": BASELINE.name,
        "baseline_row_norm_rms": c, "baseline_init": base_meta,
        "achieved_row_norm_rms": float(np.sqrt((rn ** 2).mean())),
        "achieved_row_norm_mean": float(rn.mean()),
        "achieved_row_norm_sd": float(rn.std()),
        # f is *nominal*: a plain N(0,1) puts 3/64 of its own variance inside span(R),
        # so the realised signal fraction is slightly above f. Reported, not hidden.
        "achieved_signal_fraction": float((proj ** 2).sum() / (E ** 2).sum()),
        "km_per_unit": km_per_unit,
        "pca": F.pca_spectrum(E),
    }
    return E, meta


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--f", type=float, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--shuffled", action="store_true")
    a = p.parse_args(argv)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    kind = "shuffled" if a.shuffled else "prior"
    out = OUT_DIR / f"{kind}_f{a.f:.2f}_seed{a.seed}.npz"
    with single_writer(out):
        E, meta = build(a.f, a.seed, a.shuffled)
        np.savez(out, E_init=E.astype(np.float32), meta=json.dumps(meta))
    print(json.dumps(meta, indent=2, default=float))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
