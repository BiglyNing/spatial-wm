#!/usr/bin/env python3
"""
Task 46 Arm 1 -- build the subspace-pinned embedding initialiser.

    E = pinned  +  F,      pinned = sqrt(f) * a * S   (FROZEN)
                           F      = the baseline's own random draw, projected off
                                    span(R) and rescaled

`S` is the mean-centred unit-RMS ECEF table mapped through the SAME 64x3 orthonormal
basis `R` Stage 0 calibrated (`frames.random_R`, rng 12345) and re-normalised to row-RMS
exactly 1 -- i.e. `task45_init.build`'s `S`, bit for bit, so the pinned frame and the
calibration ladder live in one subspace.

## Why `f`, when the task wrote `E = a*(X R^T) + F`

Those two constraints over-determine the scale. `a * S` alone already has row-norm RMS
`a` = 0.15986, because `S` is normalised to unit row-RMS; so "scale F so the total
row-norm RMS again matches 0.15986" forces `F = 0`, which is not this arm but its own
fallback. The budget has to be split. `f = 0.9` splits it exactly as Stage 1's
`prior_injected` did, which buys the comparison that matters: `subspace_pinned` and
`prior_injected` then start from the *same* initial geometry at the *same* total scale
and differ in exactly one thing -- whether the coordinate subspace is frozen or free.
That is the flat-direction test with one factor moving.

The frame's amplitude does not affect whether it is readable: the constraint holds
`E R == P R` exactly, so a linear probe recovers `X` from `E` at any `f > 0`. What `f`
sets is only how loud the frame is at initialisation relative to the free complement --
and note that the complement is free to *grow*, so the model can always drown the frame
even though it can never remove it. That asymmetry is a property of the arm, not of `f`,
and is reported with the results.

    python3 scripts/task46_pin.py --f 0.9 --seed 0
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from swm import frames as F                                       # noqa: E402
from swm.cities import CityIndex                                  # noqa: E402
from swm.locks import single_writer                               # noqa: E402
from task45_init import baseline_row_norm_rms                     # noqa: E402

CACHE, RUNS = ROOT / "data" / "cache", ROOT / "runs"
FRAME = "cities_cities15000_wdedup_pop50000.parquet"
OUT_DIR = RUNS / "aug30" / "t46_pin"


def build(f: float, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    idx = CityIndex.load(CACHE / FRAME)
    X, km_per_unit = F.unit_rms(idx.xyz)
    R = F.random_R(64, 3, 12345)
    S = X @ R.T
    S = S / np.sqrt((S ** 2).sum(1).mean())                 # row-RMS exactly 1

    c, base_meta = baseline_row_norm_rms()                  # 0.15986, measured
    a = c
    b = c / np.sqrt(S.shape[1])

    # `pinned` is what the training loop re-imposes after every step.
    pinned = np.sqrt(f) * a * S

    # F starts from the baseline's own random draw -- the SAME generator Stage 1's
    # noise term used, so the free complement is initialised identically to
    # prior_injected's -- then has its component inside span(R) removed. Projecting
    # first and rescaling second matters: projecting away 3 of 64 dimensions removes
    # ~4.7% of the draw's energy, so rescaling afterwards is what actually lands the
    # total on the baseline's row-norm RMS.
    N = np.random.default_rng(1000 + seed).normal(size=S.shape)
    N = N * np.sqrt(N.shape[1]) / np.sqrt((N ** 2).sum(1).mean())   # row-RMS = sqrt(d)
    Fc = np.sqrt(1.0 - f) * b * N
    Fc = Fc - (Fc @ R) @ R.T                                # onto the complement
    # rescale the complement so that ||E|| row-RMS lands on c exactly. pinned and Fc are
    # orthogonal row-wise, so  mean|E_i|^2 = f*c^2 + s^2 * mean|Fc_i|^2.
    cur = float((Fc ** 2).sum(1).mean())
    want = (1.0 - f) * c ** 2
    s = np.sqrt(want / cur) if cur > 0 else 0.0
    Fc = Fc * s

    E = pinned + Fc
    rn = np.linalg.norm(E, axis=1)
    meta = {
        "arm": "subspace_pinned", "f": f, "a": float(a), "b": float(b), "seed": seed,
        "R_seed": 12345, "noise_seed": 1000 + seed,
        "complement_rescale": float(s),
        "baseline_row_norm_rms": c, "baseline_init": base_meta,
        "achieved_row_norm_rms": float(np.sqrt((rn ** 2).mean())),
        "achieved_row_norm_mean": float(rn.mean()),
        "achieved_row_norm_sd": float(rn.std()),
        "achieved_signal_fraction": float(((E @ R) ** 2).sum() / (E ** 2).sum()),
        "pinned_row_norm_rms": float(np.sqrt((pinned ** 2).sum(1).mean())),
        "complement_row_norm_rms": float(np.sqrt((Fc ** 2).sum(1).mean())),
        # the invariant the training loop asserts on
        "init_frame_residual": float(
            np.linalg.norm(E @ R - pinned @ R) / np.linalg.norm(pinned @ R)),
        "complement_leak": float(np.abs(Fc @ R).max()),
        "n_free_dims": int(S.shape[1] - R.shape[1]),
        "km_per_unit": km_per_unit,
        "pca": F.pca_spectrum(E),
    }
    return E, pinned, R, meta


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--f", type=float, default=0.9)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"pin_f{a.f:.2f}_seed{a.seed}.npz"
    with single_writer(out):
        E, P, R, meta = build(a.f, a.seed)
        np.savez(out, E_init=E.astype(np.float32), P=P.astype(np.float32),
                 R=R.astype(np.float32), meta=json.dumps(meta))
    print(json.dumps(meta, indent=2, default=float))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
