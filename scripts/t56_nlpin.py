#!/usr/bin/env python3
"""
Task 56 A3 -- NLPIN, the NONLINEAR positive control.

WHY. Every CAUSAL and BEHAVIOURAL positive control in this project is §42's
`subspace_pinned` arm, which carries a LINEAR frame by construction. Three findings rest
on that and cannot currently distinguish "the model has no frame" from "the model has a
frame my linear instrument cannot see":

  (i)   §51 b2 "bearing is never constructed at any depth" -- a LINEAR regression from
        gradient to bearing, demonstrated only on LINEARLY-encoded bearing.
  (ii)  §49 d1 gradient fraction -- PROJECTS ONTO A FIXED 3-D LINEAR SUBSPACE.
  (iii) §49 d2 invented-city -- validates the method, for a linear frame only.

NOT affected: §50's inversion (no pinned control at all; optimised against the model's
own outputs and validated by held-out-window transfer) and §51 b3's metric-scaling slope
(a property of any metric regardless of encoding).

WHAT THIS BUILDS -- NLPIN-a, WARPED COORDINATES IN A LINEAR SUBSPACE.

    E = sqrt(f) * a * S_warp  +  F,     S_warp = normalise( W(X) @ R.T )

`W` is §47 c2's T8 warp, REUSED not reinvented: `frames.table_nonlinear(X, R, seed=7,
n_blocks=3, strength=0.6, freq=3.0)` -- the exact call `t51_blockC.py` makes, so this arm
and the T8 rung of the probe ladder carry the SAME warp.

The critical structural property: `W(X) @ R.T` still lies in the SAME 3-D linear subspace
`span(R)` that the linear pin uses. So
  * the training loop's projection hook `W <- W - (W R) R^T + P` works UNCHANGED,
  * the frame-intact assertion at 1e-4 works UNCHANGED,
  * §49 d1's gradient-fraction statistic SHOULD still fire (there IS a fixed 3-D subspace
    to project onto),
  * but BEARING is now a nonlinear function of the frozen content.
That is exactly what makes this the direct test of (i), and why it is the cheapest of the
two nonlinearities to build. NLPIN-b (a curved manifold with no fixed subspace, the test
of (ii)/(iii)) needs a per-row tangent-space constraint and is not this file.

EVERYTHING ELSE MATCHES §42 EXACTLY -- f=0.900, a from `baseline_row_norm_rms()`, the same
R (`frames.random_R(64, 3, 12345)`), the same complement noise seed (1000+seed), the same
project-then-rescale order, the same npz field names. A control that differs in two ways
controls for neither.

    python3 scripts/t56_nlpin.py --f 0.9 --seed 0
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
from swm.locks import single_writer                               # noqa: E402
from task45_init import baseline_row_norm_rms                     # noqa: E402

CACHE, RUNS = ROOT / "data" / "cache", ROOT / "runs"
FRAME = "cities_cities15000_wdedup_pop50000.parquet"
OUT_DIR = RUNS / "sep08" / "t56_nlpin"

# §47 c2 / t51_blockC.py T8_nonlinear, verbatim.
WARP = dict(seed=7, n_blocks=3, strength=0.6, freq=3.0)


def build(f: float, seed: int):
    idx = CityIndex.load(CACHE / FRAME)
    X, km_per_unit = F.unit_rms(idx.xyz)
    R = F.random_R(64, 3, 12345)

    # THE ONE CHANGE against task46_pin.build: S comes from the warped coordinates.
    S_lin = X @ R.T
    S_lin = S_lin / np.sqrt((S_lin ** 2).sum(1).mean())
    S, warp_meta = F.table_nonlinear(X, R, WARP["seed"], n_blocks=WARP["n_blocks"],
                                     strength=WARP["strength"], freq=WARP["freq"])
    S = S / np.sqrt((S ** 2).sum(1).mean())                 # row-RMS exactly 1

    c, base_meta = baseline_row_norm_rms()
    a = c
    b = c / np.sqrt(S.shape[1])
    pinned = np.sqrt(f) * a * S

    N = np.random.default_rng(1000 + seed).normal(size=S.shape)
    N = N * np.sqrt(N.shape[1]) / np.sqrt((N ** 2).sum(1).mean())
    Fc = np.sqrt(1.0 - f) * b * N
    Fc = Fc - (Fc @ R) @ R.T
    cur = float((Fc ** 2).sum(1).mean())
    want = (1.0 - f) * c ** 2
    s = np.sqrt(want / cur) if cur > 0 else 0.0
    Fc = Fc * s

    E = pinned + Fc
    rn = np.linalg.norm(E, axis=1)

    # How nonlinear is it, actually? Row-wise cosine between the warped frame and the
    # linear one it replaces, and the R^2 of a global linear reader X -> S. If the warp
    # were weak these would sit at 1.0 and the arm would not be a nonlinear control.
    cos = float(np.mean(np.sum(S * S_lin, 1)
                        / (np.linalg.norm(S, axis=1) * np.linalg.norm(S_lin, axis=1))))
    Z = np.hstack([X, np.ones((X.shape[0], 1))])
    W_ls, *_ = np.linalg.lstsq(Z, S, rcond=None)
    resid = S - Z @ W_ls
    lin_r2 = float(1.0 - (resid ** 2).sum() / ((S - S.mean(0)) ** 2).sum())

    meta = {
        "arm": "nlpin_a_warped_subspace", "encoding_variant": "NLPIN-a",
        "warp": dict(WARP), "warp_meta_keys": sorted(warp_meta.keys())
        if isinstance(warp_meta, dict) else None,
        "f": f, "a": float(a), "b": float(b), "seed": seed,
        "R_seed": 12345, "noise_seed": 1000 + seed,
        "complement_rescale": float(s),
        "baseline_row_norm_rms": c, "baseline_init": base_meta,
        "achieved_row_norm_rms": float(np.sqrt((rn ** 2).mean())),
        "achieved_row_norm_mean": float(rn.mean()),
        "achieved_row_norm_sd": float(rn.std()),
        "achieved_signal_fraction": float(((E @ R) ** 2).sum() / (E ** 2).sum()),
        "pinned_row_norm_rms": float(np.sqrt((pinned ** 2).sum(1).mean())),
        "complement_row_norm_rms": float(np.sqrt((Fc ** 2).sum(1).mean())),
        "init_frame_residual": float(
            np.linalg.norm(E @ R - pinned @ R) / np.linalg.norm(pinned @ R)),
        "complement_leak": float(np.abs(Fc @ R).max()),
        "n_free_dims": int(S.shape[1] - R.shape[1]),
        "km_per_unit": km_per_unit,
        # the nonlinearity witnesses
        "warp_vs_linear_row_cosine": cos,
        "global_linear_reader_r2_on_frame": lin_r2,
        "frame_in_span_R_residual": float(
            np.linalg.norm(pinned - (pinned @ R) @ R.T) / np.linalg.norm(pinned)),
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
    out = OUT_DIR / f"nlpin_a_f{a.f:.2f}_seed{a.seed}.npz"
    with single_writer(out):
        E, P, R, meta = build(a.f, a.seed)
        np.savez(out, E_init=E.astype(np.float32), P=P.astype(np.float32),
                 R=R.astype(np.float32), meta=json.dumps(meta))
    # Assertions that must hold for this to BE §42's arm with only the encoding changed.
    assert abs(meta["achieved_row_norm_rms"] - 0.15986) < 1e-4, meta["achieved_row_norm_rms"]
    assert abs(meta["achieved_signal_fraction"] - a.f) < 1e-3, meta["achieved_signal_fraction"]
    assert meta["init_frame_residual"] < 1e-6, meta["init_frame_residual"]
    assert meta["frame_in_span_R_residual"] < 1e-6, meta["frame_in_span_R_residual"]
    print(json.dumps(meta, indent=2, default=float))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
