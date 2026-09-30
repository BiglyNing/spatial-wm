#!/usr/bin/env python3
"""
Task 47 -- build the rank-r subspace-pinned embedding initialiser.

    E = pinned + F,     pinned = sqrt(f) * a * S_r     (FROZEN, inside span(R_r))
                        F      = a random draw projected onto the complement of
                                 span(R_r) and rescaled

with `S_r` the PCA-nested signal of `task47_geom` and `R_r = R[:, :r]` the first r
columns of the ONE frozen 64x3 basis (rng 12345). Nesting is the design: span(R_1) is
inside span(R_2) is inside span(R_3), so the rank axis compares three arms whose pinned
subspaces are contained in one another rather than three unrelated random draws.

This is `task46_pin.build` with two generalisations and nothing else moved:

  r          rank of the pinned frame. r = 3 spans the SAME subspace Task 46 Arm 1
             pinned (see task47_geom); r = 1, 2 pin its leading PCA directions.
  d_embed    embedding width, for the capacity axis. `R` is 64x3 and cannot be used at
             another width, so at d != 64 the basis is redrawn by the SAME generator
             at the new width: `frames.random_R(d, 3, 12345)`. This is a real deviation
             from "the same R", forced by the fact that d_embed IS the changed variable
             on that axis, and is reported with the C1/C2 cells. The particular random
             3-dim subspace of R^d is arbitrary at init in any case -- the model has no
             preferred basis before training -- so nothing is smuggled in by the redraw.

## Scale, exactly as Task 46 set it

`pinned` and `F` are row-wise orthogonal by construction, so

    mean|E_i|^2 = f * c^2 + mean|F_i|^2

and rescaling `F` to `(1-f) * c^2` lands BOTH constraints exactly: signal fraction f and
row-norm RMS c. `c` is measured from a real `SetTransformer` at the arm's own d_embed,
never assumed -- so a d_embed=11 arm starts at the scale a d_embed=11 baseline starts at,
which is the invariant that makes C1/C2 readable against C3.

    python3 scripts/task47_pin.py --rank 1 --f 0.9 --seed 0
    python3 scripts/task47_pin.py --rank 3 --f 0.9 --seed 0 --d-embed 11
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
from swm.locks import single_writer                               # noqa: E402
from task47_geom import geometry                                  # noqa: E402

RUNS = ROOT / "runs"
BASELINE = RUNS / "t39_d64_transformer_seed0"
OUT_DIR = RUNS / "aug31" / "t47_pin"


def row_norm_rms_at(d_embed: int) -> tuple[float, dict]:
    """Measured, not assumed: build the model at this width and look at its table."""
    import torch
    from swm.model import ModelConfig, SetTransformer
    cfg = json.loads((BASELINE / "config.json").read_text())
    m = dict(cfg["model"])
    m["d_embed"] = d_embed
    m["embed_init"] = m["embed_pin"] = None
    mcfg = ModelConfig(**m)
    torch.manual_seed(cfg["train"]["seed"])
    W = SetTransformer(mcfg).embed.weight.detach().numpy()
    n = np.linalg.norm(W, axis=1)
    return float(np.sqrt((n ** 2).mean())), {
        "embed_init_std": mcfg.embed_init_std, "d_embed": d_embed,
        "row_norm_mean": float(n.mean()), "row_norm_sd": float(n.std()),
        "measured_from": BASELINE.name}


def build(rank: int, f: float, seed: int, d_embed: int = 64,
          pcs: tuple[int, ...] | None = None):
    """`pcs` overrides the nested PCA prefix with an explicit choice of coordinate
    directions, 1-indexed. The default (None) is the brief's nested ladder,
    pcs = (1, ..., rank). §43g is why the override exists: read-out weight mass and
    single-direction ablation both order the model's reliance q3 > q2 > q1, the REVERSE
    of the PCA variance ordering the ladder is built on, so a rank-1 arm on PC1 hands
    over the direction the model relies on least. `--pcs 3` pins latitude instead, which
    is the same *rank* with the ordering confound removed."""
    idx, X, Xp, V, w, R64, km_per_unit = geometry()
    if d_embed == 64:
        Rd, basis_note = R64, "frozen R = frames.random_R(64, 3, 12345)"
    else:
        Rd = F.random_R(d_embed, 3, 12345)
        basis_note = (f"redrawn at width {d_embed}: frames.random_R({d_embed}, 3, 12345)"
                      " -- see module docstring")
    R_r = Rd[:, :rank]

    cols = tuple(range(rank)) if pcs is None else tuple(c - 1 for c in pcs)
    if len(cols) != rank or not all(0 <= c < 3 for c in cols):
        raise SystemExit(f"--pcs {pcs} does not name {rank} of PC1..PC3")
    S = Xp[:, cols] @ R_r.T
    S = S / np.sqrt((S ** 2).sum(1).mean())                  # row-RMS exactly 1

    c, base_meta = row_norm_rms_at(d_embed)
    a, b = c, c / np.sqrt(d_embed)
    pinned = np.sqrt(f) * a * S

    N = np.random.default_rng(1000 + seed).normal(size=(len(S), d_embed))
    N = N * np.sqrt(d_embed) / np.sqrt((N ** 2).sum(1).mean())      # row-RMS = sqrt(d)
    Fc = np.sqrt(1.0 - f) * b * N
    Fc = Fc - (Fc @ R_r) @ R_r.T                             # onto the complement
    cur = float((Fc ** 2).sum(1).mean())
    want = (1.0 - f) * c ** 2
    s = np.sqrt(want / cur) if cur > 0 else 0.0
    Fc = Fc * s

    E = pinned + Fc
    rn = np.linalg.norm(E, axis=1)
    meta = {
        "arm": "subspace_pinned", "task": "47", "rank": rank, "f": f, "seed": seed,
        "pcs": [c + 1 for c in cols], "pc_order": "nested" if pcs is None else "explicit",
        "d_embed": d_embed, "n_free_dims": d_embed - rank,
        "a": float(a), "b": float(b), "R_seed": 12345, "R_basis": basis_note,
        "noise_seed": 1000 + seed, "complement_rescale": float(s),
        "pca_var_frac": (w / w.sum()).tolist(),
        "baseline_row_norm_rms": c, "baseline_init": base_meta,
        "achieved_row_norm_rms": float(np.sqrt((rn ** 2).mean())),
        "achieved_row_norm_mean": float(rn.mean()),
        "achieved_row_norm_sd": float(rn.std()),
        "achieved_signal_fraction": float(((E @ R_r) ** 2).sum() / (E ** 2).sum()),
        "pinned_row_norm_rms": float(np.sqrt((pinned ** 2).sum(1).mean())),
        "complement_row_norm_rms": float(np.sqrt((Fc ** 2).sum(1).mean())),
        "init_frame_residual": float(
            np.linalg.norm(E @ R_r - pinned @ R_r) / np.linalg.norm(pinned @ R_r)),
        "complement_leak": float(np.abs(Fc @ R_r).max()),
        "km_per_unit": km_per_unit,
        "pca": F.pca_spectrum(E),
    }
    # the two tolerances the task spec refuses to loosen
    meta["row_norm_rms_match_dp"] = -int(np.floor(np.log10(
        abs(meta["achieved_row_norm_rms"] - c) + 1e-300))) if \
        meta["achieved_row_norm_rms"] != c else 16
    meta["signal_fraction_err"] = abs(meta["achieved_signal_fraction"] - f)
    return E, pinned, R_r, meta


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rank", type=int, required=True, choices=[1, 2, 3])
    p.add_argument("--f", type=float, default=0.9)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--d-embed", type=int, default=64)
    p.add_argument("--pcs", type=int, nargs="+", default=None,
                   help="which PCA coordinate directions to pin, 1-indexed. Default is "
                        "the nested prefix 1..rank. See §43g.")
    p.add_argument("--tag", default=None,
                   help="filename tag, so a non-default --pcs cannot overwrite the "
                        "nested cell's initialiser")
    a = p.parse_args(argv)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"_{a.tag}" if a.tag else ""
    out = OUT_DIR / f"pin_r{a.rank}{tag}_f{a.f:.2f}_d{a.d_embed}_seed{a.seed}.npz"
    with single_writer(out):
        E, P, R_r, meta = build(a.rank, a.f, a.seed, a.d_embed,
                                tuple(a.pcs) if a.pcs else None)
        if meta["signal_fraction_err"] > 1e-12:
            raise SystemExit(f"signal fraction off by {meta['signal_fraction_err']:.3e}")
        if abs(meta["achieved_row_norm_rms"] - meta["baseline_row_norm_rms"]) > 1e-15:
            raise SystemExit("row-norm RMS does not match the baseline's exactly")
        np.savez(out, E_init=E.astype(np.float32), P=P.astype(np.float32),
                 R=R_r.astype(np.float32), meta=json.dumps(meta))
    print(json.dumps({k: v for k, v in meta.items() if k != "pca"}, indent=2,
                     default=float))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
