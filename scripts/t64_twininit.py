#!/usr/bin/env python3
"""
Task 64 Block C1 -- IDENTICAL-INIT TWINS.

Task 62 A3 inserted 150 twin tokens at identical coordinates and found their rows end
60k steps apart at Euclidean distance 0.2461 -- read there as "as far apart as a real
10 km pair", and taken to refute a coordinate table. But the twins started apart too
(0.2266 at step 0, from independent random init) and moved only 0.0195 over the whole
run. That is what LEFTOVER INITIALIZATION looks like, not what window history looks like.

This arm removes the confound: A3 exactly, except each twin's row is initialized to its
parent's EXACT row, so the pair starts bitwise identical. The twins then receive
different gradients ONLY by landing in different windows, so any drift measures window
history with initialization removed.

  twins stay ~0      -> A3's residual was leftover init. A3's verdict is WITHDRAWN and
                        becomes "gradient descent leaves unconstrained dimensions at
                        their initial values".
  twins drift ~0.25  -> the separation IS produced by training on different windows.
                        A3's mechanism is supported directly.
  in between         -> report the fraction of A3's residual reproduced.

CONSTRUCTION. `model.py` draws the random table first and only then overwrites it from
`--embed-init`, so the torch RNG stream is untouched and `source_vec` plus every encoder
weight get the draws they would have got. This builder therefore REPRODUCES that exact
draw -- same seed, same order, same shapes -- and changes only the 150 twin rows. Every
non-twin row is bitwise identical to what A3 itself started from.

    python3 scripts/t64_twininit.py --seed 0
"""
from __future__ import annotations

import argparse, hashlib, json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

RUNS = ROOT / "runs"
DUP_MANIFEST = RUNS / "sep15" / "t62_dup" / "dup_manifest.json"
OUT_DIR = RUNS / "sep25" / "t64_twininit"
N_CITIES = 9671          # A3's vocabulary, 9,521 + 150 twins
D_EMBED = 64
EMBED_INIT_STD = 0.02    # ModelConfig default, as A3 used


def build(seed: int):
    import torch
    from torch import nn

    man = json.loads(DUP_MANIFEST.read_text())
    pairs = [(int(a), int(b)) for a, b in man["duplicate_pairs"]]
    if man["V_after"] != N_CITIES or len(pairs) != 150:
        raise SystemExit(f"manifest mismatch: V={man['V_after']} pairs={len(pairs)}")
    if float(man["duplicate_sep_km_max"]) != 0.0:
        raise SystemExit("twins are not at identical coordinates")

    # Reproduce model.py's draw EXACTLY: manual_seed(tcfg.seed), then the embedding is
    # the first module constructed inside SetTransformer.
    torch.manual_seed(seed)
    emb = nn.Embedding(N_CITIES, D_EMBED)
    nn.init.normal_(emb.weight, std=EMBED_INIT_STD)
    E = emb.weight.detach().cpu().numpy().astype(np.float64).copy()
    E_before = E.copy()

    # THE ONE CHANGE: each twin starts on its parent's exact row.
    for parent, twin in pairs:
        E[twin] = E[parent]

    # Assert bitwise identity in the float32 that actually gets written and loaded.
    E32 = E.astype(np.float32)
    max_abs = 0.0
    for parent, twin in pairs:
        d = np.abs(E32[twin] - E32[parent]).max()
        max_abs = max(max_abs, float(d))
    if max_abs != 0.0:
        raise SystemExit(f"twin rows are not bitwise identical: max |diff| {max_abs:g}")
    # ... and that NOTHING ELSE moved.
    untouched = np.setdiff1d(np.arange(N_CITIES), np.array([t for _, t in pairs]))
    if not np.array_equal(E32[untouched], E_before.astype(np.float32)[untouched]):
        raise SystemExit("non-twin rows were modified")

    twin_ids = np.array(sorted(t for _, t in pairs), dtype=np.int64)
    parent_ids = np.array([p for p, _ in sorted(pairs, key=lambda x: x[1])],
                          dtype=np.int64)

    # A3's own step-0 twin distance, for the contrast this arm is built to make.
    d0_a3 = float(np.linalg.norm(
        E_before[[t for _, t in pairs]] - E_before[[p for p, _ in pairs]],
        axis=1).mean())

    meta = {
        "arm": "t64_twininit", "encoding_variant": "A3-identical-init",
        "seed": seed, "n_cities": N_CITIES, "d_embed": D_EMBED,
        "embed_init_std": EMBED_INIT_STD,
        "n_twin_pairs": len(pairs),
        "source_manifest": str(DUP_MANIFEST.relative_to(ROOT)),
        "dup_frame": man["new_frame"],
        "twin_rows_bitwise_identical_at_step0": True,
        "max_abs_twin_row_diff_f32": max_abs,
        "mean_twin_distance_step0_THIS_ARM": 0.0,
        "mean_twin_distance_step0_A3_independent_init": d0_a3,
        "a3_reference": {"step0": 0.2266, "step60k": 0.2461},
        "table_sha256_f32": hashlib.sha256(E32.tobytes()).hexdigest()[:16],
        "twin_ids": twin_ids.tolist(), "parent_ids": parent_ids.tolist(),
    }
    return E32, meta


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)

    E32, meta = build(a.seed)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"twininit_seed{a.seed}.npz"
    np.savez(out, E_init=E32, meta=json.dumps(meta))
    show = {k: v for k, v in meta.items() if k not in ("twin_ids", "parent_ids")}
    print(json.dumps(show, indent=2))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
