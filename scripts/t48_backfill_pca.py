#!/usr/bin/env python3
"""
Task 49 §4 -- back-fill dim_95 and entropy_dim into scores written by the defective reader.

The defect: `effective_dim` asked `frames.pca_spectrum` for `dim_95` and an eigenvalue
key, neither of which it returns. `dict.get` produced `dim_95: null` and skipped
`entropy_dim` silently -- no exception, no warning, an artifact that looks complete.

This recomputes the spectrum from the snapshot each block was actually scored on,
verifying the stored `emb_sha256` first so a back-fill can never be attached to a
different table than the one the transfer cells came from (§41e / A7). PCA on a
9,521 x d table is milliseconds, so nothing expensive is redone.

Idempotent: a block already carrying a real `dim_95` is left alone unless --force.

    python3 scripts/t48_backfill_pca.py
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

from swm import frames as F                                            # noqa: E402
from swm.locks import single_writer, write_json_guarded                # noqa: E402
from t48_score import effective_dim                                    # noqa: E402

RUNS = ROOT / "runs"


def score_files() -> list[Path]:
    out = []
    for d in (4, 8, 16, 32, 48):
        for s in (0, 1, 2):
            out.append(RUNS / f"t48_d{d}_transformer_seed{s}" / "t48_score.json")
    for s in (0, 1, 2):
        out.append(RUNS / f"t39_d64_transformer_seed{s}" / "t48_score.json")
    return [p for p in out if p.exists()]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)

    n_files = n_blocks = n_skip = 0
    problems: list[str] = []
    for p in score_files():
        rep = json.loads(p.read_text())
        rd = Path(rep["run_dir"])
        d = int(rep["d_embed"])
        changed = False
        for step, blk in rep["steps"].items():
            if blk.get("pca", {}).get("dim_95") is not None and not a.force:
                n_skip += 1
                continue
            src = blk.get("source", f"emb_{int(step):06d}.npy")
            cand = rd / "emb" / src if src.startswith("emb_") else rd / src
            if not cand.exists():
                problems.append(f"{p.parent.name} step {step}: source {cand} missing")
                continue
            # The table must be the one this block was scored on, not merely one with
            # the right name.
            sha = F.sha256_file(cand)
            if blk.get("emb_sha256") and sha != blk["emb_sha256"]:
                problems.append(f"{p.parent.name} step {step}: HASH MISMATCH, refusing")
                continue
            if cand.suffix == ".npy":
                E = np.load(cand).astype(float)
            else:
                import torch
                E = torch.load(cand, map_location="cpu", weights_only=False)[
                    "model"]["embed.weight"].float().numpy().astype(float)
            if E.shape[1] != d:
                problems.append(f"{p.parent.name} step {step}: d={E.shape[1]} != {d}")
                continue
            blk["pca"] = effective_dim(E)
            blk["pca"]["backfilled"] = True
            n_blocks += 1
            changed = True
        if changed:
            with single_writer(p):
                write_json_guarded(p, rep)
            n_files += 1
            print(f"  {p.parent.name}: back-filled")
    print(f"\nfiles rewritten {n_files}, blocks back-filled {n_blocks}, "
          f"already-good skipped {n_skip}, problems {len(problems)}")
    for x in problems[:20]:
        print("   ", x)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
