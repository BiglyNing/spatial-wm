#!/usr/bin/env python3
"""
Task 47, Q-RANK part 2 -- decompose the first-layer input weight mass BY DIRECTION.

§42 reported 42.1% of `proj.weight`'s squared mass on the 3-dim pinned subspace against a
4.69% null. That is a statement about a subspace. Q-RANK is a statement about directions
inside it, and the ablation (43c) says one of them does 80% of the work. This asks the
weights the same question, with no exam and no forward pass:

    mass_j     = ||W_proj q_j||^2 / ||W_proj||^2          per direction, q_j = R v_j
    mass_{<=k} = ||W_proj Q_k||^2 / ||W_proj||^2          cumulative, Q_k = Q[:, :k]

against the null k/d_embed. Behaviour and weights are different evidence: a direction can
carry weight and not matter, or matter through a small weight. Reporting both is what
makes "the model reads one scalar" checkable rather than inferred from one instrument.

Also reports the same decomposition of the TABLE's own energy, so "the model wrote a lot
into this direction" and "the model reads a lot from this direction" stay separate claims.

    python3 scripts/task47_weightmass.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from swm import frames as F                                          # noqa: E402
from swm.locks import single_writer                                  # noqa: E402
from swm.model import ModelConfig, SetTransformer                    # noqa: E402
from task47_geom import geometry                                     # noqa: E402

RUNS, OUT = ROOT / "runs", ROOT / "runs" / "aug31"

DEFAULT = ["t46sp_transformer_seed0", "t46sp_transformer_seed1",
           "t46sp_transformer_seed2", "t39_d64_transformer_seed0",
           "t39_d64_transformer_seed1", "t39_d64_transformer_seed2",
           "t45pi_transformer_seed0"]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", default=DEFAULT)
    p.add_argument("--out", default=str(OUT / "t47_weight_mass.json"))
    a = p.parse_args(argv)

    _i, _X, _Xp, V, w, R, _k = geometry()
    Q = R @ V                                        # 64x3, span(Q) == span(R)
    assert np.abs(Q.T @ Q - np.eye(3)).max() < 1e-10

    res = {}
    for run in a.runs:
        d = RUNS / run
        ck = d / "ckpt_final.pt"
        if not ck.exists():
            print(f"  {run}: no final checkpoint, skipped", flush=True)
            continue
        cfg = json.loads((d / "config.json").read_text())
        if cfg["model"]["d_embed"] != 64:
            print(f"  {run}: d_embed={cfg['model']['d_embed']}, not conformable with "
                  f"the 64x3 basis, skipped", flush=True)
            continue
        state = torch.load(ck, map_location="cpu", weights_only=False)["model"]
        W = state["proj.weight"].numpy().astype(np.float64)      # [d_model, d_embed]
        E = state["embed.weight"].numpy().astype(np.float64)     # [V, d_embed]
        tot_w, tot_e = float((W ** 2).sum()), float((E ** 2).sum())

        row = {"run": run, "checkpoint_sha256": F.sha256_file(ck)[:16],
               "d_embed": 64, "per_direction": {}, "cumulative": {}}
        for j in range(3):
            q = Q[:, j:j + 1]
            row["per_direction"][f"q{j+1}"] = {
                "weight_mass": float(((W @ q) ** 2).sum() / tot_w),
                "table_energy": float(((E @ q) ** 2).sum() / tot_e),
                "null": 1 / 64}
        for k in (1, 2, 3):
            Qk = Q[:, :k]
            row["cumulative"][k] = {
                "weight_mass": float(((W @ Qk) ** 2).sum() / tot_w),
                "table_energy": float(((E @ Qk) ** 2).sum() / tot_e),
                "null": k / 64}
        res[run] = row
        pd = row["per_direction"]
        print(f"  {run:28s} weight mass  q1 {pd['q1']['weight_mass']:.4f}  "
              f"q2 {pd['q2']['weight_mass']:.4f}  q3 {pd['q3']['weight_mass']:.4f}  "
              f"| span3 {row['cumulative'][3]['weight_mass']:.4f} "
              f"(null {3/64:.4f})", flush=True)

    dest = Path(a.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with single_writer(dest):
        dest.write_text(json.dumps(
            {"task": "t47_weight_mass_by_direction",
             "note": "q_j = R v_j; q1/q2/q3 are the east-west, Eurasia-Americas and "
                     "latitude directions of 43a. null is 1/64 per direction.",
             "pca_var_frac": (w / w.sum()).tolist(),
             "runs": res, "complete": True}, indent=2, default=float))
    print(f"\nwrote {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
