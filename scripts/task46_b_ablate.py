#!/usr/bin/env python3
"""
Task 46 Arm 1 -- the usage ablation.

High registration on a table proves nothing about whether the body reads it. This zeroes
the pinned component of the embedding table at 60k and re-scores the frozen exam:

    E_ablated = E - (E R) Rᵀ          # the 3 pinned dimensions removed
    E_control = E - (E Q) Qᵀ          # a random 3-dim subspace of the COMPLEMENT removed

The control is what makes the first number readable. Removing any 3 of 64 dimensions
costs something; the question is whether removing *these* three costs more. Several
random complement subspaces are drawn and the spread is reported, so the comparison is
against a distribution rather than one draw.

The same two numbers are computed for `baseline` and `prior_injected`, projecting onto
the same R, so the comparison is like-for-like across arms -- in those arms nothing was
pinned, so R's subspace is simply wherever their table happens to sit relative to the
Stage 0 basis.

Accuracy is the adversarial triplet accuracy on the frozen exams, labelled
(trained-on = that arm's own corpus, evaluated-on = the named frozen exam).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from swm import frames as F                                          # noqa: E402
from swm.dataset import load_corpus                                  # noqa: E402
from swm.evaluate import TripletSet, build_triplets, triplet_accuracy  # noqa: E402
from swm.locks import single_writer                                  # noqa: E402
from swm.model import ModelConfig, SetTransformer                    # noqa: E402
from swm.train import predict_corpus                                 # noqa: E402

RUNS, CACHE = ROOT / "runs", ROOT / "data" / "cache"
EXAMPLES = ROOT / "data" / "examples"
OUT = ROOT / "runs" / "aug30"
R_SEED = 12345

ARMS = {
    "subspace_pinned_seed0": ("t46sp_transformer_seed0", "t46sp"),
    "subspace_pinned_seed1": ("t46sp_transformer_seed1", "t46sp"),
    "subspace_pinned_seed2": ("t46sp_transformer_seed2", "t46sp"),
    # The Task 45 / t39 arms were trained with `--shared-run t28`, so their frozen
    # exams live under t28. The Task 46 arms drew their own -- and those turn out to be
    # the SAME exam: identical city_ids / n / source_pos / valid, and log_dist and gc_km
    # bit-identical on every position where `valid` is true. The .npz hashes differ only
    # in masked padding and an all-False `held_b` column, so the two are interchangeable
    # and accuracies are comparable across arms. Checked, not assumed.
    "prior_injected_seed0":  ("t45pi_transformer_seed0", "t28"),
    "prior_injected_seed1":  ("t45pi_transformer_seed1", "t28"),
    "prior_injected_seed2":  ("t45pi_transformer_seed2", "t28"),
    "baseline_seed0":        ("t39_d64_transformer_seed0", "t28"),
    "baseline_seed1":        ("t39_d64_transformer_seed1", "t28"),
    "baseline_seed2":        ("t39_d64_transformer_seed2", "t28"),
}


def exams(shared_run: str, names=("seenwin", "heldwin")):
    out = {}
    shared = RUNS / f"{shared_run}_shared"
    for n in names:
        ex = EXAMPLES / f"{shared_run}_{n}"
        if not ex.exists():
            continue
        corpus = load_corpus(ex)
        tp = shared / f"triplets_{n}.npz"
        if tp.exists():
            ts = TripletSet.load(tp)
        else:
            ts = build_triplets(corpus, np.arange(corpus.n_examples),
                                min_margin=0.10, per_example=40, seed=7,
                                position_mask=None)
        out[n] = (corpus, ts)
    return out


def score(model, ev, y_mean, y_std, device):
    return {n: float(triplet_accuracy(
        predict_corpus(model, c, y_mean, y_std, device), ts, ts.adversarial))
        for n, (c, ts) in ev.items()}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arms", nargs="+", default=list(ARMS))
    p.add_argument("--n-control", type=int, default=5)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default=str(OUT / "t46_b_ablation.json"))
    a = p.parse_args(argv)

    device = a.device if torch.cuda.is_available() else "cpu"
    R = torch.as_tensor(F.random_R(64, 3, R_SEED), dtype=torch.float32, device=device)
    results, t_all = {}, time.time()

    for arm in a.arms:
        run, shared_run = ARMS[arm]
        d = RUNS / run
        ck = d / "ckpt_final.pt"
        if not ck.exists():
            print(f"  {arm}: {ck} absent, skipped", flush=True)
            continue
        cfg = json.loads((d / "config.json").read_text())
        mcfg = ModelConfig(**{k: v for k, v in cfg["model"].items()})
        # the pin/init paths are irrelevant once weights are loaded, and pointing at
        # them here would re-read files for nothing
        mcfg.embed_init = None
        mcfg.embed_pin = None
        model = SetTransformer(mcfg).to(device)
        state = torch.load(ck, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        model.eval()
        y_mean, y_std = cfg["y_mean"], cfg["y_std"]
        ev = exams(shared_run)
        if not ev:
            print(f"  {arm}: no exams found, skipped", flush=True)
            continue

        E0 = model.embed.weight.detach().clone()
        base = score(model, ev, y_mean, y_std, device)

        with torch.no_grad():
            model.embed.weight.copy_(E0 - (E0 @ R) @ R.T)
        pinned = score(model, ev, y_mean, y_std, device)

        ctrl = []
        for j in range(a.n_control):
            # a random 3-dim subspace OF THE COMPLEMENT: draw in R^64, project off R,
            # re-orthonormalise. Drawing in R^64 without that step would overlap the
            # pinned subspace and blunt the control.
            g = np.random.default_rng(9000 + j).normal(size=(64, 3))
            Q = torch.as_tensor(g, dtype=torch.float32, device=device)
            Q = Q - R @ (R.T @ Q)
            Q, _ = torch.linalg.qr(Q)
            with torch.no_grad():
                model.embed.weight.copy_(E0 - (E0 @ Q) @ Q.T)
            ctrl.append(score(model, ev, y_mean, y_std, device))

        with torch.no_grad():
            model.embed.weight.copy_(E0)

        row = {"run": run, "checkpoint": f"{run}/ckpt_final.pt"
                                         f"#sha256={F.sha256_file(ck)[:16]}",
               "baseline_accuracy": base, "pinned_ablated": pinned,
               "control_ablated": ctrl,
               "pinned_drop": {k: base[k] - pinned[k] for k in base},
               "control_drop_mean": {k: float(np.mean([c[k] for c in ctrl]))
                                     for k in base},
               "control_drop_sd": {k: float(np.std([c[k] for c in ctrl]))
                                   for k in base},
               "energy_in_R": float(((E0 @ R) ** 2).sum() / (E0 ** 2).sum()),
               "n_control": a.n_control}
        for k in base:
            row["control_drop_mean"][k] = base[k] - row["control_drop_mean"][k]
        results[arm] = row
        print(f"  {arm:24s} base {base.get('seenwin', float('nan')):.4f}  "
              f"pinned-ablated {pinned.get('seenwin', float('nan')):.4f} "
              f"(drop {row['pinned_drop'].get('seenwin', float('nan')):+.4f})  "
              f"control drop {row['control_drop_mean'].get('seenwin', float('nan')):+.4f}"
              f" +/- {row['control_drop_sd'].get('seenwin', float('nan')):.4f}  "
              f"energy_in_R {row['energy_in_R']:.4f}", flush=True)

    dest = Path(a.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with single_writer(dest):
        dest.write_text(json.dumps(
            {"task": "t46_arm1_usage_ablation", "R_seed": R_SEED,
             "arms": results, "total_seconds": round(time.time() - t_all, 1),
             "complete": True}, indent=2, default=float))
    print(f"\nwrote {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
