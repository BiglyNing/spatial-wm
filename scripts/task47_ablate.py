#!/usr/bin/env python3
"""
Task 47 -- the usage ablation, per cell, against each cell's OWN pinned basis.

`task46_b_ablate` hard-codes the 64x3 Stage 0 draw, which is the right basis for exactly
one of this sweep's cells. A rank-1 arm pinned one column of R; a d_embed=11 arm pinned a
3-dim subspace of R^11 that is not conformable with a 64x3 matrix at all. So each run is
ablated against the R_r stored in its own pin file, and the SEED-MATCHED BASELINE is
projected onto that same R_r -- which is what licenses the causal reading, because in the
baseline nothing was pinned and R_r is simply wherever its table happens to sit.

A baseline at d_embed 64 cannot be projected onto an 11-dim basis, so the capacity cells
(C1, C2) take the width-matched capacity control C3 as their comparison arm where one
exists, and otherwise report the control-subspace spread alone. Which comparison was used
is recorded per row rather than left to the reader.

    python3 scripts/task47_ablate.py --cells a1 b1 --seeds 0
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
from swm.locks import single_writer                                  # noqa: E402
from swm.model import ModelConfig, SetTransformer                    # noqa: E402
from task46_b_ablate import exams, score                             # noqa: E402

RUNS, OUT = ROOT / "runs", ROOT / "runs" / "aug31"

# cell -> (rank, f, d_embed). Mirrors the grid in the task brief; C3 has no pinned frame.
CELLS = {"a1": (1, "0.90", 64), "a2": (2, "0.90", 64),
         "b1": (3, "0.30", 64), "b2": (3, "0.60", 64),
         "c1": (3, "0.90", 11), "c2": (3, "0.90", 24), "c3": (0, None, 8)}


def ablate(model, ev, y_mean, y_std, device, E0, R, n_control, seed_off=9000):
    """(pinned-ablated scores, [control scores]) for one table and one basis."""
    k = R.shape[1]
    with torch.no_grad():
        model.embed.weight.copy_(E0 - (E0 @ R) @ R.T)
    pinned = score(model, ev, y_mean, y_std, device)
    ctrl = []
    for j in range(n_control):
        g = np.random.default_rng(seed_off + j).normal(size=(E0.shape[1], k))
        C = torch.as_tensor(g, dtype=torch.float32, device=device)
        C = C - R @ (R.T @ C)                    # into the complement of span(R)
        C, _ = torch.linalg.qr(C)
        with torch.no_grad():
            model.embed.weight.copy_(E0 - (E0 @ C) @ C.T)
        ctrl.append(score(model, ev, y_mean, y_std, device))
    with torch.no_grad():
        model.embed.weight.copy_(E0)
    return pinned, ctrl


def load(run, device):
    d = RUNS / run
    ck = d / "ckpt_final.pt"
    cfg = json.loads((d / "config.json").read_text())
    mcfg = ModelConfig(**cfg["model"])
    mcfg.embed_init = mcfg.embed_pin = None
    m = SetTransformer(mcfg).to(device)
    m.load_state_dict(torch.load(ck, map_location=device, weights_only=False)["model"])
    m.eval()
    return m, cfg, F.sha256_file(ck)[:16]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cells", nargs="+", default=list(CELLS))
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--n-control", type=int, default=5)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default=str(OUT / "t47_ablation.json"))
    a = p.parse_args(argv)

    device = a.device if torch.cuda.is_available() else "cpu"
    results, t0 = {}, time.time()
    for cell in a.cells:
        rank, f, de = CELLS[cell]
        for s in a.seeds:
            run = f"t47{cell}_transformer_seed{s}"
            if not (RUNS / run / "ckpt_final.pt").exists():
                print(f"  {run}: no final checkpoint, skipped", flush=True)
                continue
            if rank == 0:
                print(f"  {run}: capacity control, no pinned subspace to ablate",
                      flush=True)
                continue
            pin = RUNS / "aug31" / "t47_pin" / f"pin_r{rank}_f{f}_d{de}_seed{s}.npz"
            R = torch.as_tensor(np.load(pin)["R"], dtype=torch.float32, device=device)
            model, cfg, cksha = load(run, device)
            ev = exams("t46sp")
            y_mean, y_std = cfg["y_mean"], cfg["y_std"]
            E0 = model.embed.weight.detach().clone()
            base = score(model, ev, y_mean, y_std, device)
            pin_s, ctrl = ablate(model, ev, y_mean, y_std, device, E0, R, a.n_control)

            row = {"cell": cell, "run": run, "seed": s, "rank": rank, "f_init": f,
                   "d_embed": de, "d_free": de - rank,
                   "checkpoint_sha256": cksha, "pin": str(pin),
                   "pin_sha256": F.sha256_file(pin)[:16],
                   "baseline_accuracy": base, "pinned_ablated": pin_s,
                   "pinned_drop": {n: base[n] - pin_s[n] for n in base},
                   "control_drop_mean": {n: float(np.mean([base[n] - c[n] for c in ctrl]))
                                         for n in base},
                   "control_drop_sd": {n: float(np.std([base[n] - c[n] for c in ctrl]))
                                       for n in base},
                   "energy_in_R": float(((E0 @ R) ** 2).sum() / (E0 ** 2).sum()),
                   "n_control": a.n_control}

            # the like-for-like contrast: same R_r, on an arm where nothing was pinned.
            ref = (f"t39_d64_transformer_seed{s}" if de == 64
                   else f"t47c3_transformer_seed{s}")
            row["contrast_arm"] = ref
            if de == 64 and (RUNS / ref / "ckpt_final.pt").exists():
                bm, bcfg, bsha = load(ref, device)
                bev = exams("t28")
                B0 = bm.embed.weight.detach().clone()
                bb = score(bm, bev, bcfg["y_mean"], bcfg["y_std"], device)
                bp, bc = ablate(bm, bev, bcfg["y_mean"], bcfg["y_std"], device, B0, R,
                                a.n_control)
                row["contrast"] = {
                    "run": ref, "checkpoint_sha256": bsha, "baseline_accuracy": bb,
                    "pinned_drop": {n: bb[n] - bp[n] for n in bb},
                    "control_drop_mean": {
                        n: float(np.mean([bb[n] - c[n] for c in bc])) for n in bb}}
            else:
                row["contrast"] = None
                row["contrast_note"] = (
                    "no width-matched unpinned arm on disk; R_r is not conformable with "
                    "the d_embed=64 baseline, so only the control spread is available")

            r = row["pinned_drop"]["seenwin"] / row["control_drop_mean"]["seenwin"] \
                if row["control_drop_mean"]["seenwin"] else float("nan")
            print(f"  {run:30s} base {base['seenwin']:.4f}  drop "
                  f"{row['pinned_drop']['seenwin']:+.4f}  ctrl "
                  f"{row['control_drop_mean']['seenwin']:+.4f}  ratio {r:.1f}x  "
                  f"energy_in_R {row['energy_in_R']:.4f}", flush=True)
            results[run] = row

    dest = Path(a.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with single_writer(dest):
        dest.write_text(json.dumps({"task": "t47_usage_ablation", "arms": results,
                                    "total_seconds": round(time.time() - t0, 1),
                                    "complete": True}, indent=2, default=float))
    print(f"\nwrote {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
