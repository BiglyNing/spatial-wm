#!/usr/bin/env python3
"""
Task 47, Q-RANK part 3 -- ablate each pinned direction ON ITS OWN.

43c ablated NESTED prefixes (q1, then q1q2, then q1q2q3), because that is what the rank
ladder hands a model. But a nested prefix confounds two things: "the model relies on this
direction" and "this direction happens to be first in a PCA ordering, so it carries the
most spatial variance". PC1 carries 57.8% of the variance of X; a distance exam will
suffer most from losing it whether or not the model treats it specially.

43d (weight mass) already shows the confound is real: `proj.weight` puts 11.1% / 14.2% /
16.8% of its squared mass on q1 / q2 / q3 -- spread nearly evenly, with the LEAST on the
direction the nested ablation credits with 80% of the effect.

So this ablates q1 alone, q2 alone, q3 alone -- same table, same exam, same controls, one
direction at a time. Against the nested series it separates "one scalar does the work"
from "one scalar carries the most variance".

    python3 scripts/task47_singleablate.py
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
from task46_b_ablate import ARMS, exams, score                       # noqa: E402
from task47_geom import geometry                                     # noqa: E402

RUNS, OUT = ROOT / "runs", ROOT / "runs" / "aug31"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arms", nargs="+",
                   default=["subspace_pinned_seed0", "subspace_pinned_seed1",
                            "subspace_pinned_seed2", "baseline_seed0",
                            "baseline_seed1", "baseline_seed2"])
    p.add_argument("--n-control", type=int, default=5)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default=str(OUT / "t47_single_ablation.json"))
    a = p.parse_args(argv)

    device = a.device if torch.cuda.is_available() else "cpu"
    _i, _X, _Xp, V, w, R, _k = geometry()
    Q = torch.as_tensor(R @ V, dtype=torch.float32, device=device)

    # one shared control distribution: random SINGLE directions in the complement of R
    results, t0 = {}, time.time()
    for arm in a.arms:
        run, shared_run = ARMS[arm]
        ck = RUNS / run / "ckpt_final.pt"
        if not ck.exists():
            print(f"  {arm}: absent, skipped", flush=True)
            continue
        cfg = json.loads((RUNS / run / "config.json").read_text())
        mcfg = ModelConfig(**cfg["model"]); mcfg.embed_init = mcfg.embed_pin = None
        model = SetTransformer(mcfg).to(device)
        model.load_state_dict(torch.load(ck, map_location=device,
                                         weights_only=False)["model"])
        model.eval()
        ev = exams(shared_run)
        y_mean, y_std = cfg["y_mean"], cfg["y_std"]
        E0 = model.embed.weight.detach().clone()
        base = score(model, ev, y_mean, y_std, device)
        row = {"run": run, "checkpoint_sha256": F.sha256_file(ck)[:16],
               "baseline_accuracy": base, "single": {}}

        for j in range(3):
            q = Q[:, j:j + 1]
            with torch.no_grad():
                model.embed.weight.copy_(E0 - (E0 @ q) @ q.T)
            s = score(model, ev, y_mean, y_std, device)
            row["single"][f"q{j+1}"] = {
                "ablated": s, "drop": {n: base[n] - s[n] for n in base},
                "table_energy": float(((E0 @ q) ** 2).sum() / (E0 ** 2).sum())}

        ctrl = []
        for jj in range(a.n_control):
            g = np.random.default_rng(9000 + jj).normal(size=(E0.shape[1], 1))
            C = torch.as_tensor(g, dtype=torch.float32, device=device)
            C = C - Q @ (Q.T @ C)
            C, _ = torch.linalg.qr(C)
            with torch.no_grad():
                model.embed.weight.copy_(E0 - (E0 @ C) @ C.T)
            ctrl.append(score(model, ev, y_mean, y_std, device))
        row["control_drop_mean"] = {n: float(np.mean([base[n] - c[n] for c in ctrl]))
                                    for n in base}
        row["control_drop_sd"] = {n: float(np.std([base[n] - c[n] for c in ctrl]))
                                  for n in base}
        with torch.no_grad():
            model.embed.weight.copy_(E0)
        results[arm] = row
        print(f"  {arm:24s} base {base['seenwin']:.4f} | "
              + "  ".join(f"q{j+1} {row['single'][f'q{j+1}']['drop']['seenwin']:+.4f}"
                          for j in range(3))
              + f"  | ctrl {row['control_drop_mean']['seenwin']:+.4f}", flush=True)

    dest = Path(a.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with single_writer(dest):
        dest.write_text(json.dumps(
            {"task": "t47_single_direction_ablation",
             "note": "q1/q2/q3 = east-west, Eurasia-Americas, latitude (43a). "
                     "Control is a random SINGLE direction in the complement of span(R).",
             "pca_var_frac": (w / w.sum()).tolist(), "arms": results,
             "total_seconds": round(time.time() - t0, 1), "complete": True},
            indent=2, default=float))
    print(f"\nwrote {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
