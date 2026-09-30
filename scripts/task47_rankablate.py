#!/usr/bin/env python3
"""
Task 47, Q-RANK, part 1 -- decompose Task 46 Arm 1's 0.2109 ablation by rank, on the
EXISTING checkpoints. No new training. This is the cheapest possible answer to "is the
thing the model uses a 3-D coordinate system or a coarse scalar?".

Task 46 pinned  S = X R'  (raw ECEF axes). Task 47's rank ladder is the PCA rotation
(`task47_geom`). The two are one orthogonal change of basis apart INSIDE span(R):
coordinate direction v_j maps to the embedding direction

    q_j = R v_j ,        Q = R V   (64x3, orthonormal, span(Q) == span(R))

because (x R') . (R v_j) = x . v_j. So ablating Q[:, :k] on a Task 46 checkpoint is
exactly "remove what a rank-k arm would have been handed", and at k=3 it must reproduce
Task 46's own full-subspace number bit for bit -- which is asserted, not assumed.

Control at each k: a random k-dim subspace OF THE COMPLEMENT, n_control draws, same
construction as `task46_b_ablate`. The seed-matched baseline runs get the identical
treatment, because "removing these k dimensions costs more than removing k others" is
only a causal statement against an arm where nothing was pinned.

    python3 scripts/task47_rankablate.py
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

RUNS = ROOT / "runs"
OUT = RUNS / "aug31"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arms", nargs="+",
                   default=["subspace_pinned_seed0", "subspace_pinned_seed1",
                            "subspace_pinned_seed2", "baseline_seed0",
                            "baseline_seed1", "baseline_seed2"])
    p.add_argument("--n-control", type=int, default=5)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default=str(OUT / "t47_rank_ablation.json"))
    a = p.parse_args(argv)

    device = a.device if torch.cuda.is_available() else "cpu"
    _idx, _X, _Xp, V, w, R, _km = geometry()
    Q_np = R @ V                                       # 64x3, span(Q) == span(R)
    assert np.abs(Q_np.T @ Q_np - np.eye(3)).max() < 1e-10
    assert np.abs(Q_np @ Q_np.T - R @ R.T).max() < 1e-10, "span(Q) != span(R)"
    Q = torch.as_tensor(Q_np, dtype=torch.float32, device=device)

    results, t0 = {}, time.time()
    for arm in a.arms:
        run, shared_run = ARMS[arm]
        d = RUNS / run
        ck = d / "ckpt_final.pt"
        if not ck.exists():
            print(f"  {arm}: {ck} absent, skipped", flush=True)
            continue
        cfg = json.loads((d / "config.json").read_text())
        mcfg = ModelConfig(**cfg["model"])
        mcfg.embed_init = mcfg.embed_pin = None
        model = SetTransformer(mcfg).to(device)
        model.load_state_dict(torch.load(ck, map_location=device,
                                         weights_only=False)["model"])
        model.eval()
        ev = exams(shared_run)
        y_mean, y_std = cfg["y_mean"], cfg["y_std"]
        E0 = model.embed.weight.detach().clone()
        base = score(model, ev, y_mean, y_std, device)

        row = {"run": run,
               "checkpoint_sha256": F.sha256_file(ck)[:16],
               "baseline_accuracy": base, "by_rank": {}}
        for k in (1, 2, 3):
            Qk = Q[:, :k]
            with torch.no_grad():
                model.embed.weight.copy_(E0 - (E0 @ Qk) @ Qk.T)
            abl = score(model, ev, y_mean, y_std, device)
            ctrl = []
            for j in range(a.n_control):
                g = np.random.default_rng(9000 + j).normal(size=(64, 3))[:, :k]
                C = torch.as_tensor(g, dtype=torch.float32, device=device)
                C = C - Q @ (Q.T @ C)          # into the complement of span(R)
                C, _ = torch.linalg.qr(C)
                with torch.no_grad():
                    model.embed.weight.copy_(E0 - (E0 @ C) @ C.T)
                ctrl.append(score(model, ev, y_mean, y_std, device))
            row["by_rank"][k] = {
                "ablated": abl,
                "pinned_drop": {n: base[n] - abl[n] for n in base},
                "control_drop_mean": {n: float(np.mean([base[n] - c[n] for c in ctrl]))
                                      for n in base},
                "control_drop_sd": {n: float(np.std([base[n] - c[n] for c in ctrl]))
                                    for n in base},
                "energy_in_Qk": float(((E0 @ Qk) ** 2).sum() / (E0 ** 2).sum()),
            }
            s = row["by_rank"][k]
            print(f"  {arm:24s} k={k}  drop {s['pinned_drop']['seenwin']:+.4f}  "
                  f"ctrl {s['control_drop_mean']['seenwin']:+.4f}"
                  f"+/-{s['control_drop_sd']['seenwin']:.4f}  "
                  f"energy {s['energy_in_Qk']:.4f}", flush=True)
        with torch.no_grad():
            model.embed.weight.copy_(E0)
        f1 = row["by_rank"][1]["pinned_drop"]["seenwin"]
        f3 = row["by_rank"][3]["pinned_drop"]["seenwin"]
        row["frac_recovered_rank1"] = (f1 / f3) if f3 else float("nan")
        row["frac_recovered_rank2"] = (
            row["by_rank"][2]["pinned_drop"]["seenwin"] / f3) if f3 else float("nan")
        results[arm] = row

    OUT.mkdir(parents=True, exist_ok=True)
    dest = Path(a.out)
    with single_writer(dest):
        dest.write_text(json.dumps(
            {"task": "t47_rank_decomposition", "R_seed": 12345,
             "pca_var_frac": (w / w.sum()).tolist(),
             "note": "Q = R V; ablating Q[:,:k] removes what a rank-k arm is handed.",
             "arms": results, "total_seconds": round(time.time() - t0, 1),
             "complete": True}, indent=2, default=float))
    print(f"\nwrote {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
