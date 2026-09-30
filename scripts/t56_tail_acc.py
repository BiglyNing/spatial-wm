#!/usr/bin/env python3
"""
Task 56 Block C -- the two cheap cells §52d left PENDING: the TAIL SLOPE and accuracy.

The tail slope is the number the brief calls missing. Final train losses were already on
disk (L72 0.01342, S72 0.01589); what nobody had computed is whether the curve has
FLATTENED. §46 records tail slopes of -2.4e-5 to -1.8e-4 per 1k steps everywhere and
nothing in this project has ever flattened, so a flat tail would itself be a first.

Slope is fit by OLS on `train_loss` against step over the last `--tail-frac` of the run,
reported per 1,000 steps so it lands in §46's units. It is also fit over the last 10k and
20k steps so the reader can see whether the answer depends on the window.

Accuracy is `triplet_accuracy` on the frozen t28 exams via `task46_b_ablate.score` --
the same scorer §51f used, so the 0.8243 +/- 0.0033 baseline is directly comparable.

    python3 scripts/t56_tail_acc.py
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from swm import frames as F                                          # noqa: E402
from swm.locks import single_writer                                  # noqa: E402
from swm.model import ModelConfig, SetTransformer                    # noqa: E402
from task46_b_ablate import exams, score                             # noqa: E402

RUNS, OUT = ROOT / "runs", ROOT / "runs" / "sep08"
ARMS = ["t50_L72_transformer_seed0", "t50_S72_transformer_seed0"]


def tail_slope(hist, last_steps=None, frac=None):
    st = np.array([h["step"] for h in hist if "train_loss" in h], float)
    ls = np.array([h["train_loss"] for h in hist if "train_loss" in h], float)
    if len(st) < 10:
        return None
    if last_steps is not None:
        m = st >= st.max() - last_steps
    else:
        m = st >= st.max() * (1.0 - frac)
    if m.sum() < 5:
        return None
    A = np.vstack([st[m], np.ones(m.sum())]).T
    coef, *_ = np.linalg.lstsq(A, ls[m], rcond=None)
    pred = A @ coef
    ss = ((ls[m] - ls[m].mean()) ** 2).sum()
    return {"slope_per_1k": float(coef[0] * 1000.0),
            "n_points": int(m.sum()), "from_step": float(st[m].min()),
            "r2": float(1 - ((ls[m] - pred) ** 2).sum() / ss) if ss > 0 else None,
            "loss_at_start": float(ls[m][0]), "loss_at_end": float(ls[m][-1])}


def steps_to(hist, thresh=0.10):
    for h in hist:
        if h.get("train_loss", 1e9) < thresh:
            return int(h["step"])
    return None


def main() -> int:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rows, t0 = {}, time.time()
    for run in ARMS:
        rd = RUNS / run
        hist = json.loads((rd / "history.json").read_text())
        cfg = json.loads((rd / "config.json").read_text())
        ck = rd / "ckpt_final.pt"
        mcfg = ModelConfig(**cfg["model"]); mcfg.embed_init = mcfg.embed_pin = None
        model = SetTransformer(mcfg).to(dev)
        blob = torch.load(ck, map_location=dev, weights_only=False)
        model.load_state_dict(blob["model"]); model.eval()
        ev = exams("t28")
        acc = score(model, ev, cfg["y_mean"], cfg["y_std"], dev)
        final = [h["train_loss"] for h in hist if "train_loss" in h][-1]
        rows[run] = {
            "body": f"{cfg['model']['d_model']}x{cfg['model']['n_layers']}",
            "horizon": cfg["train"]["steps"], "seed": cfg["train"]["seed"],
            "checkpoint_sha256": F.sha256_file(ck)[:16],
            "ckpt_step": int(blob.get("step", -1)),
            "final_train_loss": float(final),
            "steps_to_loss_0.10": steps_to(hist, 0.10),
            "tail_slope_last10k": tail_slope(hist, last_steps=10000),
            "tail_slope_last20k": tail_slope(hist, last_steps=20000),
            "tail_slope_last_third": tail_slope(hist, frac=1/3),
            "accuracy": acc,
            "trained_on": "t28 train centres", "evaluated_on": "t28 frozen exams",
        }
        r = rows[run]
        print(f"\n=== {run} ({r['body']}, {r['horizon']} steps, sha {r['checkpoint_sha256']}) ===")
        print(f"  accuracy  seenwin {acc['seenwin']:.4f}   heldwin {acc['heldwin']:.4f}")
        print(f"  final train loss {r['final_train_loss']:.5f}   "
              f"steps to <0.10: {r['steps_to_loss_0.10']}")
        for k in ("tail_slope_last10k", "tail_slope_last20k", "tail_slope_last_third"):
            s = r[k]
            if s:
                print(f"  {k:22s} {s['slope_per_1k']:+.3e} per 1k  "
                      f"(from step {s['from_step']:.0f}, n={s['n_points']}, R2 {s['r2']:.3f})")
    dest = OUT / "t56_blockC_tail_acc.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with single_writer(dest):
        dest.write_text(json.dumps(
            {"task": "t56_blockC_tail_and_accuracy",
             "reference": {"baseline_accuracy_seen": 0.8243, "sd": 0.0033,
                           "ceiling": 0.9862, "set_blind_gap": 31.4,
                           "t46_tail_slopes_per_1k": [-2.4e-5, -1.8e-4]},
             "arms": rows, "total_seconds": round(time.time() - t0, 1),
             "complete": True}, indent=2, default=float))
    print(f"\nwrote {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
