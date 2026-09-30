#!/usr/bin/env python3
"""
Task 59 -- the §13 gradient assertion for the T3-k pinned arms.

A subspace-pinned arm re-imposes the frozen frame after every optimiser step. If the pin
were applied wrongly the embedding could receive an identically zero gradient and the run
would still produce a full set of checkpoints, a falling loss and a clean exit -- §13's
silent-failure class, and the reason the brief asks for this before any training-derived
number is quoted.

Read from `history.json` (the artifact), never from the console log:
  grad_norm at the FIRST recorded step (100) must be non-zero for every arm
  grad_norm_embed at every diagnostic step must be non-zero for every arm
  train_loss must fall
Also reports checkpoint mtimes against launch time (§45 A7).

    python3 scripts/t59_gradcheck.py
"""
from __future__ import annotations

import json, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
OUT = RUNS / "sep12" / "t59_gradcheck.json"
ARMS = {5: "t59_T3k5_transformer_seed0", 20: "t59_T3k20_transformer_seed0",
        50: "t59_T3k50_transformer_seed0"}


def main() -> int:
    rep, ok = {"task": "t59_gradcheck", "schema": "t59.grad.v1",
               "written": time.strftime("%F %T"), "arms": {}}, True
    for k, run in ARMS.items():
        d = RUNS / run
        h = d / "history.json"
        if not h.exists():
            rep["arms"][f"T3-{k}"] = {"status": "NO HISTORY YET"}
            ok = False
            continue
        H = json.loads(h.read_text())
        first = H[0]
        gn = [r["grad_norm"] for r in H if r.get("grad_norm") is not None]
        ge = [r["grad_norm_embed"] for r in H if r.get("grad_norm_embed") is not None]
        gb = [r["grad_norm_body"] for r in H if r.get("grad_norm_body") is not None]
        loss = [r["train_loss"] for r in H if r.get("train_loss") is not None]
        cks = sorted(d.glob("ckpt_*.pt"))
        a = {
            "run_dir": run, "n_records": len(H),
            "first_step": int(first["step"]),
            "grad_norm_at_first_step": float(first["grad_norm"]),
            "grad_norm_min": float(np.min(gn)), "grad_norm_mean": float(np.mean(gn)),
            "grad_norm_embed_n": len(ge),
            "grad_norm_embed_min": float(np.min(ge)) if ge else None,
            "grad_norm_embed_mean": float(np.mean(ge)) if ge else None,
            "grad_norm_body_min": float(np.min(gb)) if gb else None,
            "train_loss_first": float(loss[0]) if loss else None,
            "train_loss_last": float(loss[-1]) if loss else None,
            "last_step": int(H[-1]["step"]),
            "gen_stall_fraction_last": H[-1].get("gen_stall_fraction"),
            "n_checkpoints": len(cks),
            "newest_ckpt": cks[-1].name if cks else None,
            "newest_ckpt_mtime": (time.strftime("%F %T",
                                  time.localtime(cks[-1].stat().st_mtime))
                                  if cks else None),
        }
        a["PASS_grad_norm_nonzero_at_step_100"] = bool(
            a["first_step"] == 100 and a["grad_norm_at_first_step"] > 0)
        a["PASS_grad_norm_never_zero"] = bool(a["grad_norm_min"] > 0)
        a["PASS_embed_grad_nonzero"] = bool(ge and a["grad_norm_embed_min"] > 0)
        a["PASS_loss_fell"] = bool(loss and loss[-1] < loss[0])
        for key in [x for x in a if x.startswith("PASS_")]:
            ok = ok and a[key]
        rep["arms"][f"T3-{k}"] = a
    rep["ALL_PASS"] = bool(ok)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rep, indent=2, default=float))
    for n, a in rep["arms"].items():
        if "status" in a:
            print(f"{n:6s} {a['status']}")
            continue
        print(f"{n:6s} step{a['first_step']:>4} grad_norm={a['grad_norm_at_first_step']:.4f} "
              f"min={a['grad_norm_min']:.4f}  grad_emb min={a['grad_norm_embed_min']:.5f} "
              f"(n={a['grad_norm_embed_n']})  loss {a['train_loss_first']:.4f}->"
              f"{a['train_loss_last']:.4f}  step {a['last_step']}  "
              f"{'PASS' if all(v for kk,v in a.items() if kk.startswith('PASS_')) else 'FAIL'}")
    print(f"\nALL_PASS = {rep['ALL_PASS']}\nwrote {OUT}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
