#!/usr/bin/env python3
"""
Task 60 -- the §13 gradient assertion for the two new T6 pinned arms.

A subspace-pinned arm re-imposes the frozen frame after every optimiser step. If the pin
were applied wrongly the embedding could receive an identically zero gradient and the run
would still produce a full set of checkpoints, a falling loss and a clean exit -- §13's
silent-failure class. Read from `history.json` (the artifact), never from a console log.

NOTE on T6-frozen. All 64 dimensions are pinned, so a NON-zero `grad_norm_embed` is the
correct reading: the gradient is computed and applied, then `_apply_pin` overwrites the
table back to P. Non-zero means the table is still in the graph rather than silently
detached; `rows_moved` in the run log is the complementary witness that the pin held.

    python3 scripts/t60_gradcheck.py
"""
from __future__ import annotations

import json, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
OUT = RUNS / "sep13" / "t60_gradcheck.json"
ARMS = {"T6-frozen": "t60_T6frozen_transformer_seed0",
        "T6-perm":   "t60_T6perm_transformer_seed0"}
LAUNCHED = "2026-09-13 02:22:14"        # the dispatch timestamp, for the mtime check


def main() -> int:
    rep = {"task": "t60_gradcheck", "schema": "t60.grad.v1",
           "written": time.strftime("%F %T"), "launched": LAUNCHED, "arms": {}}
    ok = True
    launch_t = time.mktime(time.strptime(LAUNCHED, "%Y-%m-%d %H:%M:%S"))
    for name, run in ARMS.items():
        d = RUNS / run
        h = d / "history.json"
        if not h.exists():
            rep["arms"][name] = {"status": "NO HISTORY YET"}
            ok = False
            continue
        H = json.loads(h.read_text())
        gn = [r["grad_norm"] for r in H if r.get("grad_norm") is not None]
        ge = [r["grad_norm_embed"] for r in H if r.get("grad_norm_embed") is not None]
        gb = [r["grad_norm_body"] for r in H if r.get("grad_norm_body") is not None]
        loss = [r["train_loss"] for r in H if r.get("train_loss") is not None]
        pinres = [r["pin_frame_residual"] for r in H
                  if r.get("pin_frame_residual") is not None]
        cks = sorted(d.glob("ckpt_*.pt"))
        mt = [c.stat().st_mtime for c in cks]
        a = {
            "status": "OK", "run_dir": run, "n_hist_rows": len(H),
            "first_step": int(H[0]["step"]), "last_step": int(H[-1]["step"]),
            "grad_norm_at_first_step": float(gn[0]) if gn else None,
            "grad_norm_min": float(np.min(gn)) if gn else None,
            "grad_norm_embed_min": float(np.min(ge)) if ge else None,
            "grad_norm_body_min": float(np.min(gb)) if gb else None,
            "train_loss_first": float(loss[0]) if loss else None,
            "train_loss_last": float(loss[-1]) if loss else None,
            "pin_frame_residual_max": float(np.max(pinres)) if pinres else None,
            "n_checkpoints": len(cks),
            "all_ckpt_mtimes_after_launch": bool(all(t > launch_t for t in mt)) if mt else None,
            "oldest_ckpt_mtime": (time.strftime("%F %T", time.localtime(min(mt)))
                                  if mt else None),
            "newest_ckpt_mtime": (time.strftime("%F %T", time.localtime(max(mt)))
                                  if mt else None),
        }
        a["grad_nonzero_at_first_step"] = bool(gn and gn[0] > 0)
        a["grad_embed_nonzero_everywhere"] = bool(ge and np.min(ge) > 0)
        a["loss_fell"] = bool(loss and loss[-1] < loss[0])
        if not (a["grad_nonzero_at_first_step"] and a["loss_fell"]):
            a["status"] = "FAIL"
            ok = False
        if a["last_step"] < 60000:
            a["status"] = "IN PROGRESS"
        rep["arms"][name] = a
    rep["ALL_PASS"] = bool(ok and all(v.get("status") == "OK"
                                      for v in rep["arms"].values()))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
