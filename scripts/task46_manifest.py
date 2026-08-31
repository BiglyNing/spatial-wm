#!/usr/bin/env python3
"""
Task 46 -- write one manifest per run, atomically, from artifacts only.

The Task 45 arms got their manifest from `.scratch/run_t45_arm.sh`, which wrapped the
trainer. Task 46's arms are launched by `.scratch/t46_launch_{sp,nw}.sh`, which call
`train_fresh.py` directly, so the manifest has to be written separately or the standing
rule -- success is read from ONE artifact, never from exit status or log contents -- has
nothing to read. Same schema and same verdict rule as Task 45, plus the Arm 1 pin trace,
so the two tasks' manifests are directly comparable.

    python3 scripts/task46_manifest.py --run t46sp_transformer_seed0 --steps 60000
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"


def build(run: str, want: int, arch: str) -> dict:
    d = RUNS / run
    try:
        hist = json.loads((d / "history.json").read_text())
    except Exception:                                              # noqa: BLE001
        hist = []
    last = int(hist[-1]["step"]) if hist else None
    if last is None and (d / "ckpt_final.pt").exists():
        try:
            import torch
            last = int(torch.load(d / "ckpt_final.pt", map_location="cpu",
                                  weights_only=False)["step"])
        except Exception:                                          # noqa: BLE001
            pass
    stall = float(hist[-1].get("gen_stall_fraction", float("nan"))) if hist else None
    snaps = sorted(p.name for p in (d / "emb").glob("emb_*.npy")) \
        if (d / "emb").is_dir() else []
    cfg = json.loads((d / "config.json").read_text()) if (d / "config.json").exists() \
        else {}
    init = (cfg.get("model") or {}).get("embed_init")
    pin = (cfg.get("model") or {}).get("embed_pin")

    # Arm 1's assertions are part of the verdict, not a side report: a run whose pin
    # leaked is void however cleanly it trained.
    pin_recs = [h for h in hist if "pin_frame_residual" in h]
    pin_max = max((h["pin_frame_residual"] for h in pin_recs), default=None)
    pin_ok = True if pin is None else (pin_max is not None and pin_max < 1e-4)

    m = {"task": "46", "run": run, "arch": arch, "run_dir": str(d),
         "seed": (cfg.get("train") or {}).get("seed"),
         "host": socket.gethostname(),
         "cuda_visible": os.environ.get("CUDA_VISIBLE_DEVICES"),
         "steps_wanted": want, "last_step": last,
         "has_summary": (d / "summary.json").exists(),
         "has_ckpt_final": (d / "ckpt_final.pt").exists(),
         "n_emb_snapshots": len(snaps), "emb_snapshots": snaps,
         "gen_stall_fraction": stall,
         "embed_init": init,
         "embed_init_sha256": (hashlib.sha256(Path(init).read_bytes()).hexdigest()[:16]
                               if init and Path(init).exists() else None),
         "embed_pin": pin,
         "pin_frame_residual_max": pin_max,
         "pin_n_assertions": len(pin_recs),
         "pin_input_weight_mass_final": (pin_recs[-1].get("pin_input_weight_mass")
                                         if pin_recs else None),
         "pin_input_weight_mass_null": (pin_recs[-1].get("pin_input_weight_mass_null")
                                        if pin_recs else None),
         "pin_assertions_pass": pin_ok,
         "pairmlp_hidden": cfg.get("hidden"),
         "pairmlp_matching": cfg.get("matching"),
         "n_params": cfg.get("n_params"),
         "shell_rc_is_not_the_verdict": True,
         "written": time.strftime("%Y-%m-%dT%H:%M:%S")}
    need_snaps = arch != "pairmlp"      # the null has no embedding-snapshot schedule
    m["verdict"] = ("OK" if (m["has_summary"] and m["has_ckpt_final"]
                             and (last or 0) >= want
                             and (len(snaps) > 0 or not need_snaps)
                             and pin_ok) else "FAIL")
    return m


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--steps", type=int, default=60000)
    p.add_argument("--arch", default="transformer")
    a = p.parse_args(argv)

    d = RUNS / a.run
    d.mkdir(parents=True, exist_ok=True)
    m = build(a.run, a.steps, a.arch)
    tmp = d / f"manifest.json.tmp{os.getpid()}"
    tmp.write_text(json.dumps(m, indent=2))
    os.replace(tmp, d / "manifest.json")
    print(f"### MANIFEST {m['verdict']} {d}/manifest.json last_step={m['last_step']} "
          f"snaps={m['n_emb_snapshots']} stall={m['gen_stall_fraction']} "
          f"pin_resid_max={m['pin_frame_residual_max']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
