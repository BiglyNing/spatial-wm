#!/usr/bin/env python3
"""
Task 48 run manifest -- the ONLY success artifact.

§7: "Success from artifacts only; one manifest per run, written atomically at end;
verifier reads nothing else." §44b is why: a completed `EXIT=0` line in a shared log file
was written by a DIFFERENT host's run of the same arm, and that is what let a hung
trainer look finished for six days. A log line is not evidence. This manifest is.

Every checkpoint is hashed here, at write time, and the hash is what downstream scoring
must check against. §41e (A7) found a §33 cell computed from a checkpoint that had been
destroyed by a relaunch -- the artifact predated the checkpoint by 2 h 35 m 55 s and 280
of 1,659 leaves differed by up to 1,235. Hashing at load and recording it here is how
that is caught by construction rather than by an audit two weeks later.

    python3 scripts/t48_manifest.py --run-dir runs/t48_d16_transformer_seed0 \
        --host gpusrv14 --exit-code 0
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from swm import frames as F                                            # noqa: E402
from swm.locks import single_writer, write_json_guarded                # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--host", default=socket.gethostname())
    ap.add_argument("--exit-code", type=int, required=True)
    ap.add_argument("--device", default=os.environ.get("CUDA_VISIBLE_DEVICES"))
    ap.add_argument("--d-embed", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--started", default=None)
    a = ap.parse_args(argv)

    rd = Path(a.run_dir)
    if not rd.exists():
        print(f"manifest: {rd} does not exist", file=sys.stderr)
        return 2

    cfg_p, hist_p = rd / "config.json", rd / "history.json"
    cfg = json.loads(cfg_p.read_text()) if cfg_p.exists() else None
    hist = json.loads(hist_p.read_text()) if hist_p.exists() else []

    # Every checkpoint and every embedding snapshot, hashed.
    ckpts = {}
    for p in sorted(rd.glob("ckpt_*.pt")):
        ckpts[p.name] = {"sha256": F.sha256_file(p), "bytes": p.stat().st_size,
                         "mtime": p.stat().st_mtime}
    snaps = {}
    for p in sorted((rd / "emb").glob("emb_*.npy")) if (rd / "emb").exists() else []:
        snaps[p.name] = {"sha256": F.sha256_file(p), "bytes": p.stat().st_size}

    last = hist[-1] if hist else {}
    stalls = [h["gen_stall_fraction"] for h in hist if "gen_stall_fraction" in h]
    losses = [(h["step"], h["train_loss"]) for h in hist if "train_loss" in h]
    # §4: steps to loss < 0.10, for the reference table
    s_to_010 = next((s for s, l in losses if l < 0.10), None)

    # Deliberately explicit: every clause must hold. An `EXIT=0` alone is NOT completion
    # (§44b) -- the final checkpoint must exist and the step counter must have reached
    # the configured target on this host's own history.
    steps_target = int(cfg["train"]["steps"]) if cfg else None
    complete = bool(
        a.exit_code == 0
        and cfg is not None
        and (rd / "ckpt_final.pt").exists()
        and hist
        and steps_target is not None
        and int(last.get("step", 0)) >= steps_target
    )

    man = {
        "task": 48,
        "schema": "t48.manifest.v1",
        "run_dir": str(rd),
        "d_embed": a.d_embed,
        "seed": a.seed,
        "host": a.host,
        "cuda_visible_devices": a.device,
        "exit_code": a.exit_code,
        # THE field a verifier reads. Nothing else counts as success.
        "complete": bool(complete),
        "started": a.started,
        "written": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "steps_done": int(last.get("step", 0)),
        "steps_target": steps_target,
        "final_train_loss": last.get("train_loss"),
        "steps_to_loss_0.10": s_to_010,
        "stall": {"final": stalls[-1] if stalls else None,
                  "max": max(stalls) if stalls else None,
                  # §3: >10% voids efficiency claims for this run, not its registration
                  "voids_efficiency_claims": bool(stalls and max(stalls) > 0.10)},
        "elapsed_s": last.get("elapsed_s"),
        "config_sha256": F.sha256_file(cfg_p) if cfg_p.exists() else None,
        "checkpoints": ckpts,
        "emb_snapshots": snaps,
        "n_checkpoints": len(ckpts),
        "n_emb_snapshots": len(snaps),
    }

    out = rd / "manifest.json"
    with single_writer(out):
        write_json_guarded(out, man)          # atomic: temp file + rename
    print(f"manifest: {out}  complete={man['complete']}  steps={man['steps_done']}"
          f"/{man['steps_target']}  stall_max={man['stall']['max']}  "
          f"ckpts={len(ckpts)}  snaps={len(snaps)}")
    return 0 if man["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
