#!/usr/bin/env python3
"""
Task 56 Block C prep -- stage each 72k arm's FINAL table as `emb/emb_072000.npy`.

`t50_score.py` reads `emb/emb_{step}.npy` and falls back to `ckpt_{step}.pt`. L72/S72
inherited t50_run.sh's snapshot list, which stops at 60,000, and `ckpt_every`=5,000 gives
`ckpt_070000.pt` but never `ckpt_072000.pt`. So the FINAL, fully-annealed point -- the one
the behavioural set must be read at -- is unreachable by the standard instrument.

This stages it from `ckpt_final.pt`, asserting the checkpoint's recorded step really is
the horizon before writing, and hashing the source (§45 A7: a cell was once computed from
a checkpoint destroyed by a relaunch). Staging rather than re-implementing keeps every
number coming out of `t48_score.score_table_at`, unchanged.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from swm import frames as F                                            # noqa: E402
from swm.locks import single_writer                                    # noqa: E402


def main() -> int:
    rows = []
    for run in sys.argv[1:]:
        rd = ROOT / "runs" / run
        ck = rd / "ckpt_final.pt"
        if not ck.exists():
            print(f"  {run}: no ckpt_final.pt, skipped"); continue
        cfg = json.loads((rd / "config.json").read_text())
        horizon = int(cfg["train"]["steps"])
        blob = torch.load(ck, map_location="cpu", weights_only=False)
        step = int(blob.get("step", -1))
        if step != horizon:
            print(f"  {run}: ckpt_final step {step} != horizon {horizon}; NOT staged")
            continue
        E = blob["model"]["embed.weight"].float().numpy()
        dest = rd / "emb" / f"emb_{horizon:06d}.npy"
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            print(f"  {run}: {dest.name} already present, left alone")
        else:
            with single_writer(dest):
                np.save(dest, E)
        sha = F.sha256_file(ck)[:16]
        rows.append({"run": run, "horizon": horizon, "ckpt_step": step,
                     "source": "ckpt_final.pt", "source_sha256_16": sha,
                     "table_shape": list(E.shape),
                     "row_norm_rms": float(np.sqrt((E ** 2).sum(1).mean())),
                     "staged": str(dest.relative_to(ROOT))})
        print(f"  {run}: staged emb_{horizon:06d}.npy from ckpt_final.pt "
              f"(step {step}, sha {sha}, row-norm RMS "
              f"{rows[-1]['row_norm_rms']:.5f})")
    out = ROOT / "runs" / "sep08" / "t56_staged_final.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with single_writer(out):
        out.write_text(json.dumps({"schema": "t56.stage.v1", "rows": rows,
                                   "complete": True}, indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
