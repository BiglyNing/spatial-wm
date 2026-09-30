#!/usr/bin/env python3
"""
Task 48 pre-flight. Asserts the frozen operating point BEFORE a 4.6 h run starts.

§1 of the task spec: "Assert alpha at launch and abort on mismatch." This does that and
the rest of the frozen tuple with it, reading the values out of the baseline config that
`--from-config` will actually inherit -- not out of this file's own defaults, which is
the whole point. A constant retyped here could drift from the config in exactly the way
the config-diff mechanism exists to prevent.

Also checks, on the host that is about to train:
  * the GPU the run will use is real and distinct (§44a aliasing check for gpusrv11);
  * the water cache is on LOCAL disk, not NFS (§28d: over NFS throughput is ~zero).

    python3 scripts/t48_preflight.py --from-config runs/t39_d64_transformer_seed0/config.json \
        --d-embed 16 --device 0 --wet-cache /tmp/rnx2bc_swm/wet_50m.sqlite
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# The frozen operating point, §1. Written here so a drifted config is caught, and checked
# against the inherited config so a drift in EITHER direction fails loudly.
FROZEN_EDGE_RULES = {"k": 6, "alpha": 19.0247, "w_km": 50.0, "water_rule": "max",
                     "cap_mode": "winlocal", "cap_c": 4, "cap_f": "max"}
FROZEN_GEN = {"n_min": 250, "n_max": 250, "radius_km_lo": 3000.0, "radius_km_hi": 3000.0,
              "min_reach_frac": 0.5, "detour_tau": 1.3}
FROZEN_MODEL = {"n_cities": 9521, "d_model": 128, "n_layers": 6, "n_heads": 4,
                "d_ff": 512, "embed_init_std": 0.02}
FROZEN_TRAIN = {"steps": 60000, "batch_size": 256, "lr": 0.0003, "warmup": 1000,
                "weight_decay": 0.01, "grad_clip": 1.0}
FROZEN_CENTRES = {"n_centres": 8569, "centres_sha": "b11faccc43e2d0dd"}
REGION_SHA = "da1ccf45741825eb"


def fail(msg: str) -> None:
    print(f"PREFLIGHT FAIL: {msg}", file=sys.stderr)
    raise SystemExit(2)


def check_block(name: str, got: dict, want: dict) -> None:
    for key, exp in want.items():
        if key not in got:
            fail(f"{name}.{key} missing from the inherited config")
        if got[key] != exp:
            fail(f"{name}.{key} is {got[key]!r}, frozen operating point requires {exp!r}")
    print(f"  {name}: {len(want)} frozen entries match")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-config", required=True)
    ap.add_argument("--d-embed", type=int, required=True)
    ap.add_argument("--device", default=None, help="CUDA_VISIBLE_DEVICES value in use")
    ap.add_argument("--wet-cache", default=None)
    ap.add_argument("--expect-gpus", type=int, default=None,
                    help="assert torch sees exactly this many GPUs with distinct UUIDs")
    a = ap.parse_args(argv)

    cfg = json.loads(Path(a.from_config).read_text())
    print(f"pre-flight against {a.from_config}")

    check_block("edge_rules", cfg["stream"]["edge_rules"], FROZEN_EDGE_RULES)
    check_block("gen_config", cfg["stream"]["gen_config"], FROZEN_GEN)
    check_block("model", cfg["model"], FROZEN_MODEL)
    check_block("train", cfg["train"], FROZEN_TRAIN)
    check_block("centres", cfg["stream"], FROZEN_CENTRES)

    # The one entry that is SUPPOSED to move.
    if cfg["model"]["d_embed"] != 64:
        fail(f"baseline is d_embed={cfg['model']['d_embed']}, expected the d=64 baseline")
    if a.d_embed < 3:
        fail(f"d_embed={a.d_embed} cannot hold a 3-D frame at all")
    print(f"  d_embed: baseline 64 -> {a.d_embed}  (the single intended change)")

    # §1: state what the init rule does at this width, and report the achieved value.
    import numpy as np
    import torch
    from swm.model import ModelConfig, SetTransformer
    m = dict(cfg["model"])
    m["d_embed"] = a.d_embed
    torch.manual_seed(0)
    W = SetTransformer(ModelConfig(**m)).embed.weight.detach().numpy()
    rms = float(np.sqrt((np.linalg.norm(W, axis=1) ** 2).mean()))
    print(f"  embed init: per-element sd HELD CONSTANT at {m['embed_init_std']}, so "
          f"row-norm RMS scales as sd*sqrt(d)")
    print(f"  achieved row-norm RMS at d={a.d_embed}: {rms:.5f} "
          f"(d=64 baseline 0.15986; ratio {rms / 0.15986:.3f})")

    if a.wet_cache:
        p = Path(a.wet_cache)
        if not p.exists():
            fail(f"wet cache {p} does not exist (§28d: it must be copied to local disk)")
        if str(p).startswith(("/bigtemp", "/u/", "/nfs")):
            fail(f"wet cache {p} is on shared storage. §28d measured this as the "
                 f"difference between 1,672 examples/s and effectively zero.")
        print(f"  wet cache: {p} ({p.stat().st_size / 2**30:.2f} GiB, local disk)")

    if a.expect_gpus:
        import torch as _t
        if not _t.cuda.is_available():
            fail("torch.cuda.is_available() is False")
        n = _t.cuda.device_count()
        uu = {str(_t.cuda.get_device_properties(i).uuid) for i in range(n)}
        if n != a.expect_gpus:
            fail(f"torch sees {n} GPUs, expected {a.expect_gpus}")
        if len(uu) != n:
            fail(f"GPU UUID ALIASING: {n} devices but {len(uu)} distinct UUIDs. "
                 f"The §44a mount-namespace mask is misapplied; the run is void.")
        print(f"  GPUs: {n} visible, {len(uu)} distinct UUIDs, no aliasing")

    print(f"  host {os.uname().nodename}  CUDA_VISIBLE_DEVICES="
          f"{os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')}")
    print("PREFLIGHT OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
