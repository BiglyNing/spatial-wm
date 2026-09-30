#!/usr/bin/env python3
"""
Task 55 sizing -- MEASURE data-parallel scaling for 384x8. No estimates.

The question is precise: data-parallel over N GPUs at the SAME GLOBAL BATCH (256) means
each device runs 256/N. That keeps the optimiser's effective batch, the LR schedule and
the number of steps IDENTICAL to every existing arm -- only the data ordering and the RNG
stream differ. If it delivers ~Nx, a longer horizon is reachable without touching the
recipe. The alternative -- N devices each at batch 256 -- gives an effective batch of 256N,
which is a different optimisation problem, needs an LR change, and would break
comparability with every arm in §46. This script measures the first and does not do the
second.

What is measured per configuration: seconds/step wall-clock on rank 0 including the
gradient all-reduce, so the communication cost is in the number rather than assumed.

  torchrun --nproc_per_node=4 scripts/t55_ddp_bench.py --global-batch 256
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from swm.model import ModelConfig, SetTransformer, masked_mse           # noqa: E402

BODY = dict(d_embed=64, d_model=384, n_layers=8, n_heads=4, d_ff=1536)
NCITIES, NTOK = 9521, 250


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--global-batch", type=int, default=256)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    dist.init_process_group("nccl")

    per_dev = a.global_batch // world
    if per_dev * world != a.global_batch:
        raise SystemExit(f"global batch {a.global_batch} not divisible by world {world}")

    torch.manual_seed(0)
    model = SetTransformer(ModelConfig(n_cities=NCITIES, **BODY)).cuda(local)
    model = DDP(model, device_ids=[local])
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)

    g = torch.Generator(device="cpu").manual_seed(100 + rank)
    ids = torch.randint(0, NCITIES, (per_dev, NTOK), generator=g).cuda(local)
    src = torch.zeros((per_dev, NTOK), dtype=torch.bool, device=local); src[:, 0] = True
    pad = torch.ones((per_dev, NTOK), dtype=torch.bool, device=local)
    y = torch.randn((per_dev, NTOK), generator=g).cuda(local)
    m = pad.clone(); m[:, 0] = False

    torch.cuda.reset_peak_memory_stats()
    for i in range(a.warmup + a.steps):
        if i == a.warmup:
            dist.barrier(); torch.cuda.synchronize(); t0 = time.time()
        opt.zero_grad(set_to_none=True)
        out = model(ids, src, pad)
        loss = masked_mse(out, y, m)
        loss.backward()                      # all-reduce happens here
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        float(loss.item())                   # the real loop syncs every step too
    dist.barrier(); torch.cuda.synchronize()
    el = time.time() - t0

    if rank == 0:
        r = {"world_size": world, "global_batch": a.global_batch,
             "per_device_batch": per_dev, "s_per_step": el / a.steps,
             "it_per_s": a.steps / el,
             "global_examples_per_s": a.global_batch * a.steps / el,
             "peak_mib_rank0": torch.cuda.max_memory_allocated() / 2**20,
             "gpu": torch.cuda.get_device_name(local)}
        print(json.dumps(r), flush=True)
        if a.out:
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.out).write_text(json.dumps(r, indent=1))
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    sys.exit(main())
