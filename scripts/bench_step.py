#!/usr/bin/env python3
"""
Measure seconds/step for the real training step at a stated (n_cities, n, batch).

Why this exists. §26h budgeted the first valid training run at ~24 GPU-min/seed, a
figure measured at n≈35 on a 2,092-city vocabulary. The selected operating point is
n=250 on 9,521, and sequence length enters the transformer directly; §27e measured 8.68×
between the two on CPU but could not measure it on a GPU, because CUDA does not
initialise on the analysis box. This script is what closes that: it runs the real
`SetTransformer` forward, `masked_mse`, backward, grad-clip and `opt.step()` on
synthetic batches of the right *shape*.

Synthetic inputs are legitimate here and only here: step time depends on tensor shapes
and the parameter count, not on the values, so this measures the compute without
needing the corpus to exist yet. It measures nothing about convergence.

  python scripts/bench_step.py --n-cities 9521 --n 250 --batch 256 --steps 60
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from swm.model import ModelConfig, SetTransformer, masked_mse  # noqa: E402


def bench(n_cities, n, batch, steps, warmup, device, mcfg_kw, seed=0):
    torch.manual_seed(seed)
    mcfg = ModelConfig(n_cities=n_cities, **mcfg_kw)
    model = SetTransformer(mcfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    g = torch.Generator(device="cpu").manual_seed(seed)

    ids = torch.randint(0, n_cities, (batch, n), generator=g).to(device)
    src = torch.zeros(batch, n, dtype=torch.bool, device=device)
    src[:, 0] = True
    pad = torch.ones(batch, n, dtype=torch.bool, device=device)
    y = torch.randn(batch, n, generator=g).to(device)
    m = torch.ones(batch, n, device=device)
    m[:, 0] = 0.0

    def one():
        model.train()
        pred = model(ids, src, pad)
        loss = masked_mse(pred, y, m)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        return float(loss.item())        # the real loop syncs here every step too

    for _ in range(warmup):
        one()
    if device.startswith("cuda"):
        torch.cuda.synchronize()

    per = []
    for _ in range(steps):
        t = time.perf_counter()
        one()
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        per.append(time.perf_counter() - t)
    per = np.asarray(per)
    return {
        "n_cities": n_cities, "n": n, "batch": batch, "device": device,
        "params": int(sum(p.numel() for p in model.parameters())),
        "steps_timed": steps, "warmup": warmup,
        "s_per_step_mean": float(per.mean()),
        "s_per_step_median": float(np.median(per)),
        "s_per_step_p90": float(np.percentile(per, 90)),
        "s_per_step_sd": float(per.std(ddof=1)),
        "examples_per_s": batch / float(np.median(per)),
        **{f"model_{k}": v for k, v in mcfg_kw.items()},
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-cities", type=int, nargs="+", default=[9521])
    p.add_argument("--n", type=int, nargs="+", default=[250])
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--device", default="cuda")
    p.add_argument("--d-embed", type=int, default=16)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--d-ff", type=int, default=512)
    p.add_argument("--step-budgets", type=int, nargs="+",
                   default=[30000, 60000, 120000])
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--out", default="")
    a = p.parse_args(argv)

    dev = a.device
    if dev.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA not available here -- run this on the GPU host")
    info = {"host": platform.node(), "torch": torch.__version__,
            "cuda": torch.version.cuda}
    if dev.startswith("cuda"):
        info["gpu"] = torch.cuda.get_device_name(0)
        info["capability"] = list(torch.cuda.get_device_capability(0))
    print(json.dumps(info, indent=2))

    mkw = dict(d_embed=a.d_embed, d_model=a.d_model, n_layers=a.layers,
               n_heads=a.heads, d_ff=a.d_ff)
    rows = []
    for nc in a.n_cities:
        for n in a.n:
            r = bench(nc, n, a.batch, a.steps, a.warmup, dev, mkw)
            r["budgets"] = {
                str(s): {
                    "hours_per_seed": r["s_per_step_median"] * s / 3600.0,
                    "hours_three_seeds": r["s_per_step_median"] * s * a.seeds / 3600.0,
                } for s in a.step_budgets}
            rows.append(r)
            print(f"n_cities={nc:6,} n={n:4d} batch={a.batch}: "
                  f"{r['s_per_step_median']*1000:8.2f} ms/step  "
                  f"({r['examples_per_s']:8.0f} ex/s, {r['params']:,} params)",
                  flush=True)
            for s in a.step_budgets:
                b = r["budgets"][str(s)]
                print(f"    {s:>7,} steps: {b['hours_per_seed']:6.2f} h/seed, "
                      f"{b['hours_three_seeds']:6.2f} h for {a.seeds} seeds")
    out = {"info": info, "batch": a.batch, "seeds": a.seeds, "rows": rows}
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=2))
        print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
