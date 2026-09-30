#!/usr/bin/env python3
"""
Task 55 sizing -- MEASURE the 384x8 step under every candidate recipe.

Answers, on the same GPU class the real L60 runs used (RTX 4000 Ada):

  * pure GPU step time with NO dataloader -- the share of the 0.872 s/step that is
    compute, which decides GPU-bound vs generation-bound independently of `stall_fraction`
  * how step time scales with batch. THIS is the DDP question: data-parallel over N GPUs
    at the SAME global batch means each device runs batch/N. If s/step(64) ~= s/step(256)/4
    the work scales and DDP buys real speedup at unchanged dynamics; if it does not, the
    small per-device batch is inefficient and DDP buys less than N.
  * TF32, bf16 autocast, torch.compile -- and whether each changes the numbers the model
    emits, measured as max |Delta loss| against the fp32 reference on identical inputs.
    A speedup that changes the arithmetic is NOT recipe-preserving and is labelled so.
  * peak memory per batch size, to say whether a larger per-device batch even fits.

Synthetic inputs, per `bench_step.py`'s reasoning: step time depends on tensor shapes and
parameter count, not values. Measures nothing about convergence.

  python scripts/t55_bench.py --out runs/sep06/t55_bench.json
"""
from __future__ import annotations
import argparse, json, platform, sys, time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from swm.model import ModelConfig, SetTransformer, masked_mse           # noqa: E402

BODY = dict(d_embed=64, d_model=384, n_layers=8, n_heads=4, d_ff=1536)
NCITIES, NTOK = 9521, 250


def make_batch(batch, device, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    ids = torch.randint(0, NCITIES, (batch, NTOK), generator=g).to(device)
    src = torch.zeros((batch, NTOK), dtype=torch.bool, device=device); src[:, 0] = True
    pad = torch.ones((batch, NTOK), dtype=torch.bool, device=device)
    y = torch.randn((batch, NTOK), generator=g).to(device)
    m = pad.clone(); m[:, 0] = False
    return ids, src, pad, y, m


def run(mode, batch, steps=30, warmup=8, device="cuda", seed=0):
    """One recipe, one batch size. Returns s/step, examples/s, peak MiB, final loss."""
    torch.backends.cuda.matmul.allow_tf32 = (mode == "tf32")
    torch.backends.cudnn.allow_tf32 = (mode == "tf32")
    torch.manual_seed(seed)
    model = SetTransformer(ModelConfig(n_cities=NCITIES, **BODY)).to(device)
    if mode == "compile":
        model = torch.compile(model)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    ids, src, pad, y, m = make_batch(batch, device, seed)
    amp = (mode == "bf16")
    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
    losses = []
    for i in range(warmup + steps):
        if i == warmup:
            torch.cuda.synchronize(); t0 = time.time()
        opt.zero_grad(set_to_none=True)
        if amp:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(ids, src, pad); loss = masked_mse(out, y, m)
        else:
            out = model(ids, src, pad); loss = masked_mse(out, y, m)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.item()))       # the real loop syncs every step too
    torch.cuda.synchronize()
    el = time.time() - t0
    return {"mode": mode, "batch": batch, "s_per_step": el / steps,
            "it_per_s": steps / el, "examples_per_s": batch * steps / el,
            "peak_mib": torch.cuda.max_memory_allocated() / 2**20,
            "loss_trace": losses[warmup:warmup + 5]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    dev = "cuda"
    info = {"host": platform.node(), "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__, "body": "384x8", **BODY,
            "n_tokens": NTOK, "n_cities": NCITIES}
    print(json.dumps(info, indent=1), flush=True)
    out = {"info": info, "runs": []}

    print("\n-- A. batch scaling in fp32 (the DDP question) --", flush=True)
    for b in (64, 128, 256, 384, 512):
        try:
            r = run("fp32", b, steps=a.steps, device=dev)
        except torch.cuda.OutOfMemoryError:
            print(f"  batch {b:4d}: OOM"); torch.cuda.empty_cache()
            out["runs"].append({"mode": "fp32", "batch": b, "oom": True}); continue
        out["runs"].append(r); torch.cuda.empty_cache()
        print(f"  batch {b:4d}: {r['s_per_step']:.4f} s/step  {r['it_per_s']:6.3f} it/s  "
              f"{r['examples_per_s']:8.1f} ex/s  peak {r['peak_mib']:,.0f} MiB", flush=True)

    print("\n-- B. recipes at batch 256 --", flush=True)
    ref = None
    for mode in ("fp32", "tf32", "bf16", "compile"):
        try:
            r = run(mode, 256, steps=a.steps, device=dev)
        except Exception as e:                                          # noqa: BLE001
            print(f"  {mode:8s}: FAILED {type(e).__name__}: {str(e)[:90]}"); continue
        if mode == "fp32":
            ref = r
        r["speedup_vs_fp32"] = (ref["s_per_step"] / r["s_per_step"]) if ref else None
        r["max_abs_loss_delta_vs_fp32"] = (
            max(abs(x - y) for x, y in zip(r["loss_trace"], ref["loss_trace"]))
            if ref else None)
        out["runs"].append(r); torch.cuda.empty_cache()
        print(f"  {mode:8s}: {r['s_per_step']:.4f} s/step  speedup {r['speedup_vs_fp32']:.2f}x  "
              f"peak {r['peak_mib']:,.0f} MiB  max|dloss| vs fp32 {r['max_abs_loss_delta_vs_fp32']:.3e}",
              flush=True)

    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=1))
        print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
