"""
Training loop (§4.2).

Two things here are deliberate and easy to get wrong:

  * **Do not early-stop on a plateau.** §4 predicts a long flat region: random
    high-dimensional init leaves every city near-equidistant from every other, and
    training has to collapse that scatter onto a low-dimensional arrangement before the
    loss can move. Early stopping risks killing runs just before the effect appears. So
    the budget is a fixed step count and the judgement is made on the final curve.
  * **The embedding PCA spectrum is logged as a first-class metric.** It is the direct
    observable for that collapse, and the resulting plot is a paper figure, not a
    debugging aid.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import torch

from .dataset import Batches, Corpus, iter_batches
from .model import ModelConfig, SetTransformer, count_params, masked_mse


@dataclass
class TrainConfig:
    steps: int = 40_000
    batch_size: int = 256
    lr: float = 3e-4
    warmup: int = 1_000
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    eval_every: int = 500
    log_every: int = 100
    ckpt_every: int = 5_000
    seed: int = 0
    device: str = "cuda"
    loss_weight: str = "none"       # "none" | "km2"

    def as_dict(self) -> dict:
        return asdict(self)


def lr_at(step: int, cfg: TrainConfig) -> float:
    if step < cfg.warmup:
        return cfg.lr * (step + 1) / cfg.warmup
    t = (step - cfg.warmup) / max(1, cfg.steps - cfg.warmup)
    return cfg.lr * 0.5 * (1 + np.cos(np.pi * min(1.0, t)))


def embedding_spectrum(model: SetTransformer) -> dict:
    """
    PCA spectrum of the embedding table (§7.1).

    Reported as three separate numbers, per the proposal: participation ratio (the
    intrinsic dimension), the minimum linear subspace capturing 95% of variance, and
    the nominal width.
    """
    with torch.no_grad():
        W = model.embed.weight.detach().float().cpu().numpy()
    W = W - W.mean(axis=0, keepdims=True)
    s = np.linalg.svd(W, compute_uv=False)
    var = s ** 2
    if var.sum() <= 0:
        return {"participation_ratio": 0.0, "dim_95": 0, "nominal": W.shape[1]}
    p = var / var.sum()
    return {
        "participation_ratio": float(1.0 / np.sum(p ** 2)),
        "dim_95": int(np.searchsorted(np.cumsum(p), 0.95) + 1),
        "nominal": int(W.shape[1]),
        "top_ratio": float(p[0]),
    }


def _tensors(corpus: Corpus, batch: np.ndarray, y_norm: np.ndarray,
             loss_mask: np.ndarray, device: str):
    n = int(corpus.n[batch].max())
    ids = torch.from_numpy(corpus.city_ids[batch, :n].astype(np.int64))
    pad = torch.from_numpy((corpus.city_ids[batch, :n] >= 0))
    src = torch.zeros_like(pad)
    src[torch.arange(len(batch)), torch.from_numpy(
        corpus.source_pos[batch].astype(np.int64))] = True
    y = torch.from_numpy(y_norm[batch, :n])
    m = torch.from_numpy(loss_mask[batch, :n])
    return (ids.to(device), src.to(device), pad.to(device),
            y.to(device), m.to(device))


@torch.no_grad()
def predict_corpus(model: SetTransformer, corpus: Corpus, y_mean: float,
                   y_std: float, device: str, batch_size: int = 512) -> np.ndarray:
    """Full [E, n_max] prediction matrix in *unnormalized* log-km."""
    model.eval()
    out = np.full(corpus.city_ids.shape, np.nan, dtype=np.float64)
    order = np.arange(corpus.n_examples)
    for batch in iter_batches(corpus, order, batch_size, shuffle=False, bucket=True):
        n = int(corpus.n[batch].max())
        ids = torch.from_numpy(corpus.city_ids[batch, :n].astype(np.int64)).to(device)
        pad = torch.from_numpy(corpus.city_ids[batch, :n] >= 0).to(device)
        src = torch.zeros_like(pad)
        src[torch.arange(len(batch)), torch.from_numpy(
            corpus.source_pos[batch].astype(np.int64))] = True
        p = model(ids, src, pad).float().cpu().numpy()
        out[np.ix_(batch, np.arange(n))] = p * y_std + y_mean
    return out


def train(batches: Batches, mcfg: ModelConfig, tcfg: TrainConfig,
          run_dir: Path, on_eval=None) -> SetTransformer:
    corpus = batches.corpus
    device = tcfg.device if torch.cuda.is_available() else "cpu"
    torch.manual_seed(tcfg.seed)
    np.random.seed(tcfg.seed)

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(
        {"model": mcfg.as_dict(), "train": tcfg.as_dict(),
         "corpus_meta": corpus.meta,
         "split_hash": batches.spec.hash(),
         "y_mean": batches.y_mean, "y_std": batches.y_std}, indent=2))

    model = SetTransformer(mcfg).to(device)
    params = count_params(model)
    print(f"model: {params['total']:,} params "
          f"({params['embedding_table']:,} in the embedding table)")

    decay, no_decay = [], []
    for name, p in model.named_parameters():
        # the embedding table is the object of study -- do not shrink it toward zero
        (no_decay if "embed" in name or p.ndim == 1 else decay).append(p)
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": tcfg.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}], lr=tcfg.lr)

    y_norm = batches.normalized_labels()
    loss_mask = batches.loss_mask
    if tcfg.loss_weight == "km2":
        # Log labels impose CONSTANT RELATIVE precision: matching a fixed log-error on a
        # 10,000 km pair permits ~20x the absolute positional slack it permits on a
        # 500 km one, so the objective constrains local geometry tightly and global
        # geometry barely at all. Weighting by km^2 makes the log-space loss a
        # first-order stand-in for absolute-km error, equalizing that tolerance.
        # `masked_mse` already normalizes by the weight sum, so a float mask *is* a
        # weighted loss -- no change to the loss function is needed.
        km = np.exp(np.where(corpus.valid, corpus.log_dist, 0.0))
        w = (km / np.median(km[corpus.valid])) ** 2
        loss_mask = (loss_mask * w).astype(np.float32)
        print(f"loss weighting: km^2  (weight range "
              f"{w[corpus.valid].min():.3f}-{w[corpus.valid].max():.1f})")
    train_idx = np.setdiff1d(np.arange(corpus.n_examples),
                             batches.spec.eval_example_idx)
    eval_idx = batches.spec.eval_example_idx

    rng = np.random.default_rng(tcfg.seed)
    history: list[dict] = []
    step = 0
    t0 = time.time()
    running: list[float] = []

    while step < tcfg.steps:
        for batch in iter_batches(corpus, train_idx, tcfg.batch_size, rng=rng):
            if step >= tcfg.steps:
                break
            model.train()
            ids, src, pad, y, m = _tensors(corpus, batch, y_norm, loss_mask, device)
            if not m.any():
                continue

            for ggroup in opt.param_groups:
                ggroup["lr"] = lr_at(step, tcfg)

            pred = model(ids, src, pad)
            loss = masked_mse(pred, y, m)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)
            opt.step()

            running.append(float(loss.item()))
            step += 1

            if step % tcfg.log_every == 0:
                spec = embedding_spectrum(model)
                rec = {"step": step, "train_loss": float(np.mean(running[-tcfg.log_every:])),
                       "lr": lr_at(step, tcfg), "grad_norm": float(gnorm),
                       "emb_participation_ratio": spec["participation_ratio"],
                       "emb_dim_95": spec["dim_95"],
                       "elapsed_s": time.time() - t0}
                history.append(rec)
                print(f"  step {step:6d}  loss {rec['train_loss']:.5f}  "
                      f"emb_pr {spec['participation_ratio']:.2f}  "
                      f"dim95 {spec['dim_95']:2d}  "
                      f"{step / max(1e-9, time.time() - t0):.1f} it/s", flush=True)

            if step % tcfg.eval_every == 0 and on_eval is not None:
                model.eval()
                extra = on_eval(model, step)
                if extra:
                    history[-1].update(extra)
                    print(f"    eval @ {step}: " +
                          "  ".join(f"{k}={v:.4f}" if isinstance(v, float) else
                                    f"{k}={v}" for k, v in extra.items()), flush=True)

            if step % tcfg.ckpt_every == 0:
                torch.save({"model": model.state_dict(), "step": step,
                            "config": mcfg.as_dict()},
                           run_dir / f"ckpt_{step:06d}.pt")

    torch.save({"model": model.state_dict(), "step": step,
                "config": mcfg.as_dict()}, run_dir / "ckpt_final.pt")
    (run_dir / "history.json").write_text(json.dumps(history, indent=2))
    print(f"done in {time.time() - t0:.0f}s -> {run_dir}")
    return model
