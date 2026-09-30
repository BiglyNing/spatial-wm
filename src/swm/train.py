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
import os
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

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
            # Measured BEFORE clipping, which rescales in place. The embedding table and
            # the body are reported separately: an injected table that is being erased
            # and one that is being ignored look identical in the total.
            if (step + 1) % diag_every == 0:
                _ge = float(model.embed.weight.grad.norm()) \
                    if model.embed.weight.grad is not None else float("nan")
                _gb = float(torch.sqrt(sum(
                    (p.grad.detach() ** 2).sum() for n, p in model.named_parameters()
                    if p.grad is not None and not n.startswith("embed."))))
            else:
                _ge = _gb = None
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
                if step % diag_every == 0:
                    cur = model.embed.weight.detach().float().norm(dim=1).cpu().numpy()
                    moved = float((np.abs(cur - init_row_norm)
                                   > 0.5 * np.maximum(1e-12, init_row_norm)).mean())
                    rec.update({"grad_norm_embed": _ge, "grad_norm_body": _gb,
                                "frac_rows_norm_moved_50pct": moved,
                                "emb_row_norm_mean": float(cur.mean()),
                                "emb_row_norm_sd": float(cur.std()),
                                "canary_km": _canary()})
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

            if step in snap_steps:
                _save_emb(step)

            if step % tcfg.ckpt_every == 0:
                torch.save({"model": model.state_dict(), "step": step,
                            "config": mcfg.as_dict()},
                           run_dir / f"ckpt_{step:06d}.pt")
                if mix_by_worker:
                    snap = _mix_snapshot()
                    snap["step"] = step
                    snap["gen_stall_fraction"] = stream.stall_fraction
                    (run_dir / "mix.json").write_text(json.dumps(snap, indent=2))

    torch.save({"model": model.state_dict(), "step": step,
                "config": mcfg.as_dict()}, run_dir / "ckpt_final.pt")
    if mix_by_worker:
        snap = _mix_snapshot()
        snap["step"] = step
        snap["gen_stall_fraction"] = stream.stall_fraction
        (run_dir / "mix.json").write_text(json.dumps(snap, indent=2))
    (run_dir / "history.json").write_text(json.dumps(history, indent=2))
    print(f"done in {time.time() - t0:.0f}s -> {run_dir}")
    return model


# --------------------------------------------------------------------------
# Fresh-per-batch training (§28d)
# --------------------------------------------------------------------------

def _tensors_stream(batch: dict, y_mean: float, y_std: float, device: str,
                    loss_mask: np.ndarray | None = None):
    """Pack one streamed batch. Mirrors `_tensors`, without the corpus indirection."""
    n = int(batch["n"].max())
    ids_np = batch["city_ids"][:, :n]
    B = len(ids_np)
    ids = torch.from_numpy(ids_np.astype(np.int64))
    pad = torch.from_numpy(ids_np >= 0)
    src = torch.zeros_like(pad)
    src[torch.arange(B), torch.from_numpy(batch["source_pos"].astype(np.int64))] = True
    valid = batch["valid"][:, :n]
    y = np.where(valid, batch["log_dist"][:, :n], 0.0)
    y = ((y - y_mean) / y_std).astype(np.float32)
    if loss_mask is not None:
        m = loss_mask[:, :n]
    else:
        # Split B: a withheld pair contributes EXACTLY zero gradient wherever it
        # appears. Applied here as well as at draw time so that a batch packed without
        # the mask cannot silently train on withheld pairs.
        hb = batch.get("held_b")
        m = (valid & ~hb[:, :n]).astype(np.float32) if hb is not None \
            else valid.astype(np.float32)
    return (ids.to(device), src.to(device), pad.to(device),
            torch.from_numpy(y).to(device), torch.from_numpy(m).to(device))


@torch.no_grad()
def evaluate_frozen(model: SetTransformer, evalset: dict, y_mean: float, y_std: float,
                    device: str, batch_size: int = 256) -> dict:
    """Masked MSE and Spearman on a frozen eval set, in normalized and log-km space."""
    from scipy.stats import spearmanr
    model.eval()
    E = len(evalset["n"])
    se, wt, preds, targs = 0.0, 0.0, [], []
    for s in range(0, E, batch_size):
        sl = slice(s, min(E, s + batch_size))
        sub = {k: (v[sl] if isinstance(v, np.ndarray) else v)
               for k, v in evalset.items() if not k.startswith("_")}
        ids, src, pad, y, m = _tensors_stream(sub, y_mean, y_std, device)
        p = model(ids, src, pad)
        se += float(((p - y) ** 2 * m).sum())
        wt += float(m.sum())
        keep = m.bool().cpu().numpy()
        preds.append(p.float().cpu().numpy()[keep])
        targs.append(y.float().cpu().numpy()[keep])
    pr, tg = np.concatenate(preds), np.concatenate(targs)
    return {"eval_mse": se / max(wt, 1e-9),
            "eval_rmse_log_km": float(np.sqrt(se / max(wt, 1e-9)) * y_std),
            "eval_spearman": float(spearmanr(pr, tg).statistic)}


def fit_label_stats(spec, n_examples: int = 5_000, seed: int = 999) -> tuple:
    """
    Label mean/sd for normalization, fitted once on a warm-up draw.

    Refitting per batch would make the target a moving one and the loss curve
    unreadable; taking it from the training stream at step 0 and freezing it is the
    streaming analogue of `Batches.y_mean`, which is fitted on train and never refit.

    5,000 examples is not a small sample for this: at the operating point each carries
    ~200 labels, so the mean and sd are estimated on ~10^6 values. The draw is
    single-process, so making it larger costs wall-clock at the head of every run
    family for precision the third decimal place does not need.
    """
    from .stream import draw_frozen_eval
    warm = draw_frozen_eval(spec, spec.centres, n_examples, seed=seed)
    y = warm["log_dist"][warm["valid"]]
    return float(y.mean()), float(y.std())


def stream_config_dict(mcfg: ModelConfig, tcfg: TrainConfig, spec, eval_sets: dict,
                       y_mean: float, y_std: float) -> dict:
    """The exact dict `train_stream` writes to `config.json`.

    Split out so that a new arm can be diffed against an existing run's config *before*
    the GPU is committed (Task 45 Stage 1's anti-mismatch check) against the same
    expression that will later be written, rather than against a hand-copied one.
    """
    return {"model": mcfg.as_dict(), "train": tcfg.as_dict(),
            "stream": spec.as_dict(), "regime": "fresh_per_batch",
            "eval_sets": {k: int(len(v["n"])) for k, v in eval_sets.items()},
            "y_mean": y_mean, "y_std": y_std}


def train_stream(spec, mcfg: ModelConfig, tcfg: TrainConfig, run_dir: Path,
                 eval_sets: dict, y_mean: float, y_std: float,
                 on_eval=None, emb_snapshot_steps=None,
                 diag_every: int = 1000) -> SetTransformer:
    """
    Train on freshly generated batches (§28d).

    Differs from `train` in exactly one respect that matters to the results: no example
    is ever seen twice, so example-level memorisation is impossible by construction
    rather than bounded by measurement. Everything else -- model, optimizer, schedule,
    loss, clipping -- is identical, so the two are comparable.

    `eval_sets` maps a name to a frozen packed batch dict. They must be frozen: the
    training stream is fresh precisely so the *model* changes and nothing else, and an
    eval set that were also fresh would move for two reasons at once.

    `emb_snapshot_steps` and `diag_every` are **instrumentation, deliberately not
    `TrainConfig` fields** (Task 45 Stage 1). The prior-injected arm has to differ from
    the §33 baseline in exactly one config entry, and a checkpoint schedule that landed
    in `config.json` would be a second. Snapshots go to `run_dir/emb/emb_XXXXXX.npy`;
    the periodic diagnostics go into `history.json`, which is not config either.
    """
    from .stream import FreshBatches
    device = tcfg.device if torch.cuda.is_available() else "cpu"
    torch.manual_seed(tcfg.seed)
    np.random.seed(tcfg.seed)

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(
        stream_config_dict(mcfg, tcfg, spec, eval_sets, y_mean, y_std), indent=2))

    model = SetTransformer(mcfg).to(device)
    params = count_params(model)
    print(f"model: {params['total']:,} params "
          f"({params['embedding_table']:,} in the embedding table)")
    print(f"regime: fresh-per-batch, {spec.n_workers} workers, "
          f"{len(spec.centres):,} training centres", flush=True)

    decay, no_decay = [], []
    for name, p in model.named_parameters():
        (no_decay if "embed" in name or p.ndim == 1 else decay).append(p)
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": tcfg.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}], lr=tcfg.lr)

    # -- Task 46 Arm 1: subspace pin ----------------------------------------
    # `E <- E - (E R) Rᵀ + P` after every optimizer step. Re-imposing the whole
    # constraint rather than only projecting the *update* is deliberate: it is
    # idempotent and self-correcting, so Adam's moments, weight decay and any
    # numerical drift cannot accumulate a leak across 60k steps. The residual is
    # therefore machine-epsilon at every step rather than merely small at the start.
    pin_P = pin_R = None
    if getattr(mcfg, "embed_pin", None):
        _z = np.load(mcfg.embed_pin)
        pin_P = torch.as_tensor(_z["P"], dtype=torch.float32, device=device)
        pin_R = torch.as_tensor(_z["R"], dtype=torch.float32, device=device)
        if pin_P.shape != (mcfg.n_cities, mcfg.d_embed):
            raise ValueError(f"embed_pin P has shape {tuple(pin_P.shape)}, "
                             f"expected {(mcfg.n_cities, mcfg.d_embed)}")
        # Task 57 Block A: `R` may be GLOBAL (d, k) -- one fixed subspace, §42/§46's arm --
        # or PER-ROW (V, d, k), a local orthonormal frame for every city. The per-row form
        # is what a CURVED manifold needs: its tangent space varies from city to city, so
        # there is no fixed complement to project out. Same algebra, one index more.
        pin_perrow = (pin_R.ndim == 3)
        if pin_perrow:
            if pin_R.shape[:2] != (mcfg.n_cities, mcfg.d_embed):
                raise ValueError(f"embed_pin per-row R has shape {tuple(pin_R.shape)}, "
                                 f"expected ({mcfg.n_cities}, {mcfg.d_embed}, k)")
        elif pin_R.shape[0] != mcfg.d_embed:
            raise ValueError(f"embed_pin R has shape {tuple(pin_R.shape)}, "
                             f"expected ({mcfg.d_embed}, k)")

        def _pin_proj_coeff(W):
            """The frozen coordinates of every row: (V, k)."""
            return (torch.einsum("vd,vdk->vk", W, pin_R) if pin_perrow else W @ pin_R)

        def _pin_expand(C):
            """Put frozen coordinates back into R^d: (V, d)."""
            return (torch.einsum("vk,vdk->vd", C, pin_R) if pin_perrow else C @ pin_R.T)

        pin_target = _pin_proj_coeff(pin_P)             # the invariant: E R == P R
        pin_target_norm = float(torch.linalg.norm(pin_target))
        # first-layer input projection, for the usage diagnostic
        _proj = getattr(model, "proj", None)
        pin_proj_w = _proj.weight if isinstance(_proj, nn.Linear) else None
        pin_k = pin_R.shape[-1]
        print(f"subspace pin: P{tuple(pin_P.shape)} R{tuple(pin_R.shape)} "
              f"({'PER-ROW local frames' if pin_perrow else 'global subspace'}), "
              f"{pin_k} of {mcfg.d_embed} dimensions frozen "
              f"({pin_k / mcfg.d_embed:.1%} null expectation for weight mass)",
              flush=True)

    def _apply_pin() -> None:
        with torch.no_grad():
            W = model.embed.weight
            W.sub_(_pin_expand(_pin_proj_coeff(W))).add_(pin_P)

    def _pin_diag() -> dict:
        """Frame residual and the two usage numbers. Cheap: one V×3 matmul."""
        with torch.no_grad():
            W = model.embed.weight
            resid = float(torch.linalg.norm(_pin_proj_coeff(W) - pin_target)) \
                / pin_target_norm
            d = {"pin_frame_residual": resid}
            if pin_proj_w is not None:
                # squared weight mass of the first-layer input projection that lands on
                # the pinned subspace. Columns of `proj.weight` are indexed by embedding
                # dimension, so the pinned share is ||W_proj R||² / ||W_proj||².
                # Per-row: there is no single subspace, so this is the MEAN over cities
                # of the same ratio against each city's own local frame.
                tot = float((pin_proj_w ** 2).sum())
                if pin_perrow:
                    onpin = float((torch.einsum("hd,vdk->vhk", pin_proj_w, pin_R) ** 2)
                                  .sum(dim=(1, 2)).mean())
                else:
                    onpin = float(((pin_proj_w @ pin_R) ** 2).sum())
                d["pin_input_weight_mass"] = (onpin / tot) if tot else float("nan")
                d["pin_input_weight_mass_null"] = pin_R.shape[-1] / mcfg.d_embed
                d["pin_is_per_row"] = bool(pin_perrow)
            return d

    if pin_P is not None:
        _apply_pin()                                     # hold at step 0 as well

    history: list[dict] = []
    running: list[float] = []
    step = 0
    t0 = time.time()

    # -- Task 45 Stage 1 instrumentation ------------------------------------
    snap_steps = sorted(set(emb_snapshot_steps or []))
    emb_dir = run_dir / "emb"
    if snap_steps:
        emb_dir.mkdir(parents=True, exist_ok=True)

    def _save_emb(st: int) -> None:
        np.save(emb_dir / f"emb_{st:06d}.npy",
                model.embed.weight.detach().float().cpu().numpy())

    init_row_norm = model.embed.weight.detach().float().norm(dim=1).cpu().numpy().copy()
    # A canary that is cheap, fixed, and interpretable: 20 city pairs drawn once, asked
    # as two-token examples, logged as predicted km. A run whose loss looks fine while
    # every canary distance collapses to the corpus mean has failed in a way the loss
    # curve hides.
    _crng = np.random.default_rng(4242)
    canary_pairs = np.stack([_crng.choice(mcfg.n_cities, 20, replace=False),
                             _crng.choice(mcfg.n_cities, 20, replace=False)], axis=1)
    _c_ids = torch.from_numpy(canary_pairs.astype(np.int64)).to(device)
    _c_pad = torch.ones_like(_c_ids, dtype=torch.bool)
    _c_src = torch.zeros_like(_c_pad)
    _c_src[:, 0] = True

    @torch.no_grad()
    def _canary() -> list[float]:
        model.eval()
        out = model(_c_ids, _c_src, _c_pad)[:, 1].float().cpu().numpy()
        model.train()
        return [float(v) for v in np.exp(out * y_std + y_mean)]

    if snap_steps and 0 in snap_steps:
        _save_emb(0)

    # Realized mix, tallied per worker. Each batch carries its worker's *cumulative*
    # counters, so the latest value per worker is kept and summed -- adding them up as
    # they arrive would count every batch's history again. Written to disk periodically
    # rather than only at the end, so a run killed mid-flight still says what it trained
    # on (§29d: an unattended job that dies must not also lose its provenance).
    mix_by_worker: dict[int, dict] = {}

    def _mix_snapshot() -> dict:
        n_aux = sum(w.get("n_aux", 0) for w in mix_by_worker.values())
        n_main = sum(w.get("n_main", 0) for w in mix_by_worker.values())
        pairs: dict[str, int] = {}
        for w in mix_by_worker.values():
            for k, v in (w.get("aux_pairs") or {}).items():
                key = f"{k[0]}-{k[1]}" if isinstance(k, tuple) else str(k)
                pairs[key] = pairs.get(key, 0) + int(v)
        tot = n_aux + n_main
        return {"n_aux": n_aux, "n_main": n_main,
                "realized_aux_fraction": (n_aux / tot) if tot else 0.0,
                "aux_attempted": sum(w.get("aux_attempted", 0)
                                     for w in mix_by_worker.values()),
                "aux_accepted": sum(w.get("aux_accepted", 0)
                                    for w in mix_by_worker.values()),
                "aux_fold_pairs": dict(sorted(pairs.items())),
                "n_workers_reporting": len(mix_by_worker)}

    with FreshBatches(spec) as stream:
        for batch in stream:
            if step >= tcfg.steps:
                break
            if "_n_aux" in batch:
                mix_by_worker[int(batch["_worker"])] = {
                    "n_aux": batch["_n_aux"], "n_main": batch["_n_main"],
                    "aux_attempted": batch["_aux_attempted"],
                    "aux_accepted": batch["_aux_accepted"],
                    "aux_pairs": batch.get("_aux_pairs") or {}}
            model.train()
            ids, src, pad, y, m = _tensors_stream(batch, y_mean, y_std, device)
            if not m.any():
                continue
            for ggroup in opt.param_groups:
                ggroup["lr"] = lr_at(step, tcfg)

            pred = model(ids, src, pad)
            loss = masked_mse(pred, y, m)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            # Measured BEFORE clipping, which rescales in place. The embedding table and
            # the body are reported separately: an injected table that is being erased
            # and one that is being ignored look identical in the total.
            if (step + 1) % diag_every == 0:
                _ge = float(model.embed.weight.grad.norm()) \
                    if model.embed.weight.grad is not None else float("nan")
                _gb = float(torch.sqrt(sum(
                    (p.grad.detach() ** 2).sum() for n, p in model.named_parameters()
                    if p.grad is not None and not n.startswith("embed."))))
            else:
                _ge = _gb = None
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)
            opt.step()
            if pin_P is not None:
                _apply_pin()

            running.append(float(loss.item()))
            step += 1

            # Task 46 Arm 1 assertion. A leaking projection voids the run, and finding
            # that out at 60k costs a night, so it aborts here. The residual is checked
            # every `diag_every` steps and recorded in `history` regardless of outcome,
            # so the trace is reportable whether or not it ever trips.
            if pin_P is not None and step % diag_every == 0:
                _pd = _pin_diag()
                if not (_pd["pin_frame_residual"] < 1e-4):
                    raise RuntimeError(
                        f"subspace pin leaked at step {step}: frame residual "
                        f"{_pd['pin_frame_residual']:.3e} >= 1e-4. The run is void.")
            else:
                _pd = None

            if step % tcfg.log_every == 0:
                sp = embedding_spectrum(model)
                rec = {"step": step,
                       "train_loss": float(np.mean(running[-tcfg.log_every:])),
                       "lr": lr_at(step, tcfg), "grad_norm": float(gnorm),
                       "emb_participation_ratio": sp["participation_ratio"],
                       "emb_dim_95": sp["dim_95"],
                       # the number that says whether streaming is free (§28d)
                       "gen_stall_fraction": stream.stall_fraction,
                       "examples_seen": step * tcfg.batch_size,
                       "elapsed_s": time.time() - t0}
                if step % diag_every == 0:
                    cur = model.embed.weight.detach().float().norm(dim=1).cpu().numpy()
                    moved = float((np.abs(cur - init_row_norm)
                                   > 0.5 * np.maximum(1e-12, init_row_norm)).mean())
                    rec.update({"grad_norm_embed": _ge, "grad_norm_body": _gb,
                                "frac_rows_norm_moved_50pct": moved,
                                "emb_row_norm_mean": float(cur.mean()),
                                "emb_row_norm_sd": float(cur.std()),
                                "canary_km": _canary()})
                    if _pd is not None:
                        rec.update(_pd)
                history.append(rec)
                print(f"  step {step:6d}  loss {rec['train_loss']:.5f}  "
                      f"emb_pr {sp['participation_ratio']:.2f}  "
                      f"dim95 {sp['dim_95']:2d}  "
                      f"stall {rec['gen_stall_fraction']:.1%}  "
                      f"{step / max(1e-9, time.time() - t0):.2f} it/s", flush=True)
                if step % diag_every == 0:
                    # Written out here, not only at the end. Diagnostics whose whole
                    # purpose is "a bad run is visible early" are useless if they sit in
                    # a list until the run finishes -- which is what the first version of
                    # this did.
                    print(f"      diag  grad_emb {rec['grad_norm_embed']:.4f}  "
                          f"grad_body {rec['grad_norm_body']:.4f}  "
                          f"rows_moved>50% {rec['frac_rows_norm_moved_50pct']:.3f}  "
                          f"row_norm {rec['emb_row_norm_mean']:.4f}  "
                          f"canary_km {[round(v) for v in rec['canary_km'][:5]]}",
                          flush=True)
                    tmpl = run_dir / f"history.json.tmp{os.getpid()}"
                    tmpl.write_text(json.dumps(history, indent=2))
                    os.replace(tmpl, run_dir / "history.json")

            if step % tcfg.eval_every == 0:
                extra = {}
                for name, es in eval_sets.items():
                    for k, v in evaluate_frozen(model, es, y_mean, y_std,
                                                device).items():
                        extra[f"{name}_{k}"] = v
                if on_eval is not None:
                    extra.update(on_eval(model, step) or {})
                if history:
                    history[-1].update(extra)
                print(f"    eval @ {step}: " + "  ".join(
                    f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                    for k, v in extra.items()), flush=True)

            if step in snap_steps:
                _save_emb(step)

            if step % tcfg.ckpt_every == 0:
                torch.save({"model": model.state_dict(), "step": step,
                            "config": mcfg.as_dict()},
                           run_dir / f"ckpt_{step:06d}.pt")
                if mix_by_worker:
                    snap = _mix_snapshot()
                    snap["step"] = step
                    snap["gen_stall_fraction"] = stream.stall_fraction
                    (run_dir / "mix.json").write_text(json.dumps(snap, indent=2))

    torch.save({"model": model.state_dict(), "step": step,
                "config": mcfg.as_dict()}, run_dir / "ckpt_final.pt")
    if mix_by_worker:
        snap = _mix_snapshot()
        snap["step"] = step
        snap["gen_stall_fraction"] = stream.stall_fraction
        (run_dir / "mix.json").write_text(json.dumps(snap, indent=2))
    (run_dir / "history.json").write_text(json.dumps(history, indent=2))
    print(f"done in {time.time() - t0:.0f}s -> {run_dir}")
    return model


def count_params_pairmlp(mcfg) -> int:
    """The transformer's parameter count, as the pair MLP's budget (§5, §11)."""
    from .model import SetTransformer, count_params
    return int(count_params(SetTransformer(mcfg))["total"])
