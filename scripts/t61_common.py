#!/usr/bin/env python3
"""
Task 61 -- shared machinery for the gradient walk and the L1 causal intervention.

ONE job, the same one t60_common.py had: every subject is read through an identical code
path on identical windows, so "scored the same way" is a property of the code rather
than a claim in the report.

SITE NAMING -- the collision that has to be stated once and then held.
  §51 b3 (t55_blockB.py) names the raw 64-d table lookup `embed` and the projected
  residual stream `L0`.  Task 60 (t60_common.py) names the projected residual stream
  `embedding` and has no site for the raw table.  They are DIFFERENT sites:

      t55 `embed`  = E_tok, the 64-d embedding-table row            (no Task 60 analogue)
      t55 `L0`     = proj(E_tok) + source_vec, d_model=128          = t60 `embedding`
      t55 `L1..L6` = residual stream after each encoder layer       = t60 `L1..L6`
      t55 `final`  = after the output LayerNorm                     (structurally zero)

  Every table in this task carries BOTH names.  The brief's "seven sites, as in Task 60"
  is {L0, L1..L6}; §51's published headline "-0.792 at the embedding" is the `embed`
  row.  Both site sets are scored and the gate is evaluated on both.

THE MEASUREMENT.  For a (source, destination) pair the model emits log d-hat.  Take
grad of log d-hat w.r.t. the SOURCE's activation at a site, and regress
log||grad log d-hat|| on log(separation).  A true metric forces -1.000: for d-hat = |x_s
- x_t|, grad_{x_s} log d-hat = (x_s - x_t)/d^2, whose norm is exactly 1/d.

  SEPARATION.  §51 b3 regressed on the model's OWN PREDICTED distance.  The brief
  specifies TRUE separation.  These are different regressors and can give different
  slopes, so all three are computed in every cell and reported side by side:
     travel_km  -- the supervised label (corpus.log_dist), the primary
     gc_km      -- great-circle separation
     pred_km    -- the model's prediction, i.e. §51 b3's regressor, for reproduction
"""
from __future__ import annotations

import hashlib, json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

RUNS = ROOT / "runs"
OUT = RUNS / "sep14"
EVAL_WHICH = "heldwin"          # t28_heldwin: byte-identical to data/examples/t28_heldwin
                                # on every valid entry (checked in t61_preflight.py)

# subject -> (t53_common key, role, block).  The ladder in the brief's own order.
SUBJECTS = {
    "model_seed0":   ("transformer_seed0", "subject: trained model, seed 0", "A"),
    "model_seed1":   ("transformer_seed1", "subject: trained model, seed 1", "A"),
    "model_seed2":   ("transformer_seed2", "subject: trained model, seed 2", "A"),
    "untrained":     ("untrained", "published as flat; verify", "A"),
    "T1_trained":    ("pinned_seed0",
                      "ceiling - perfect frame, position present and linear", "A"),
    "T3k50_trained": ("t3k50_seed0", "fragmented frame, charts ~547 km", "A"),
    "NLPINb_trained": ("nlpin_b_seed0", "complete curved frame", "A"),
    "T6frozen_trained": ("t6frozen_seed0",
                         "THE DECISIVE CELL - no position in the embedding at all", "A"),
    "T6perm_trained": ("t6perm_seed0", "frame present but scrambled across cities", "A"),
    "pairmlp_null":  ("pairmlp_seed0", "set-blind null; sites input,h1,h2,h3", "A"),
}

# (trained-on, evaluated-on) for every cell.  Held as data so the report cannot omit it.
TRAINED_ON = {
    "model_seed0": "t28 fresh-per-batch stream @ operating point",
    "model_seed1": "t28 fresh-per-batch stream @ operating point",
    "model_seed2": "t28 fresh-per-batch stream @ operating point",
    "untrained": "NOT TRAINED (SetTransformer @ torch.manual_seed=12345)",
    "T1_trained": "t28 stream, embed pinned to T1 global linear frame (3/64)",
    "T3k50_trained": "t28 stream, embed pinned to T3 k=50 per-chart frame (3/64)",
    "NLPINb_trained": "t28 stream, embed pinned to NLPIN-b curved frame (3/64)",
    "T6frozen_trained": "t28 stream, embed frozen WHOLE to a random table (64/64)",
    "T6perm_trained": "t28 stream, embed pinned to a city-shuffled T1 frame (3/64)",
    "pairmlp_null": "t28 fresh-per-batch stream @ operating point (set-blind)",
}
EVALUATED_ON = "t28_heldwin (frozen held-out-window eval set, 3,000 windows)"

SITE_ALIAS = {"embed": "embed_table(64d)", "L0": "embedding(=t60 'embedding')",
              "final": "final(post-LN)"}
BRIEF_SEVEN = ["L0", "L1", "L2", "L3", "L4", "L5", "L6"]     # Task 60's naming
S51_SEVEN = ["embed", "L1", "L2", "L3", "L4", "L5", "L6"]    # §51's headline naming


def alias(site: str) -> str:
    return SITE_ALIAS.get(site, site)


def sha16(a) -> str:
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()[:16]


def loglog_slope(x, y, min_n=10):
    """§51 b3's estimator verbatim (t55_blockB.loglog_slope), plus the fit's R2."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = (x > 0) & (y > 0) & np.isfinite(x) & np.isfinite(y)
    if ok.sum() < min_n:
        return float("nan"), float("nan"), int(ok.sum())
    lx, ly = np.log(x[ok]), np.log(y[ok])
    A = np.vstack([lx, np.ones_like(lx)]).T
    coef, *_ = np.linalg.lstsq(A, ly, rcond=None)
    pred = A @ coef
    ss = ((ly - ly.mean()) ** 2).sum()
    r2 = 1.0 - ((ly - pred) ** 2).sum() / ss if ss > 0 else float("nan")
    # Range assertion on the fit, standing requirement: an OLS R2 on its own fitted data
    # cannot exceed 1, and a value above it means the residuals are not the residuals of
    # this fit.  §55h's rule -- a slope off a bad fit is void -- can only be applied if
    # the fit statistic itself is trustworthy.
    assert not np.isfinite(r2) or r2 <= 1.0 + 1e-9, f"log-log fit R2 out of range: {r2}"
    return float(coef[0]), float(r2), int(ok.sum())


def window_bootstrap_slope(x, y, win, n_boot=300, seed=61):
    """CI over WINDOWS, not pairs.

    Gradients drawn inside one window share a source token, a set and a forward pass, so
    the pair is not the unit of independence; a pair bootstrap would be anticonservative
    by roughly the targets-per-window factor.  Same argument t60_probe.py makes for
    cities over tokens.
    """
    rng = np.random.default_rng(seed)
    uniq = np.unique(win)
    by = {w: np.nonzero(win == w)[0] for w in uniq}
    out = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.choice(uniq, len(uniq), replace=True)
        ii = np.concatenate([by[w] for w in pick])
        out[b] = loglog_slope(x[ii], y[ii])[0]
    out = out[np.isfinite(out)]
    if len(out) < 2:
        return float("nan"), float("nan"), 0
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5)), len(out)
