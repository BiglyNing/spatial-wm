#!/usr/bin/env python3
"""
Task 60 -- shared machinery for the depth curve.

ONE job: hand Block A and Block B the SAME activation sites, the SAME targets and the
SAME reader ladder for every named subject, so "scored through the identical code path"
is a property of the code rather than a claim in the report.

SITES. `SetTransformer.hidden_states` returns the residual stream after every layer
INCLUDING layer 0 (the embedding, already projected to d_model=128). So the seven sites
are `embedding, L1..L6` -- the brief's "not just L4".

MATCHED BUDGET. §11a's correction: the pair MLP's hidden layers are 742-dimensional
against the transformer's 128, and probing a 742-d input with the same fit budget is not
the like-for-like comparison the contrast needs -- it produced a control that scored
BELOW its own linear row, the signature of a failed fit rather than absent information.
Every site wider than 128 is therefore PCA'd to 128 (fitted on the FIT tokens only, then
applied to eval tokens -- fitting the PCA on all tokens would leak eval into fit).

TARGET. `pos_vs_setmean` = xyz[token] - mean(xyz over the whole set), the
centroid-subtracted target §11 calls "the honest column". Set identity is constant
within a set, so set composition cannot help. `position_xyz` (absolute) is carried
alongside ONLY to quantify the leakage the centroid subtraction removes.

READERS. "linear" = RidgeCV, "mlp" = MLPRegressor, both exactly `swm.probes._fit_model`,
which is the estimator every prior probe number in this project came from.
"""
from __future__ import annotations

import hashlib, json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

EXAMPLES = ROOT / "data" / "examples"
CACHE = ROOT / "data" / "cache"
RUNS = ROOT / "runs"
OUT = RUNS / "sep13"
ACTS = OUT / "t60_acts"

FRAME = "cities_cities15000_wdedup_pop50000.parquet"
V_EXPECT = 9521
EVAL_TAG = "t28_heldwin"        # frozen held-out-window eval set at the operating point
UNTRAINED_SEED = 12345          # t58_common.get_table("ck_untrained") uses R_SEED

# (subject -> run directory or constructor).  Block A subjects first, then Block B's
# calibration ladder.  Both blocks read this one table, which is what makes "identical
# code path" checkable rather than asserted.
SUBJECTS = {
    # --- Block A ---------------------------------------------------------------
    "model_seed0":   {"kind": "transformer", "dir": "t39_d64_transformer_seed0",
                      "block": "A", "role": "trained model"},
    "model_seed1":   {"kind": "transformer", "dir": "t39_d64_transformer_seed1",
                      "block": "A", "role": "trained model"},
    "model_seed2":   {"kind": "transformer", "dir": "t39_d64_transformer_seed2",
                      "block": "A", "role": "trained model"},
    "pairmlp_null":  {"kind": "pairmlp",     "dir": "t39_d64_pairmlp_seed0",
                      "block": "A", "role": "parameter-matched set-blind null"},
    "untrained":     {"kind": "untrained",   "dir": "t39_d64_transformer_seed0",
                      "block": "A", "role": "untrained transformer (mixing, no learning)"},
    # --- Block B: the calibration ladder ---------------------------------------
    "T1_trained":    {"kind": "transformer", "dir": "t46sp_transformer_seed0",
                      "block": "B", "role": "T1 ceiling - perfect global linear frame, pinned"},
    "T3k50_trained": {"kind": "transformer", "dir": "t59_T3k50_transformer_seed0",
                      "block": "B", "role": "T3-50 fragmented frame, charts ~547 km"},
    "NLPINb_trained": {"kind": "transformer", "dir": "t57_NLPINb_transformer_seed0",
                      "block": "B", "role": "NLPIN-b complete curved frame"},
    "T6frozen_trained": {"kind": "transformer", "dir": "t60_T6frozen_transformer_seed0",
                      "block": "B", "role": "T6 floor - random table frozen WHOLE (64/64)"},
    "T6perm_trained": {"kind": "transformer", "dir": "t60_T6perm_transformer_seed0",
                      "block": "B", "role": "T6 floor - shuffled T1 frame, 3/64 pinned (ladder-matched)"},
}


def sha16(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()[:16]


def load_eval_corpus():
    from swm.dataset import load_corpus
    from swm.cities import load_for_corpus
    corpus = load_corpus(EXAMPLES / EVAL_TAG)
    idx = load_for_corpus(corpus.meta, CACHE)
    if idx.n != V_EXPECT:
        raise SystemExit(f"V={idx.n}, expected {V_EXPECT}")
    return corpus, idx


def site_names(kind: str, n_sites: int) -> list[str]:
    if kind == "pairmlp":
        return ["input(e_src|e_dst)"] + [f"h{i}" for i in range(1, n_sites)]
    return ["embedding"] + [f"L{i}" for i in range(1, n_sites)]


def build_targets(xyz, cid, sid, tok_ex, corpus):
    """The centroid-subtracted target, the absolute one, and the two leakage features."""
    set_mean = np.zeros((len(cid), 3))
    other_mean = np.zeros((len(cid), 3))
    sm = {}
    for ei in np.unique(tok_ex):
        m = corpus.city_ids[ei]
        m = m[m >= 0]
        sm[ei] = xyz[m].sum(0), len(m)
    for i, ei in enumerate(tok_ex):
        tot, k = sm[ei]
        set_mean[i] = tot / k
        other_mean[i] = (tot - xyz[cid[i]]) / (k - 1)
    return {
        "pos_vs_setmean": xyz[cid] - set_mean,      # THE honest target
        "position_xyz": xyz[cid],                   # absolute, for the leakage column
        "source_rel_xyz": xyz[cid] - xyz[sid],      # Block C's separability target
    }, set_mean, other_mean
