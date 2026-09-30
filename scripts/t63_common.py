#!/usr/bin/env python3
"""
Task 63 -- shared machinery for the PAIRWISE readout.

ONE job, the same one t60_common.py and t61_common.py had: every subject is read through
an identical code path on identical pairs, so "scored the same way" is a property of the
code rather than a claim in the report.

WHY A PAIRWISE TARGET AT ALL.  Every probe in this project has asked the table for
per-city coordinates.  §58 (Task 62 Block D) concluded the consumed direction is
high-variance and high-gradient and that the probe reads 11x LESS of it than a random
subspace would -- the target is wrong, not the weighting.  The model was never trained to
answer "where is city i"; it was trained to answer "how far is i from j".  This module
asks the table that question.  Queued in §15 as the "bilinear probe" and never built.

THE READOUT.  With embedding rows FROZEN,

    d-hat(i,j) = a . e_i + a . e_j + e_i^T W e_j + c        (W symmetric 64x64)

fitted against log travel distance.  Free parameters: 64 (a) + 2080 (sym W) + 1 (c)
= 2,145 against ~600k fitted pairs, so per-pair memorisation is unavailable.  The count
is asserted in code (`n_params`) and reported beside `n_fit_pairs` in every cell, so the
memorisation argument is VISIBLE rather than asserted (standing requirement §7).

  Symmetry is not cosmetic: the feature map is symmetric in (i,j) by construction, so a
  pair contributes one row regardless of which city is named source.  That is the right
  object for "how far is i from j" and it halves the parameter count.

  FIT.  The model is LINEAR in its parameters -- a . e_i + a . e_j is linear in a, and
  e_i^T W e_j is linear in W -- so the whole thing is one ridge regression on the feature
  map phi(i,j) = [e_i + e_j ; vech_sym(e_i e_j^T + e_j e_i^T)/...], NOT an iterative fit.
  There is no optimiser to fail, and the fit-set R2 is exact.  §55's T3-50 linear cell
  (a test number off a FAILED fit) cannot recur here for the linear arm, but fit R2 is
  asserted and reported anyway because the rule is standing.

THE TARGET.  `log_dist` from the frozen t28_heldwin exam -- the subset-specific Dijkstra
label the model was ACTUALLY TRAINED ON.  This is deliberate and it matters:

  §51's audit (`t51_travelcheck.py`) measured `t43_globalD`, the global k-NN shortest
  path, against the real label at Spearman 0.948 overall but **0.77-0.90 WITHIN a
  distance band**.  Block B scores within bands, so at Block B's own resolution the
  global proxy is a materially different variable from the label.  Using the exam's own
  `log_dist` keeps the target identical to the training objective and removes that
  confound entirely.  `gc_km` (great-circle), also carried by the exam, is Block C1's
  alternative target.

  One consequence, stated rather than hidden: a pair that appears in more than one window
  can carry more than one label (the label is subset-specific).  Pairs are therefore
  aggregated to the MEAN log label before fitting, and the within-pair spread is reported
  (`label_sd_within_pair`) so the irreducible noise floor is visible.

TWO HOLDOUT DESIGNS, both required by the brief.

  pair_holdout  unseen pairs, BOTH cities present in the fit set.
  city_holdout  neither city present in the fit set (a held-out city BLOCK).

  The gap between them is the measurement.  §13's standing lesson (the "40 of 40"
  row, and the "largely interpolation" row: median held-out city 31 km from its nearest
  fitted city under random folds) is that a random split over a dense object measures
  interpolation.  If pair_holdout is high and city_holdout collapses, the readout is
  per-city role-learning, not metric structure -- and the brief pre-registers that
  reading.

  city_holdout is built by splitting CITIES, then keeping only pairs with BOTH endpoints
  on the held-out side.  It is NOT spatially blocked -- that is a different instrument
  (§54's `four_fit_one`) and a different question.  Stated so the scope is not misread.

BOOTSTRAP.  Over CITIES, not pairs.  Pairs sharing a city are not independent, so a pair
bootstrap would be anticonservative by roughly the degree factor -- the same argument
t61_common.window_bootstrap_slope makes for windows over pairs, and t60_probe.py for
cities over tokens.

SUBJECTS.  The brief's list, which is t60_common.SUBJECTS exactly: model x3, pair-MLP
null, T1, T3-50 trained, NLPIN-b trained, T6-frozen, T6-perm, untrained.  Read through
t53_common.Subject so the table is the same object every prior task scored.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

RUNS = ROOT / "runs"
OUT = RUNS / "sep18"
CACHE = ROOT / "data" / "cache"
SHARED = RUNS / "t46sp_shared"
FRAME = "cities_cities15000_wdedup_pop50000.parquet"
REGION_FILE = CACHE / "t43_region.npz"
REGION_SHA = "da1ccf45741825eb"
V_EXPECT = 9521
D_EMBED = 64
EVAL_WHICH = "heldwin"          # the frozen t28_heldwin exam, as the brief specifies

# subject -> (t53_common key, role).  The brief's Block A list, in its order.
SUBJECTS = {
    "model_seed0":      ("transformer_seed0", "subject: trained model, seed 0"),
    "model_seed1":      ("transformer_seed1", "subject: trained model, seed 1"),
    "model_seed2":      ("transformer_seed2", "subject: trained model, seed 2"),
    "pairmlp_null":     ("pairmlp_seed0", "parameter-matched set-blind null"),
    "T1_trained":       ("pinned_seed0", "T1 CEILING - perfect global linear frame, pinned"),
    "T3k50_trained":    ("t3k50_seed0", "T3-50 fragmented frame, charts ~547 km"),
    "NLPINb_trained":   ("nlpin_b_seed0", "NLPIN-b complete CURVED frame"),
    "T6frozen_trained": ("t6frozen_seed0", "T6 FLOOR - random table frozen whole (64/64)"),
    "T6perm_trained":   ("t6perm_seed0", "T6 floor - shuffled T1 frame, 3/64 pinned"),
    "untrained":        ("untrained", "untrained transformer (no learning)"),
}
ORDER = list(SUBJECTS)

# (trained-on, evaluated-on) for every cell.  Held as DATA so the report cannot omit it
# -- standing requirement §7, and t61_common.TRAINED_ON's convention.
TRAINED_ON = {
    "model_seed0": "t28 fresh-per-batch stream @ operating point",
    "model_seed1": "t28 fresh-per-batch stream @ operating point",
    "model_seed2": "t28 fresh-per-batch stream @ operating point",
    "pairmlp_null": "t28 fresh-per-batch stream @ operating point (set-blind)",
    "T1_trained": "t28 stream, embed pinned to T1 global linear frame (3/64)",
    "T3k50_trained": "t28 stream, embed pinned to T3 k=50 per-chart frame (3/64)",
    "NLPINb_trained": "t28 stream, embed pinned to NLPIN-b curved frame (3/64)",
    "T6frozen_trained": "t28 stream, embed frozen WHOLE to a random table (64/64)",
    "T6perm_trained": "t28 stream, embed pinned to a city-shuffled T1 frame (3/64)",
    "untrained": "NOT TRAINED (SetTransformer @ torch.manual_seed=12345)",
}
EVALUATED_ON = ("t28_heldwin (frozen held-out-window exam, 3,000 windows); readout fitted "
                "and scored on pairs drawn from that exam only")

# Block B separation bands, on TRUE separation.  The brief's five.
BANDS = [(0, 1000), (1000, 2000), (2000, 3000), (3000, 4500), (4500, np.inf)]


def band_label(lo, hi) -> str:
    return f"{int(lo)}-{'inf' if not np.isfinite(hi) else int(hi)}"


def sha16(a) -> str:
    if isinstance(a, (str, Path)):
        return hashlib.sha256(Path(a).read_bytes()).hexdigest()[:16]
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()[:16]


# --------------------------------------------------------------------------
# pairs from the frozen exam
# --------------------------------------------------------------------------

def load_pairs(which: str = EVAL_WHICH):
    """Every (source, destination) observation in the frozen exam, aggregated to
    unordered city pairs carrying the MEAN log label.

    Returns a dict with, per unique pair: the two city ids, mean log travel label, mean
    great-circle km, the number of observations, and the within-pair sd of the log label
    (the irreducible noise floor -- the label is subset-specific, so one pair seen in two
    windows can carry two different truths).
    """
    from swm.stream import corpus_from_packed, load_packed
    p = SHARED / f"eval_{which}.npz"
    packed = load_packed(p)
    c = corpus_from_packed(packed, {"n_cities": V_EXPECT})
    v = c.valid
    src = c.city_ids[np.arange(c.n_examples), c.source_pos]
    n_per = v.sum(1)
    S = np.repeat(src.astype(np.int64), n_per)
    D = c.city_ids[v].astype(np.int64)
    y = c.log_dist[v].astype(np.float64)
    gc = c.gc_km[v].astype(np.float64)
    ok = np.isfinite(y) & np.isfinite(gc) & (S != D)
    S, D, y, gc = S[ok], D[ok], y[ok], gc[ok]

    lo = np.minimum(S, D)
    hi = np.maximum(S, D)
    key = lo * V_EXPECT + hi
    order = np.argsort(key, kind="stable")
    key, lo, hi, y, gc = key[order], lo[order], hi[order], y[order], gc[order]
    uk, start = np.unique(key, return_index=True)
    cnt = np.diff(np.append(start, len(key)))

    ysum = np.add.reduceat(y, start)
    y2sum = np.add.reduceat(y * y, start)
    gcsum = np.add.reduceat(gc, start)
    ymean = ysum / cnt
    var = np.maximum(y2sum / cnt - ymean ** 2, 0.0)
    return {
        "i": lo[start].astype(np.int32),
        "j": hi[start].astype(np.int32),
        "y": ymean,                                  # mean log travel km
        "gc": gcsum / cnt,                           # mean great-circle km
        "n_obs": cnt.astype(np.int32),
        "y_sd_within": np.sqrt(var),
        "n_observations_total": int(len(y)),
        "n_examples": int(c.n_examples),
        "exam": {"path": str(p.relative_to(ROOT)), "sha256_16": sha16(p),
                 "which": which},
    }


# --------------------------------------------------------------------------
# the readout
# --------------------------------------------------------------------------

def _sym_index(d: int):
    """Upper-triangle index pairs (r<=c) for a symmetric d x d matrix."""
    r, c = np.triu_indices(d)
    return r, c


def features(E: np.ndarray, i: np.ndarray, j: np.ndarray, r=None, c=None):
    """phi(i,j) for the bilinear readout, symmetric in (i,j) BY CONSTRUCTION.

      linear block : e_i + e_j                                   (d columns)
      bilinear     : (e_i[r]*e_j[c] + e_i[c]*e_j[r]) for r<=c    (d(d+1)/2 columns)

    The off-diagonal doubling is the correct symmetrisation of e_i^T W e_j with W
    symmetric: the (r,c) and (c,r) entries of W are one parameter, and both products
    multiply it.  The diagonal r==c is therefore NOT doubled.
    """
    d = E.shape[1]
    if r is None:
        r, c = _sym_index(d)
    Ei, Ej = E[i], E[j]
    lin = Ei + Ej
    bil = Ei[:, r] * Ej[:, c] + Ei[:, c] * Ej[:, r]
    off = r != c
    bil[:, ~off] *= 0.5          # undo the double-count on the diagonal
    return np.hstack([lin, bil])


def n_params(d: int = D_EMBED) -> int:
    """Free parameters of the readout: a (d) + symmetric W (d(d+1)/2) + c (1)."""
    return d + d * (d + 1) // 2 + 1


def fit_bilinear(E, i_fit, j_fit, y_fit, alphas=(1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3)):
    """Ridge on the symmetric pair feature map, alpha by generalised cross-validation.

    Returns (predict_fn, diagnostics).  The readout is LINEAR in its parameters, so this
    is a closed-form fit -- there is no optimiser that can silently fail.  Fit R2 is
    computed on the fit rows and returned; the standing rule (a test number off a failed
    fit is void) is applied by the caller against `fit_r2`.
    """
    from sklearn.linear_model import RidgeCV
    from sklearn.preprocessing import StandardScaler
    r, c = _sym_index(E.shape[1])
    X = features(E, i_fit, j_fit, r, c)
    sc = StandardScaler().fit(X)
    m = RidgeCV(alphas=list(alphas))
    m.fit(sc.transform(X), y_fit)
    pf = m.predict(sc.transform(X))
    ss = ((y_fit - y_fit.mean()) ** 2).sum()
    fit_r2 = float(1.0 - ((y_fit - pf) ** 2).sum() / ss) if ss > 0 else float("nan")

    def predict(i_ev, j_ev):
        return m.predict(sc.transform(features(E, i_ev, j_ev, r, c)))

    return predict, {"fit_r2": fit_r2, "alpha": float(m.alpha_),
                     "n_params": n_params(E.shape[1]),
                     "n_fit_pairs": int(len(y_fit)),
                     "params_per_pair": float(n_params(E.shape[1]) / max(len(y_fit), 1))}


def fit_kernel(E, i_fit, j_fit, y_fit, n_anchor=3000, seed=63,
               alphas=(1e-2, 1e-1, 1.0, 1e1)):
    """The NONLINEAR arm: RBF on the concatenated pair, as the brief specifies.

    Reported ALONGSIDE and never as the headline -- §35.1's rule, restated in §13: a
    nonlinear reader's positive does not license a linear instrument's null.

    Nystroem on `n_anchor` anchors keeps this tractable at ~600k pairs; the concatenated
    feature is symmetrised as [e_i+e_j ; |e_i-e_j|] so the kernel sees the same object
    the bilinear arm does (a pair, not an ordered pair) rather than learning the
    convention by which one endpoint was listed first.
    """
    from sklearn.kernel_approximation import Nystroem
    from sklearn.linear_model import RidgeCV
    from sklearn.preprocessing import StandardScaler

    def raw(i, j):
        Ei, Ej = E[i], E[j]
        return np.hstack([Ei + Ej, np.abs(Ei - Ej)])

    Xf = raw(i_fit, j_fit)
    sc = StandardScaler().fit(Xf)
    Xf = sc.transform(Xf)
    ny = Nystroem(kernel="rbf", gamma=1.0 / Xf.shape[1], n_components=n_anchor,
                  random_state=seed)
    Zf = ny.fit_transform(Xf)
    m = RidgeCV(alphas=list(alphas))
    m.fit(Zf, y_fit)
    pf = m.predict(Zf)
    ss = ((y_fit - y_fit.mean()) ** 2).sum()
    fit_r2 = float(1.0 - ((y_fit - pf) ** 2).sum() / ss) if ss > 0 else float("nan")

    def predict(i_ev, j_ev):
        return m.predict(ny.transform(sc.transform(raw(i_ev, j_ev))))

    return predict, {"fit_r2": fit_r2, "alpha": float(m.alpha_),
                     "n_params": int(n_anchor + 1), "n_fit_pairs": int(len(y_fit)),
                     "params_per_pair": float((n_anchor + 1) / max(len(y_fit), 1))}


# --------------------------------------------------------------------------
# scoring
# --------------------------------------------------------------------------

def score(y_true_log, y_pred_log):
    """R2 on the log target (the fitted quantity) and median ABSOLUTE ERROR IN KM.

    The km error is computed by exponentiating both sides: the readout predicts a log
    distance, and the brief asks for "median absolute error in km on held-out pairs".
    """
    ss = ((y_true_log - y_true_log.mean()) ** 2).sum()
    r2 = float(1.0 - ((y_true_log - y_pred_log) ** 2).sum() / ss) if ss > 0 else float("nan")
    km_t, km_p = np.exp(y_true_log), np.exp(y_pred_log)
    return r2, float(np.median(np.abs(km_t - km_p)))


def city_bootstrap(i_ev, j_ev, y_true, y_pred, n_boot=300, seed=63):
    """95% CI over CITIES.  Pairs sharing a city are not independent; resampling pairs
    would be anticonservative by roughly the degree factor.  A city is drawn with
    replacement and every eval pair incident to it is taken."""
    rng = np.random.default_rng(seed)
    cities = np.unique(np.concatenate([i_ev, j_ev]))
    pos = {int(ccc): k for k, ccc in enumerate(cities)}
    inc = [[] for _ in cities]
    for k, (a, b) in enumerate(zip(i_ev, j_ev)):
        inc[pos[int(a)]].append(k)
        inc[pos[int(b)]].append(k)
    inc = [np.asarray(x, dtype=np.int64) for x in inc]
    out_r2, out_km = np.empty(n_boot), np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(cities), len(cities))
        ii = np.concatenate([inc[p] for p in pick]) if len(pick) else np.array([], int)
        if len(ii) < 10:
            out_r2[b] = out_km[b] = np.nan
            continue
        out_r2[b], out_km[b] = score(y_true[ii], y_pred[ii])
    ok = np.isfinite(out_r2)
    if ok.sum() < 2:
        return (float("nan"),) * 4
    return (float(np.percentile(out_r2[ok], 2.5)), float(np.percentile(out_r2[ok], 97.5)),
            float(np.percentile(out_km[ok], 2.5)), float(np.percentile(out_km[ok], 97.5)))


# --------------------------------------------------------------------------
# splits
# --------------------------------------------------------------------------

def make_splits(i, j, seed=63, frac_pair=0.2, frac_city=0.15):
    """The two holdout designs.  Returns index arrays into the pair table.

      pair_holdout : a random `frac_pair` of pairs whose BOTH endpoints appear in the
                     fit set (so the probe has seen each city's role from other pairs).
      city_holdout : hold out `frac_city` of CITIES; eval pairs are those with BOTH
                     endpoints held out.  Fit pairs are those with NEITHER endpoint held
                     out, so no held-out city contributes a gradient anywhere.

    The two designs share ONE fit set (pairs with both endpoints among fit cities, minus
    the pair-holdout draw), so the comparison is not confounded by fit-set size or
    composition.  That is the whole point of reporting the gap.
    """
    rng = np.random.default_rng(seed)
    cities = np.unique(np.concatenate([i, j]))
    n_hold = int(round(frac_city * len(cities)))
    held = np.zeros(V_EXPECT, dtype=bool)
    held[rng.choice(cities, n_hold, replace=False)] = True

    both_held = held[i] & held[j]
    neither = (~held[i]) & (~held[j])

    cand = np.nonzero(neither)[0]
    n_pair_ev = int(round(frac_pair * len(cand)))
    perm = rng.permutation(len(cand))
    pair_ev = cand[perm[:n_pair_ev]]
    fit = cand[perm[n_pair_ev:]]
    city_ev = np.nonzero(both_held)[0]
    return {"fit": fit, "pair_holdout": pair_ev, "city_holdout": city_ev,
            "held_cities": np.nonzero(held)[0],
            "n_cities_total": int(len(cities)), "n_cities_held": int(n_hold),
            "seed": int(seed), "frac_pair": frac_pair, "frac_city": frac_city}


def load_table(key: str):
    """The subject's embedding table, through t53_common.Subject -- the same object
    every prior task scored.  Returns (E float64, provenance dict)."""
    import t53_common as C
    s = C.Subject(key, device="cpu")
    return s.table.copy(), dict(s.prov)
