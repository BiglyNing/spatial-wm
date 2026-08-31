"""
Probes on the embedding table -- §7.2, stage 1 (context-independent sites).

The question: the model was supervised on distances and never on coordinates, so if a
city's position can be read out of its embedding row, the model built that arrangement
itself.

Three things about this file are deliberate, and each exists because the obvious version
of the experiment proves nothing.

**Disjoint fit/eval cities are mandatory, not optional.** Each city owns exactly one row,
and there are 800 of them. A linear reader (16 -> 3, ~51 parameters) physically cannot
memorise 800 arbitrary coordinates, but the matched MLP reader can, trivially. Since the
reported quantity is the *gap* between the two readers, and the MLP is the one able to
cheat, the disjoint split is the only thing that makes that gap mean anything. Every
entry point here takes folds over cities and refuses to score a city it fitted on.

**Random city folds get weaker as the vocabulary grows.** A held-out city sits ~100 km
from its nearest fitted neighbour at V=800, and ~38 km at V=5000, so a reader can score
well by interpolating between neighbours without any global frame existing. `city_folds`
is the ordinary control; `blocked_folds` holds out whole spatial regions and asks the
harder question -- is this one coherent map, or locally-fitted patches?

**No Procrustes at eval time.** §7.2 inherits "Procrustes with scaling before scoring
coordinate targets" from §7.1, where it is right: an *unsupervised* reconstruction is
defined only up to rotation, reflection and scale. A *supervised* reader already emits
coordinates in the target frame, so fitting a rotation and scale on the eval split would
use eval labels to undo the reader's own shrinkage and inflate the score. Alignment, if
wanted, is fitted on the fit split and applied -- `align_from_fit` does exactly that.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict

import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import RidgeCV
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler

EARTH_R_KM = 6371.0088


# --------------------------------------------------------------------------
# Folds over cities
# --------------------------------------------------------------------------

def city_folds(n: int, k: int = 5, seed: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Rotate the held-out group through every city, so each is evaluated exactly once and
    the estimate is not hostage to a single draw. With only 800 cities this matters:
    one 640/160 split leaves 160 points to fit a 3D judgement on.
    """
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    out = []
    for f in range(k):
        ev = order[f::k]
        out.append((np.setdiff1d(order, ev), np.sort(ev)))
    return out


def blocked_folds(xyz: np.ndarray, k: int = 5,
                  seed: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Hold out whole spatial regions (k-means on true position) instead of scattered
    cities. A reader that has merely learned to interpolate between close neighbours
    fails here; one that has recovered a global frame does not.
    """
    lab = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(xyz)
    return [(np.nonzero(lab != f)[0], np.nonzero(lab == f)[0]) for f in range(k)]


# --------------------------------------------------------------------------
# Readers
# --------------------------------------------------------------------------

# Matched *training effort*, not matched parameter count. Parameter-matching an MLP to a
# ~51-parameter linear reader makes it a linear reader; the point of the pair is that the
# MLP has more capacity, and the controls -- disjoint cities plus the shuffled-label task
# -- are what keep the comparison honest.
_RIDGE_ALPHAS = np.logspace(-3, 4, 24)
_MLP_KW = dict(hidden_layer_sizes=(128, 128), activation="relu", alpha=1e-3,
               max_iter=3000, early_stopping=True, n_iter_no_change=25,
               learning_rate_init=3e-3)


def _fit_model(x_fit, y_fit, task: str, reader: str, seed: int):
    """Standardiser + fitted reader. Split out of `_fit_predict` (Task 45 §35) so the
    orientation diagnostic can look at the *weights* of the same estimator that produced
    the scores, rather than re-specifying it and hoping the two stay in step. The
    operations, their order and the RNG use are unchanged; `_fit_predict` is now a
    two-line wrapper over this and returns bit-identical predictions."""
    sc = StandardScaler().fit(x_fit)
    xf = sc.transform(x_fit)
    if task == "regression":
        m = (RidgeCV(alphas=_RIDGE_ALPHAS) if reader == "linear"
             else MLPRegressor(random_state=seed, **_MLP_KW))
    else:
        from sklearn.linear_model import LogisticRegression
        m = (LogisticRegression(max_iter=2000, C=1.0)
             if reader == "linear" else MLPClassifier(random_state=seed, **_MLP_KW))
    m.fit(xf, y_fit)
    return sc, m


def _fit_predict(x_fit, y_fit, x_ev, task: str, reader: str, seed: int):
    sc, m = _fit_model(x_fit, y_fit, task, reader, seed)
    return m.predict(sc.transform(x_ev))


def relative_rotation_deg(w_u: np.ndarray, w_v: np.ndarray) -> float:
    """
    Rotation angle, in degrees, between two regions' probe solutions.

    This is the orientation question, and principal angles do NOT answer it: the column
    space of a probe's weight matrix is invariant to right-multiplication by a rotation,
    which is exactly the chart-reorientation the transfer test is about. Calibrated on
    the Task 45 ladder, T3 -- independent random rotation per region -- has the same
    principal angles as T1's single global frame (23.5 deg against 25.6 deg), so that
    statistic is blind to the effect by construction.

    Here the 3x3 frame change A is solved for directly (`w_u @ A ~ w_v`), its orthogonal
    polar factor is taken, and the geodesic angle of that rotation is reported. Both
    weight matrices must be in RAW input coordinates, not standardised ones, or the
    per-region scalers contribute a spurious rotation. No eval label enters this.
    """
    a, *_ = np.linalg.lstsq(w_u, w_v, rcond=None)
    u, _, vt = np.linalg.svd(a)
    r = u @ vt
    if np.linalg.det(r) < 0:
        vt[-1] *= -1
        r = u @ vt
    return float(np.degrees(np.arccos(np.clip((np.trace(r) - 1.0) / 2.0, -1.0, 1.0))))


def linear_probe_W(x_fit, y_fit, seed: int = 0, raw: bool = False) -> np.ndarray:
    """The linear reader's weight matrix (d x 3), in standardised input coordinates.

    Diagnostic only, and deliberately label-clean: it is fitted on a region's own cities
    and never sees another region's labels. Comparing two regions' W column spaces asks
    whether the two charts are read off the *same axes* of embedding space -- the
    orientation half of a transfer failure, separated from the offset half."""
    sc, m = _fit_model(x_fit, y_fit, "regression", "linear", seed)
    w = np.asarray(m.coef_).T
    if raw:
        # y = coef @ (x - mu)/sigma, so the weight on the raw input is coef/sigma. The
        # frame comparison has to be done here: each region standardises on its own
        # cities, and leaving that in makes two identical charts look rotated.
        return w / np.maximum(1e-12, sc.scale_).reshape(-1, 1)
    return w


def principal_angles_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Principal angles, in degrees, between the column spaces of two tall matrices.

    0 deg on every angle => the two probes read position out of the same subspace and
    disagree only about the map within it. 90 deg => they use unrelated directions."""
    qa = np.linalg.qr(a)[0]
    qb = np.linalg.qr(b)[0]
    s = np.linalg.svd(qa.T @ qb, compute_uv=False)
    return np.degrees(np.arccos(np.clip(s, -1.0, 1.0)))


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------

def _r2(y, p) -> float:
    ss_res = float(((y - p) ** 2).sum())
    ss_tot = float(((y - y.mean(axis=0)) ** 2).sum())
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def km_error(pred_xyz: np.ndarray, true_xyz: np.ndarray) -> np.ndarray:
    """Great-circle error in km, after projecting the prediction back to the sphere.
    The interpretable figure §7.2 asks for alongside R^2."""
    p = pred_xyz / np.maximum(1e-12, np.linalg.norm(pred_xyz, axis=1, keepdims=True))
    t = true_xyz / np.maximum(1e-12, np.linalg.norm(true_xyz, axis=1, keepdims=True))
    return np.arccos(np.clip((p * t).sum(axis=1), -1.0, 1.0)) * EARTH_R_KM


def balanced_accuracy(y, p) -> float:
    """Per-class recall, averaged. Raw accuracy is useless here: 75% of the 800 cities
    sit on one landmass, so 'always Afro-Eurasia' would score 75%."""
    accs = [float((p[y == c] == c).mean()) for c in np.unique(y) if (y == c).any()]
    return float(np.mean(accs)) if accs else float("nan")


def align_from_fit(pred_fit, true_fit, pred_ev):
    """Similarity transform (rotation + uniform scale + translation) estimated on the FIT
    split only, then applied to the eval predictions. Never estimated on eval."""
    pm, tm = pred_fit.mean(0), true_fit.mean(0)
    p0, t0 = pred_fit - pm, true_fit - tm
    u, s, vt = np.linalg.svd(p0.T @ t0)
    r = u @ vt
    if np.linalg.det(r) < 0:
        vt[-1] *= -1
        r = u @ vt
    scale = s.sum() / max(1e-12, (p0 ** 2).sum())
    return (pred_ev - pm) @ r * scale + tm


# --------------------------------------------------------------------------
# One target, both readers, with controls
# --------------------------------------------------------------------------

@dataclass
class ProbeResult:
    target: str
    model: str
    split: str
    task: str
    linear: float = float("nan")
    mlp: float = float("nan")
    linear_shuffled: float = float("nan")
    mlp_shuffled: float = float("nan")
    km_median: float = float("nan")
    km_p90: float = float("nan")
    n_eval: int = 0
    per_city_km: np.ndarray | None = field(default=None, repr=False)

    @property
    def gap(self) -> float:
        """MLP minus linear. Small => the information sits in plain view. Large => the
        reader supplied the computation and we have learned about the reader."""
        return self.mlp - self.linear

    def as_dict(self) -> dict:
        d = asdict(self)
        d.pop("per_city_km")
        d["gap"] = self.gap
        d["linear_selectivity"] = self.linear - self.linear_shuffled
        d["mlp_selectivity"] = self.mlp - self.mlp_shuffled
        return d


def run_probe(x: np.ndarray, y: np.ndarray, folds, target: str, model: str,
              split: str, task: str = "regression", seed: int = 0) -> ProbeResult:
    """
    Fit both readers on each fold's fit cities, score on its held-out cities, and repeat
    the whole thing against shuffled labels so the difference (selectivity) says whether
    a score reflects the model or merely the reader's capacity.
    """
    rng = np.random.default_rng(seed)
    y_shuf = y[rng.permutation(len(y))]

    preds = {r: np.empty_like(y, dtype=float) for r in ("linear", "mlp")}
    preds_s = {r: np.empty_like(y, dtype=float) for r in ("linear", "mlp")}
    seen = np.zeros(len(y), dtype=bool)
    for fit_i, ev_i in folds:
        seen[ev_i] = True
        for r in ("linear", "mlp"):
            preds[r][ev_i] = _fit_predict(x[fit_i], y[fit_i], x[ev_i], task, r, seed)
            preds_s[r][ev_i] = _fit_predict(x[fit_i], y_shuf[fit_i], x[ev_i],
                                            task, r, seed)
    assert seen.all(), "every city must be evaluated exactly once"

    res = ProbeResult(target=target, model=model, split=split, task=task,
                      n_eval=int(len(y)))
    if task == "regression":
        res.linear, res.mlp = _r2(y, preds["linear"]), _r2(y, preds["mlp"])
        res.linear_shuffled = _r2(y, preds_s["linear"])
        res.mlp_shuffled = _r2(y, preds_s["mlp"])
        if y.ndim == 2 and y.shape[1] == 3:
            km = km_error(preds["linear"], y)
            res.km_median, res.km_p90 = float(np.median(km)), float(np.percentile(km, 90))
            res.per_city_km = km
    else:
        res.linear = balanced_accuracy(y, preds["linear"])
        res.mlp = balanced_accuracy(y, preds["mlp"])
        res.linear_shuffled = balanced_accuracy(y, preds_s["linear"])
        res.mlp_shuffled = balanced_accuracy(y, preds_s["mlp"])
    return res


# --------------------------------------------------------------------------
# The two measurements that actually separate the models
# --------------------------------------------------------------------------

def detour_coupling(per_city_km: np.ndarray, mean_detour: np.ndarray) -> dict:
    """
    Does a model's positional error track how much routes to that city bend?

    A set-blind model holds exactly one distance per city pair, so whatever map it has
    must bake in the *average* detour -- and detours are not isotropic: they are large
    across bays and in sparse regions. Its positional error should therefore be
    systematically worse where detours are large. A model that has separated "where
    things are" from "how the route bends" has no such coupling.

    This is the discriminating measurement. Two readers scoring 0.9 tell you nothing;
    two readers whose errors couple differently to detour tell you which model factored
    the problem.
    """
    from scipy.stats import spearmanr
    ok = np.isfinite(per_city_km) & np.isfinite(mean_detour)
    if ok.sum() < 10:
        return {"rho": float("nan"), "n": int(ok.sum())}
    rho = spearmanr(per_city_km[ok], mean_detour[ok])
    hi = mean_detour >= np.median(mean_detour[ok])
    return {"rho": float(rho.statistic), "p": float(rho.pvalue), "n": int(ok.sum()),
            "km_high_detour": float(np.median(per_city_km[ok & hi])),
            "km_low_detour": float(np.median(per_city_km[ok & ~hi]))}


def same_landmass_pairs(x: np.ndarray, landmass: np.ndarray, xyz: np.ndarray,
                        folds, max_km: float = 1500.0, seed: int = 0,
                        max_pairs: int = 40_000) -> dict:
    """
    Among cities that are *close together in reality*, can the embedding tell
    same-landmass from different-landmass?

    The categorical landmass target is 75% one class, so plain accuracy is
    uninformative. This pairwise form is immune to that, and it asks the question we
    actually care about: Fukuoka and Hiroshima are 280 km apart with water between them;
    does the model's arrangement know? True distance is included as a baseline reader,
    because different-landmass pairs are also, on average, slightly farther apart -- and
    without that control the result would just be rediscovering distance.
    """
    from sklearn.linear_model import LogisticRegression
    d_km = np.arccos(np.clip(xyz @ xyz.T, -1, 1)) * EARTH_R_KM
    iu, ju = np.triu_indices(len(xyz), k=1)
    keep = d_km[iu, ju] <= max_km
    iu, ju = iu[keep], ju[keep]
    if len(iu) > max_pairs:
        sel = np.random.default_rng(seed).choice(len(iu), max_pairs, replace=False)
        iu, ju = iu[sel], ju[sel]
    y = (landmass[iu] == landmass[ju]).astype(int)
    if len(np.unique(y)) < 2:
        return {"n_pairs": int(len(y)), "note": "one class only"}

    # a pair is held out only if BOTH its cities are held out, so no city leaks across
    emb_acc, dist_acc = [], []
    for fit_i, ev_i in folds:
        fm, em = np.isin(iu, fit_i) & np.isin(ju, fit_i), np.isin(iu, ev_i) & np.isin(ju, ev_i)
        if em.sum() < 20 or len(np.unique(y[fm])) < 2 or len(np.unique(y[em])) < 2:
            continue
        f_emb = np.abs(x[iu] - x[ju])
        sc = StandardScaler().fit(f_emb[fm])
        m = LogisticRegression(max_iter=2000).fit(sc.transform(f_emb[fm]), y[fm])
        emb_acc.append(balanced_accuracy(y[em], m.predict(sc.transform(f_emb[em]))))

        f_d = d_km[iu, ju][:, None]
        m2 = LogisticRegression(max_iter=2000).fit(f_d[fm], y[fm])
        dist_acc.append(balanced_accuracy(y[em], m2.predict(f_d[em])))

    return {"n_pairs": int(len(y)), "same_frac": float(y.mean()),
            "embedding_balanced_acc": float(np.mean(emb_acc)) if emb_acc else float("nan"),
            "true_distance_balanced_acc": float(np.mean(dist_acc)) if dist_acc else float("nan"),
            "n_folds_used": len(emb_acc)}


def locality_curve(emb: np.ndarray, xyz: np.ndarray, co_occur: np.ndarray | None = None,
                   bands=((0, 1000), (1000, 2500), (2500, 5000),
                          (5000, 10000), (10000, 20100))) -> dict:
    """
    Does the embedding's geometry hold *locally* but not globally?

    This is the measurement that explains an otherwise baffling probe result. A position
    probe scores near zero over all 800 cities, yet the model answers ordering questions
    at 74.7%. Both are true because the arrangement is faithful only over short ranges:
    nothing in the corpus ever asks the model to compare two cities from different
    windows, so no pressure ever builds a single global frame. Reporting a global R^2
    alone would call that a failure; it is really a property of the task.

    Returns Spearman correlation between embedding distance and true great-circle
    distance, split by true separation, and separately for pairs that ever co-occurred in
    a training subset versus pairs that never did.
    """
    from scipy.stats import spearmanr
    n = len(xyz)
    true_km = np.arccos(np.clip(xyz @ xyz.T, -1.0, 1.0)) * EARTH_R_KM
    emb_d = np.linalg.norm(emb[:, None, :] - emb[None, :, :], axis=-1)
    iu, ju = np.triu_indices(n, k=1)
    t, d = true_km[iu, ju], emb_d[iu, ju]

    out = {"overall_spearman": float(spearmanr(d, t).statistic), "bands": []}
    for lo, hi in bands:
        m = (t >= lo) & (t < hi)
        if m.sum() < 50:
            continue
        out["bands"].append({"lo_km": lo, "hi_km": hi, "n": int(m.sum()),
                             "spearman": float(spearmanr(d[m], t[m]).statistic)})
    if co_occur is not None:
        s = co_occur[iu, ju]
        out["co_occurring"] = {"n": int(s.sum()),
                               "spearman": float(spearmanr(d[s], t[s]).statistic)}
        out["never_co_occurring"] = {"n": int((~s).sum()),
                                     "spearman": float(spearmanr(d[~s], t[~s]).statistic)}
    return out


def co_occurrence_matrix(corpus) -> np.ndarray:
    """[n_cities, n_cities] True where two cities ever appeared in the same subset --
    i.e. where the model was ever given the chance to relate them."""
    n = corpus.n_cities
    co = np.zeros((n, n), dtype=bool)
    for e in range(corpus.n_examples):
        ids = corpus.city_ids[e][corpus.city_ids[e] >= 0]
        co[np.ix_(ids, ids)] = True
    np.fill_diagonal(co, False)
    return co
