"""
Reconstruction from distances, and the handling of *unreachable* positions (§7.1).

This module exists mainly to make one decision explicit and enforce it in code.

**The problem.** 29% of destination slots in accepted examples are unreachable from
their source. They are stored as `log_dist = NaN` with `valid = False` and masked out of
the loss -- but the token is still visible to attention and the shared readout head
still emits a number there. Measured on `main` with the pilot model, that number
averages ~2,600 km against a ground truth of infinity: pure unsupervised extrapolation.

A behavioural reconstruction (§7.1.4) assembles the full predicted distance matrix by
running the frozen model once per source. If it simply reads the head everywhere, ~29%
of the matrix is invented, and MDS on it returns a silently distorted arrangement -- no
error, no warning, just a wrong map. The same applies to the triangle-inequality
violation rate and the path-recovery test, both of which assume finite distances.

**The decision, implemented here.** The *default* is `strategy="component"`: restrict the
reconstruction to the connected component of the subset graph that contains the source,
and report the excluded fraction. Rationale -- an unreachable pair's true distance is not
*missing*, it is *infinite*. Two cities in different components have no distance to be
embedded, so the relative placement of the components is unidentifiable and any
arrangement containing both is arbitrary in exactly that degree of freedom. Restricting
to one component yields a complete submatrix on which MDS, Isomap, triangle-inequality
counting and path recovery all run unmodified and mean what they normally mean.

`strategy="weighted"` is the alternative the handoff names: keep every city and carry an
explicit missing-entry mask into a weighted SMACOF that supports it (`weighted_smacof`).
It is retained because residual missingness can arise for reasons other than
disconnection -- a partially observed behavioural matrix, a subsample of sources -- and
because the choice should stay reversible. It does *not* make cross-component distances
meaningful; it only declines to invent them.

Either way an `ExclusionReport` is returned and must be quoted alongside any
reconstruction result. A reconstruction that does not state what it dropped is not
interpretable.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from .dataset import Corpus


# --------------------------------------------------------------------------
# What the head does where nothing supervised it
# --------------------------------------------------------------------------

def unreachable_readout_stats(pred: np.ndarray | None, corpus: Corpus) -> dict:
    """
    Quantify the extrapolation described in the module docstring.

    `pred` is the [E, n_max] matrix of predicted *log* km (as returned by
    `train.predict_corpus`), or None for the corpus-side counts alone. Returns the share
    of destination slots that are unreachable, the share of examples containing at least
    one, and what the head emits on them -- in km, because "the model places these
    ~2,600 km apart when the truth is infinity" is the interpretable form.
    """
    real = corpus.pad_mask()
    dest = real & ~corpus.source_mask()
    unreach = dest & ~corpus.valid

    out = {
        "n_destination_slots": int(dest.sum()),
        "n_unreachable": int(unreach.sum()),
        "unreachable_frac": float(unreach.sum() / max(1, dest.sum())),
        "examples_with_any_unreachable": float(unreach.any(axis=1).mean()),
    }
    if pred is not None and unreach.any():
        km = np.exp(pred[unreach])
        km = km[np.isfinite(km)]
        if km.size:
            out["readout_km"] = {"mean": float(km.mean()),
                                 "median": float(np.median(km)),
                                 "p10": float(np.percentile(km, 10)),
                                 "p90": float(np.percentile(km, 90))}
            lab = np.exp(corpus.log_dist[corpus.valid])
            out["labelled_km_mean"] = float(lab[np.isfinite(lab)].mean())
    return out


# --------------------------------------------------------------------------
# Missing-entry bookkeeping
# --------------------------------------------------------------------------

@dataclass
class ExclusionReport:
    """
    What a reconstruction dropped, and why. Returned by every entry point here; §7.1
    must quote `excluded_frac` next to any reconstruction number.
    """
    strategy: str
    n_total: int
    n_kept: int
    n_components: int
    entry_missing_frac_before: float
    entry_missing_frac_after: float

    @property
    def excluded_frac(self) -> float:
        return 1.0 - self.n_kept / max(1, self.n_total)

    def as_dict(self) -> dict:
        d = asdict(self)
        d["excluded_frac"] = self.excluded_frac
        return d


def finite_entry_mask(d: np.ndarray) -> np.ndarray:
    """[n, n] True where the distance is a usable finite number (NaN and inf are not)."""
    return np.isfinite(d)


def component_labels(finite: np.ndarray) -> np.ndarray:
    """
    Connected components of the "has a finite distance" relation.

    `finite` need not be symmetric (a behavioural matrix is not); the relation is
    symmetrized first, since reachability in the true undirected graph is.
    """
    sym = (finite | finite.T).copy()
    np.fill_diagonal(sym, False)
    _, labels = connected_components(csr_matrix(sym), directed=False)
    return labels


def keep_component(finite: np.ndarray, source: int | None = None) -> np.ndarray:
    """
    Index array of the component to reconstruct: the one containing `source` if given
    (the corpus only ever labels distances *from* the source, so that is the component
    the data describes), otherwise the largest.
    """
    labels = component_labels(finite)
    if source is not None:
        want = labels[source]
    else:
        want = int(np.bincount(labels).argmax())
    return np.nonzero(labels == want)[0]


def symmetrize(d: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Average d[i,j] with d[j,i], and report the mean relative asymmetry as a diagnostic.

    The true graph is undirected, so *all* asymmetry in a behavioural matrix is model
    error. Only entries finite in both directions contribute to the asymmetry figure: an
    entry finite one way and infinite the other is a reachability disagreement, not an
    asymmetry. Entries finite in exactly one direction keep that value; entries missing
    both ways stay missing.
    """
    d = np.asarray(d, dtype=np.float64)
    finite = finite_entry_mask(d)
    cnt = finite.astype(np.float64) + finite.T.astype(np.float64)
    tot = np.where(finite, d, 0.0) + np.where(finite.T, d.T, 0.0)
    sym = np.where(cnt > 0, tot / np.maximum(cnt, 1.0), np.nan)
    np.fill_diagonal(sym, 0.0)

    both = finite & finite.T
    np.fill_diagonal(both, False)
    if both.any():
        a, b = d[both], d.T[both]
        asym = float(np.mean(np.abs(a - b) / np.maximum(1e-9, 0.5 * (a + b))))
    else:
        asym = float("nan")
    return sym, asym


# --------------------------------------------------------------------------
# MDS that tolerates missing entries
# --------------------------------------------------------------------------

def classical_mds(d: np.ndarray, n_dims: int = 3) -> np.ndarray:
    """Torgerson scaling. Requires a complete matrix; used as the SMACOF init."""
    n = len(d)
    j = np.eye(n) - np.ones((n, n)) / n
    b = -0.5 * j @ (d ** 2) @ j
    w, v = np.linalg.eigh(b)
    order = np.argsort(w)[::-1][:n_dims]
    lam = np.clip(w[order], 0.0, None)
    return v[:, order] * np.sqrt(lam)


def weighted_smacof(d: np.ndarray, w: np.ndarray, n_dims: int = 3,
                    n_iter: int = 300, tol: float = 1e-7,
                    seed: int = 0) -> tuple[np.ndarray, float]:
    """
    SMACOF with per-entry weights -- the MDS that supports an explicit missing-entry
    mask. Set `w[i, j] = 0` wherever `d[i, j]` is unknown and those entries contribute
    nothing, rather than being imputed.

    Returns (coords [n, n_dims], normalized stress-1 over the weighted entries).

    Majorization step (de Leeuw): X <- V^+ B(X) X, with
      V    = diag(sum_j w_ij) - W
      B_ij = -w_ij d_ij / ||x_i - x_j||   (i != j; zero where the pair coincides)
      B_ii = -sum_{j != i} B_ij
    V is singular by construction -- a constant shift of X costs nothing -- hence the
    pseudo-inverse. n is at most a few hundred here, so the dense pinv is not worth
    avoiding.
    """
    d = np.asarray(d, dtype=np.float64).copy()
    w = np.asarray(w, dtype=np.float64).copy()
    n = len(d)
    if n < 2:
        return np.zeros((n, n_dims)), 0.0
    np.fill_diagonal(w, 0.0)
    w[~np.isfinite(d)] = 0.0
    d = np.where(np.isfinite(d), d, 0.0)

    # Init: classical MDS with the unobserved entries filled at the observed mean. The
    # fill affects the starting point only -- the objective never sees those entries.
    obs = w > 0
    fill = float(d[obs].mean()) if obs.any() else 1.0
    d_init = np.where(obs, d, fill)
    np.fill_diagonal(d_init, 0.0)
    d_init = 0.5 * (d_init + d_init.T)
    x = classical_mds(d_init, n_dims)
    if x.shape[1] < n_dims:                       # degenerate spectrum
        x = np.pad(x, ((0, 0), (0, n_dims - x.shape[1])))
    rng = np.random.default_rng(seed)
    x = x + rng.normal(scale=1e-6 * (np.abs(x).max() + 1.0), size=x.shape)

    v_pinv = np.linalg.pinv(np.diag(w.sum(axis=1)) - w)

    def stress(coords):
        dist = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
        den = float((w * d ** 2).sum())
        return float((w * (dist - d) ** 2).sum()) / den if den > 0 else 0.0

    prev = stress(x)
    for _ in range(n_iter):
        dist = np.linalg.norm(x[:, None, :] - x[None, :, :], axis=-1)
        safe = np.where(dist > 1e-12, dist, 1.0)
        b = -np.where(dist > 1e-12, w * d / safe, 0.0)
        np.fill_diagonal(b, 0.0)
        np.fill_diagonal(b, -b.sum(axis=1))
        x = v_pinv @ (b @ x)
        cur = stress(x)
        if abs(prev - cur) < tol:
            prev = cur
            break
        prev = cur
    return x, float(np.sqrt(max(prev, 0.0)))


# --------------------------------------------------------------------------
# The entry point §7.1 should call
# --------------------------------------------------------------------------

def reconstruct(d: np.ndarray, n_dims: int = 3, strategy: str = "component",
                source: int | None = None, seed: int = 0):
    """
    Embed a (possibly incomplete) distance matrix in `n_dims` without inventing any
    entry that is not there.

    Returns (coords, kept_index, stress, ExclusionReport). `coords` and `kept_index`
    line up: `kept_index[i]` is the row of `d` that `coords[i]` reconstructs. Under
    `strategy="component"` the excluded rows get *no* coordinates -- deliberately, since
    the data does not constrain them.
    """
    d = np.asarray(d, dtype=np.float64)
    n = len(d)
    sym, _ = symmetrize(d)
    finite = finite_entry_mask(sym)
    off = ~np.eye(n, dtype=bool)
    missing_before = float((~finite & off).sum() / max(1, off.sum()))
    n_comp = int(component_labels(finite).max() + 1) if n else 0

    if strategy == "component":
        keep = keep_component(finite, source)
    elif strategy == "weighted":
        keep = np.arange(n)
    else:
        raise ValueError(f"unknown strategy {strategy!r} "
                         "(expected 'component' or 'weighted')")

    sub = sym[np.ix_(keep, keep)]
    k = len(keep)
    koff = ~np.eye(k, dtype=bool)
    kfinite = finite_entry_mask(sub)
    missing_after = float((~kfinite & koff).sum() / max(1, koff.sum()))

    coords, stress = weighted_smacof(sub, (kfinite & koff).astype(np.float64),
                                     n_dims=n_dims, seed=seed)
    report = ExclusionReport(strategy=strategy, n_total=n, n_kept=k,
                             n_components=n_comp,
                             entry_missing_frac_before=missing_before,
                             entry_missing_frac_after=missing_after)
    return coords, keep, stress, report


# --------------------------------------------------------------------------
# Diagnostics that also assume finite distances (§7.1.4, §7.1.5)
# --------------------------------------------------------------------------

def triangle_violation_rate(d: np.ndarray, tol: float = 1e-9,
                            max_triples: int | None = 200_000,
                            seed: int = 0) -> dict:
    """
    Fraction of triples violating d(i,k) <= d(i,j) + d(j,k).

    Only triples whose three entries are all finite are counted, and the number examined
    *and* the number skipped are both reported: with 29% of entries missing, a rate
    quoted over "all triples" would silently be a rate over whatever subset happened to
    survive.
    """
    d = np.asarray(d, dtype=np.float64)
    n = len(d)
    finite = finite_entry_mask(d)
    rng = np.random.default_rng(seed)

    total = n * (n - 1) * (n - 2)
    if max_triples is not None and total > max_triples:
        i = rng.integers(0, n, size=max_triples)
        j = rng.integers(0, n, size=max_triples)
        k = rng.integers(0, n, size=max_triples)
    else:
        i, j, k = np.indices((n, n, n)).reshape(3, -1)
    ok = (i != j) & (j != k) & (i != k)
    i, j, k = i[ok], j[ok], k[ok]

    usable = finite[i, k] & finite[i, j] & finite[j, k]
    n_eval = int(usable.sum())
    if n_eval == 0:
        return {"n_triples_examined": 0, "n_triples_skipped_missing": int(len(i)),
                "violation_rate": float("nan")}
    viol = (d[i[usable], k[usable]]
            > d[i[usable], j[usable]] + d[j[usable], k[usable]] + tol)
    return {"n_triples_examined": n_eval,
            "n_triples_skipped_missing": int(len(i) - n_eval),
            "violation_rate": float(viol.mean())}


def on_path_candidates(d: np.ndarray, s: int, t: int, eps: float) -> np.ndarray:
    """
    Cities `v` satisfying d(s,v) + d(v,t) <= d(s,t) * (1 + eps) -- the §7.1.5 path
    recovery test -- ordered by d(s,v).

    A `v` whose distance to either endpoint is missing is *excluded*, not treated as far
    away: an unreachable `v` is not "off the path", it is unjudgeable, and folding it in
    as a rejection would inflate precision.
    """
    d = np.asarray(d, dtype=np.float64)
    if not (np.isfinite(d[s, t]) and d[s, t] > 0):
        return np.array([], dtype=np.int64)
    usable = np.isfinite(d[s]) & np.isfinite(d[:, t])
    usable[s] = usable[t] = False
    v = np.nonzero(usable & (d[s] + d[:, t] <= d[s, t] * (1.0 + eps)))[0]
    return v[np.argsort(d[s, v])]
