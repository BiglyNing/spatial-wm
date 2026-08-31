"""
Frame calibration: what a transfer number *means* (Task 45, Stage 0).

Every cross-region probe number this project has produced is negative, and nobody had
ever pushed a table with a **known** geometry through the same code to see what a
positive reads, or what a given failure mode scores. Two code paths were also asking
different questions at different scales (§33d), which is how §33's -15.9 came to sit
beside §29e's -1.08 with no stated reason.

This module supplies (a) synthetic embedding tables whose geometry we choose, (b) the
fold designs named in the provenance convention, and (c) the health and orientation
diagnostics. It contains **no scorer of its own**: every R^2 comes from `swm.probes._r2`
by way of `task43_transfer.transfer_matrix` / `transfer_blocked`, and every within-region
diagonal comes from `swm.probes.run_probe` untouched.

Provenance tuple, stamped on every number:
    (site, fold_design, reader, target, alignment, split_rng, region_file, checkpoint,
     seed)
"""

from __future__ import annotations

import hashlib

import numpy as np

from .probes import (_fit_predict, blocked_folds, city_folds, linear_probe_W,
                     principal_angles_deg, run_probe)

EARTH_R_KM = 6371.0088
FOLD_DESIGNS = ("one_fit_one", "four_fit_one", "city_random", "city_blocked")
ALIGNMENTS = ("none", "align_from_fit")


# --------------------------------------------------------------------------
# provenance
# --------------------------------------------------------------------------

def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def provenance(site, fold_design, reader, target, alignment, split_rng, region_file,
               region_sha, checkpoint, seed) -> dict:
    """The stamped tuple. A table lacking it is not reportable (Task 45 §S0)."""
    assert fold_design in FOLD_DESIGNS, fold_design
    assert alignment in ALIGNMENTS, alignment
    return {"site": site, "fold_design": fold_design, "reader": reader,
            "target": target, "alignment": alignment, "split_rng": int(split_rng),
            "region_file": str(region_file), "region_sha256": region_sha[:16],
            "checkpoint": str(checkpoint), "seed": seed}


def caption(p: dict) -> str:
    """One-line provenance stamp for a figure or table caption."""
    return (f"(site={p['site']}; fold_design={p['fold_design']}; reader={p['reader']}; "
            f"target={p['target']}; alignment={p['alignment']}; "
            f"split_rng={p['split_rng']}; region_file={p['region_file']}"
            f"@{p['region_sha256']}; checkpoint={p['checkpoint']}; seed={p['seed']})")


# --------------------------------------------------------------------------
# synthetic geometry
# --------------------------------------------------------------------------

def unit_rms(xyz: np.ndarray) -> tuple[np.ndarray, float]:
    """Mean-centre and scale so the RMS row norm is 1. Returns the coordinates and the
    km-per-unit conversion, so an offset sweep can be quoted in km."""
    x = xyz - xyz.mean(0, keepdims=True)
    s = float(np.sqrt((x ** 2).sum(1).mean()))
    return x / s, s * EARTH_R_KM


def random_R(d: int = 64, k: int = 3, seed: int = 12345) -> np.ndarray:
    """A d x k matrix with orthonormal columns. Stage 0 and Stage 1 share this draw, so
    the calibration and the injected initialiser live in the same subspace."""
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(d, k)))
    return q[:, :k]


def _random_rotation(rng, k: int = 3) -> np.ndarray:
    q, r = np.linalg.qr(rng.normal(size=(k, k)))
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    return q


def table_global(x, R):
    """T1 -- one frame, no noise. The positive control."""
    return x @ R.T


def table_noisy(x, R, sigma: float, seed: int = 7):
    """T2 -- one frame plus isotropic noise, sigma per embedding coordinate."""
    return x @ R.T + sigma * np.random.default_rng(seed).normal(size=(len(x), R.shape[0]))


def table_charts(x, R, region, seed: int = 7, offset_units: float = 0.0,
                 scale_spread: float = 0.0):
    """
    T3 / T4 / T5 -- per-region charts. Independent random rotation Q_r per region,
    optionally displaced by an offset of magnitude `offset_units` in a random direction
    and/or rescaled by c_r with log c_r ~ U(-s, s).

    `offset_units` is in units of the global RMS radius, so 1.0 displaces a chart by as
    far as a typical city sits from the world centroid.
    """
    # Three independent generators, one per nuisance factor. The first draft used one
    # stream for all three, so turning an offset or a scale on shifted every *rotation*
    # downstream of it and T3, T4 and T5 silently ended up with different charts. Each
    # sweep was internally clean and the families were not comparable -- which is exactly
    # the bracket P5 is stated in terms of. Separate streams make every table in the
    # T3/T4/T5 family share one set of rotations.
    rot = np.random.default_rng(seed)
    scl = np.random.default_rng(seed + 101)
    off = np.random.default_rng(seed + 202)
    out = np.zeros((len(x), R.shape[0]))
    meta = {}
    for r in np.unique(region):
        m = region == r
        q = _random_rotation(rot)
        z = x[m] @ q.T
        c = float(np.exp(scl.uniform(-scale_spread, scale_spread))) if scale_spread else 1.0
        z = z * c
        o = off.normal(size=3)
        o = o / np.linalg.norm(o) * offset_units
        z = z + o
        out[m] = z @ R.T
        meta[int(r)] = {"scale": c, "offset_norm": float(np.linalg.norm(o))}
    return out, meta


def table_random(n: int, d: int, row_norms, seed: int = 7):
    """T6 -- isotropic noise, row norms matched row-for-row to a reference table."""
    e = np.random.default_rng(seed).normal(size=(n, d))
    e /= np.linalg.norm(e, axis=1, keepdims=True)
    return e * np.asarray(row_norms).reshape(-1, 1)


# --------------------------------------------------------------------------
# within-region diagonals -- `run_probe`, unmodified
# --------------------------------------------------------------------------

def diagonal(x, y, xyz, region, design: str, seed: int = 0, k: int = 5,
             min_cities: int = 40) -> dict:
    """
    The within-region baseline, per region, under either city-fold design.

    `city_random` scatters the held-out cities; `city_blocked` holds out a spatially
    contiguous sub-block (k-means on true xyz *within* the region). The gap between them
    is how much of a diagonal is interpolation between fitted neighbours rather than a
    chart -- `probes.py` has warned about this since V=800 and it has never been measured
    at V=9,521.
    """
    out = {}
    for r in np.unique(region):
        m = np.nonzero(region == r)[0]
        if len(m) < min_cities:
            continue
        folds = (city_folds(len(m), k=k, seed=seed) if design == "city_random"
                 else blocked_folds(xyz[m], k=k, seed=seed))
        res = run_probe(x[m], y[m], folds, target="position_xyz",
                        model="table", split=design, seed=seed)
        d = res.as_dict()
        d["nearest_fit_km_median"] = nearest_fit_km(xyz[m], folds)
        d["n_cities"] = int(len(m))
        out[str(int(r))] = d
    return out


def nearest_fit_km(xyz_sub: np.ndarray, folds) -> float:
    """Median great-circle distance from a held-out city to its nearest *fitted* city,
    pooled over folds. The number `probes.py` warns about: at ~38 km a reader can score
    well by interpolating and no global frame need exist."""
    d = []
    for fit_i, ev_i in folds:
        if len(fit_i) == 0 or len(ev_i) == 0:
            continue
        cos = np.clip(xyz_sub[ev_i] @ xyz_sub[fit_i].T, -1.0, 1.0)
        d.append(np.arccos(cos).min(axis=1) * EARTH_R_KM)
    return float(np.median(np.concatenate(d))) if d else float("nan")


# --------------------------------------------------------------------------
# orientation: principal angles between per-region probe solutions
# --------------------------------------------------------------------------

def orientation_angles(x, y, region, seed: int = 0, split_rng: int = 0,
                       min_cities: int = 40) -> dict:
    """
    Diagnostic (c). Fit the *linear* probe separately on each region -- on that region's
    own fit half, the same half `transfer_matrix` uses -- and compare the column spaces
    of the resulting weight matrices via principal angles.

    No eval label enters this, which is what makes it the clean version of the
    orientation question. Small angles with a large negative R^2 means the charts share
    axes and disagree about origins; large angles means they do not share axes at all.
    Linear reader only: the MLP has no W to compare.
    """
    uniq = [u for u in np.unique(region) if int((region == u).sum()) >= min_cities]
    rng = np.random.default_rng(split_rng)
    W = {}
    for u in np.unique(region):
        idx = np.nonzero(region == u)[0]
        idx = idx[rng.permutation(len(idx))]
        if u in uniq:
            W[u] = linear_probe_W(x[np.sort(idx[:len(idx) // 2])],
                                  y[np.sort(idx[:len(idx) // 2])], seed)
    out = {}
    for u in uniq:
        for v in uniq:
            if u == v:
                continue
            ang = principal_angles_deg(W[u], W[v])
            out[f"{u}->{v}"] = {"angles_deg": [float(a) for a in ang],
                                "max_deg": float(ang.max()),
                                "mean_deg": float(ang.mean())}
    return out


# --------------------------------------------------------------------------
# health diagnostics
# --------------------------------------------------------------------------

def design_condition(x_fit: np.ndarray) -> float:
    """Condition number of the standardised design matrix the linear probe actually
    sees. A silently rank-deficient table scores oddly for reasons that have nothing to
    do with geography."""
    z = (x_fit - x_fit.mean(0)) / np.maximum(1e-12, x_fit.std(0))
    s = np.linalg.svd(z, compute_uv=False)
    return float(s[0] / max(1e-30, s[-1]))


def outside_hull_frac(fit_xyz: np.ndarray, pred: np.ndarray) -> float:
    """DEGENERATE on this data -- kept only so the first pass stays readable.

    Every city lies on the unit sphere, so every fit point is a vertex of its own convex
    hull and `find_simplex` returns "outside" for essentially every prediction, diagonal
    cells included. It measured 1.000 in all 25 cells of T1, a table with a *perfect*
    global frame. Use `outside_fit_extent_frac` and `eval_input_outside_fit_range_frac`.
    """
    from scipy.spatial import Delaunay
    try:
        tri = Delaunay(fit_xyz)
    except Exception:
        return float("nan")
    return float((tri.find_simplex(pred) < 0).mean())


def outside_fit_extent_frac(fit_xyz: np.ndarray, pred: np.ndarray) -> float:
    """Fraction of eval predictions landing further from the fit region's centroid than
    any city the probe was fitted on -- i.e. outside the coordinate range the probe has
    any evidence about. The spherical-cap version of the hull question, which the hull
    version cannot answer because the data lie on a sphere."""
    c = fit_xyz.mean(0)
    rmax = float(np.linalg.norm(fit_xyz - c, axis=1).max())
    return float((np.linalg.norm(pred - c, axis=1) > rmax).mean())


def eval_input_outside_fit_range_frac(x_fit: np.ndarray, x_ev: np.ndarray) -> float:
    """Fraction of eval rows with at least one embedding coordinate outside the fit
    set's own per-dimension range.

    This is the quantity that explains T1's MLP result: a ReLU network has no defined
    behaviour outside the input range it was fitted on, so a cell can be strongly
    negative for reasons that have nothing to do with whether a global frame exists."""
    lo, hi = x_fit.min(0), x_fit.max(0)
    return float(((x_ev < lo) | (x_ev > hi)).any(axis=1).mean())


def row_norm_report(E: np.ndarray, region: np.ndarray) -> dict:
    """Per-region row-norm mean/sd, before and after centring the table. The live
    alternative explanation for §33's -10.45 -> -12.62: if the treated regions' rows
    simply inflated, the transfer number moves without any frame changing."""
    Ec = E - E.mean(0, keepdims=True)
    out = {"global": {"raw_mean": float(np.linalg.norm(E, axis=1).mean()),
                      "raw_sd": float(np.linalg.norm(E, axis=1).std()),
                      "centred_mean": float(np.linalg.norm(Ec, axis=1).mean()),
                      "centred_sd": float(np.linalg.norm(Ec, axis=1).std())}}
    for r in np.unique(region):
        m = region == r
        out[str(int(r))] = {
            "raw_mean": float(np.linalg.norm(E[m], axis=1).mean()),
            "raw_sd": float(np.linalg.norm(E[m], axis=1).std()),
            "centred_mean": float(np.linalg.norm(Ec[m], axis=1).mean()),
            "centred_sd": float(np.linalg.norm(Ec[m], axis=1).std())}
    return out


def pca_spectrum(E: np.ndarray) -> dict:
    """Eigenspectrum of the centred table, with the participation ratio as the effective
    dimensionality. A d=64 table carrying a 3-D map should not look 64-dimensional."""
    z = E - E.mean(0, keepdims=True)
    s = np.linalg.svd(z, compute_uv=False)
    ev = s ** 2
    ev = ev / ev.sum()
    return {"top10_var_frac": [float(v) for v in ev[:10]],
            "var_frac_top3": float(ev[:3].sum()),
            "participation_ratio": float(1.0 / (ev ** 2).sum())}
