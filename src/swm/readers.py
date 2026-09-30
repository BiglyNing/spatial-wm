"""
Task 57 Block B -- the reader family, and why there is one.

§52 ran a single MLP as the deciding nonlinear instrument and it FAILED ON EVERY SUBJECT
INCLUDING THE KNOWN POSITIVE (R^2 -0.20 to -0.79 on the LINEAR pinned model, where the
linear reader reads +0.180). A reader that fails on a known positive is measuring itself.
The diagnosed cause is the same one §45 documented when an MLP scored the PERFECT
embedding table T1 at -5.017: region-blocked CV forces the reader to EXTRAPOLATE outside
the input range it was fitted on, and an unregularised MLP has no graceful behaviour
there.

So this module offers readers ordered by expected robustness OUTSIDE the fitted range:

  linear        RidgeCV. The reference. Degrades, but smoothly and predictably.
  krr_rbf       Kernel ridge, RBF. Outside the fitted range every kernel value decays to
                zero, so the prediction decays to the fit-set mean. Cannot explode.
  krr_poly      Kernel ridge, polynomial. Grows outside the range, but at a fixed order.
  poly2 / poly3 PCA to a few dimensions, an explicit low-order basis expansion, then a
                LINEAR ridge fit. The extrapolation behaviour is a polynomial of known
                degree -- inspectable, unlike a net.
  mlp_reg       MLP with weight decay, early stopping on a held-out slice of the FIT set,
                and hidden width CHOSEN on that validation slice rather than picked. This
                is what §52's MLP should have been.

Every hyperparameter is chosen on the FIT set alone, by inner K-fold, and the choice is
reported. No eval label enters selection.

EVERY reader reports an EXTRAPOLATION WITNESS alongside its predictions --
`pred_norm_ratio_p99`, the 99th percentile of ||y_pred|| over the median ||y_fit||. A
reader that reads 1.0 is staying inside the target's own scale; one that reads 40 has
exploded, and its negative R^2 is a fact about the reader, not the table.
"""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import RidgeCV, Ridge
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

# EXACTLY `swm.probes._RIDGE_ALPHAS`. The `linear` reader here must BE §41's
# linear reader, not a near-equivalent, or Block D's reproduction of 604 km is
# testing the alpha grid as well as the table.
RIDGE_ALPHAS = tuple(np.logspace(-3, 4, 24))

# Names in the order the brief asks them to be tried.
READERS = ("linear", "krr_rbf", "krr_poly", "poly2", "poly3", "mlp_reg")
NONLINEAR = tuple(r for r in READERS if r != "linear")


def _median_gamma(xf: np.ndarray, rng) -> float:
    """RBF bandwidth by the median heuristic, on a subsample so cost is bounded."""
    n = len(xf)
    i = rng.choice(n, min(n, 400), replace=False)
    z = xf[i]
    d2 = np.maximum(0.0, ((z ** 2).sum(1)[:, None] + (z ** 2).sum(1)[None, :]
                          - 2 * z @ z.T))
    med = float(np.median(d2[d2 > 0])) if (d2 > 0).any() else 1.0
    return 1.0 / max(med, 1e-9)


class Reader:
    """Fitted standardiser + estimator + the hyperparameters that were chosen."""

    def __init__(self, name, sc, pre, est, meta, y_scale):
        self.name, self.sc, self.pre, self.est = name, sc, pre, est
        self.meta, self.y_scale = meta, y_scale

    def predict(self, x_ev):
        z = self.sc.transform(x_ev)
        if self.pre is not None:
            z = self.pre.transform(z)
        return self.est.predict(z)

    def witness(self, y_pred) -> dict:
        n = np.linalg.norm(np.atleast_2d(y_pred), axis=1)
        return {"pred_norm_ratio_p50": float(np.median(n) / self.y_scale),
                "pred_norm_ratio_p99": float(np.percentile(n, 99) / self.y_scale),
                "pred_norm_ratio_max": float(n.max() / self.y_scale)}


def _cv_score(make, z, y, folds, seed):
    """Mean held-out R^2 of `make()` over inner folds. Selection sees fit data only."""
    kf = KFold(n_splits=folds, shuffle=True, random_state=seed)
    tot, w = 0.0, 0
    for tr, te in kf.split(z):
        if len(tr) < 8 or len(te) < 3:
            continue
        m = make()
        m.fit(z[tr], y[tr])
        p = m.predict(z[te])
        ss = ((y[te] - y[te].mean(0)) ** 2).sum()
        tot += (1.0 - ((y[te] - p) ** 2).sum() / max(ss, 1e-30)) * len(te)
        w += len(te)
    return tot / max(w, 1)


def fit_reader(name: str, x_fit, y_fit, seed: int = 0, params: dict | None = None,
               cv_folds: int = 3) -> Reader:
    """Fit one reader. `params` short-circuits selection with an earlier cell's choice --
    that is how a sweep pays for hyperparameter search once rather than at every fold."""
    x_fit = np.asarray(x_fit, dtype=np.float64)
    y_fit = np.asarray(y_fit, dtype=np.float64)
    sc = StandardScaler().fit(x_fit)
    z = sc.transform(x_fit)
    rng = np.random.default_rng(seed)
    y_scale = float(np.median(np.linalg.norm(np.atleast_2d(y_fit), axis=1))) or 1.0
    pre, meta = None, dict(params or {})
    n = len(z)

    if name == "linear":
        est = RidgeCV(alphas=RIDGE_ALPHAS).fit(z, y_fit)
        meta["alpha"] = float(np.atleast_1d(est.alpha_).ravel()[0])

    elif name in ("krr_rbf", "krr_poly"):
        g0 = meta.get("gamma_base") or _median_gamma(z, rng)
        meta["gamma_base"] = float(g0)
        if "alpha" in meta and "gamma_mult" in meta:
            best = (meta["alpha"], meta["gamma_mult"], meta.get("degree", 3))
        else:
            grid = []
            for al in (1e-3, 1e-2, 1e-1, 1.0):
                for gm in (0.25, 1.0, 4.0):
                    for dg in ((0,) if name == "krr_rbf" else (2, 3)):
                        grid.append((al, gm, dg))
            sub = rng.choice(n, min(n, 600), replace=False)
            zs, ys = z[sub], y_fit[sub]
            scored = []
            for al, gm, dg in grid:
                mk = ((lambda al=al, gm=gm: KernelRidge(kernel="rbf", alpha=al,
                                                        gamma=g0 * gm))
                      if name == "krr_rbf" else
                      (lambda al=al, gm=gm, dg=dg: KernelRidge(kernel="poly", alpha=al,
                                                               gamma=g0 * gm, degree=dg,
                                                               coef0=1.0)))
                try:
                    scored.append((_cv_score(mk, zs, ys, cv_folds, seed), (al, gm, dg)))
                except Exception:
                    scored.append((-1e9, (al, gm, dg)))
            best = max(scored)[1]
            meta["cv_r2"] = float(max(scored)[0])
        al, gm, dg = best
        meta.update(alpha=float(al), gamma_mult=float(gm), degree=int(dg))
        est = (KernelRidge(kernel="rbf", alpha=al, gamma=g0 * gm) if name == "krr_rbf"
               else KernelRidge(kernel="poly", alpha=al, gamma=g0 * gm, degree=dg,
                                coef0=1.0))
        est.fit(z, y_fit)

    elif name in ("poly2", "poly3"):
        # The basis is SUPERVISED-THEN-UNSUPERVISED: the linear ridge solution's own
        # directions first, then PCA directions orthogonal to them. Plain PCA is a bad
        # basis for this job -- it ranks directions by variance, and the direction a
        # table writes position into need not be a high-variance one, so a PCA-first
        # expansion can score BELOW the linear reader it is supposed to contain. With
        # the ridge directions in the basis, degree>=1 terms span the linear reader's
        # own solution and this family can only add to it. Both blocks are fitted on the
        # FIT SET ONLY; no eval label enters the basis.
        deg = 2 if name == "poly2" else 3
        ncomp = int(meta.get("n_components", 0)) or None
        yy = np.atleast_2d(y_fit.T).T
        w_lin = Ridge(alpha=1.0).fit(z, yy).coef_.reshape(-1, z.shape[1]).T   # (d, ny)
        q_lin = np.linalg.qr(w_lin)[0]
        resid = z - (z @ q_lin) @ q_lin.T

        def basis(c):
            k = max(0, c - q_lin.shape[1])
            if k == 0:
                return q_lin, None
            pc = PCA(n_components=min(k, min(resid.shape) - 1),
                     random_state=seed).fit(resid)
            return q_lin, pc

        def project(q, pc, a):
            u = a @ q
            if pc is None:
                return u
            return np.hstack([u, pc.transform(a - (a @ q) @ q.T)])

        if ncomp is None:
            cand = [c for c in (6, 10, 16) if c < min(n // 4, z.shape[1])] or [3]
            scored = []
            for c in cand:
                q, pc = basis(c)
                zz = PolynomialFeatures(deg, include_bias=False).fit_transform(
                    project(q, pc, z))
                scored.append((_cv_score(lambda: Ridge(alpha=1.0), zz, y_fit,
                                         cv_folds, seed), c))
            ncomp = max(scored)[1]
            meta["cv_r2"] = float(max(scored)[0])
        meta.update(n_components=int(ncomp), degree=deg, basis="ridge_dirs+pca_resid")
        q, pc = basis(int(ncomp))
        pf = PolynomialFeatures(deg, include_bias=False)
        zz = pf.fit_transform(project(q, pc, z))

        class _Pre:
            def transform(self, a):
                return pf.transform(project(q, pc, a))
        pre = _Pre()
        est = RidgeCV(alphas=RIDGE_ALPHAS).fit(zz, y_fit)
        meta["alpha"] = float(np.atleast_1d(est.alpha_).ravel()[0])

    elif name == "mlp_reg":
        # Heavily regularised, and SIZED on a held-out slice of the FIT set rather than
        # picked -- the two things §52's MLP did not do.
        if "hidden" in meta and "alpha" in meta:
            best = (int(meta["hidden"]), float(meta["alpha"]))
        else:
            scored = []
            for h in (8, 16, 32):
                for al in (1e-2, 1.0, 10.0):
                    mk = lambda h=h, al=al: MLPRegressor(
                        hidden_layer_sizes=(h,), alpha=al, random_state=seed,
                        max_iter=800, early_stopping=True, validation_fraction=0.15,
                        n_iter_no_change=12, learning_rate_init=3e-3)
                    try:
                        scored.append((_cv_score(mk, z, y_fit, cv_folds, seed), (h, al)))
                    except Exception:
                        scored.append((-1e9, (h, al)))
            best = max(scored)[1]
            meta["cv_r2"] = float(max(scored)[0])
        h, al = best
        meta.update(hidden=int(h), alpha=float(al), early_stopping=True)
        est = MLPRegressor(hidden_layer_sizes=(h,), alpha=al, random_state=seed,
                           max_iter=800, early_stopping=True, validation_fraction=0.15,
                           n_iter_no_change=12, learning_rate_init=3e-3).fit(z, y_fit)
        meta["n_iter"] = int(getattr(est, "n_iter_", -1))
    else:
        raise ValueError(f"unknown reader {name!r}; known: {READERS}")

    return Reader(name, sc, pre, est, meta, y_scale)


def reusable(meta: dict) -> dict:
    """The subset of a reader's chosen hyperparameters that another cell may reuse."""
    return {k: v for k, v in meta.items()
            if k in ("alpha", "gamma_mult", "gamma_base", "degree", "n_components",
                     "hidden")}
