#!/usr/bin/env python3
"""
Task 47 -- the canonical rank geometry. ONE definition, imported by every other
Task 47 script, so no two of them can disagree about what "rank 1" means.

## The one real design choice (task spec §2)

`X` is ECEF. Its three raw axes are an arbitrary frame -- the x axis is "the
Greenwich meridian at the equator", which is not a spatial variable anybody would
hand a model on purpose. So a *nested* rank ladder built on raw ECEF columns would
have no interpretation at ranks 1 and 2.

The ladder is therefore built on the PCA rotation of `X`:

    V   3x3 orthogonal, columns = eigenvectors of X'X/n, eigenvalues descending
    Xp  = X @ V

    rank 1 -> Xp[:, :1]   the single direction of greatest spatial variance
    rank 2 -> Xp[:, :2]   the plane of the top two
    rank 3 -> Xp[:, :3]   all of X, up to an orthogonal change of basis

and the pinned map at rank r is

    S_r = Xp[:, :r] @ R[:, :r].T ,      R = frames.random_R(64, 3, 12345)

using the FIRST r COLUMNS of the one frozen R, so span(R_1) < span(R_2) < span(R_3):
the pinned subspaces are nested by construction, which is what makes the rank axis
readable.

At r = 3 this spans the SAME 64-dim subspace as Task 46 Arm 1 -- `X V R'` and `X R'`
differ by the orthogonal map V acting inside span(R), and a rotation within a 3-D
space spans that same 3-D space. A linear reader is invariant to it, so registration
and the ablation are unchanged; only the coordinates inside the subspace are relabelled.

`V` is forced to a proper rotation (det +1) by flipping the LAST column when the raw
eigenvector draw is a reflection. Flipping the last column leaves ranks 1 and 2
untouched, so the nested ladder does not depend on that convention.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from swm import frames as F                                        # noqa: E402
from swm.cities import CityIndex                                   # noqa: E402

CACHE = ROOT / "data" / "cache"
FRAME = "cities_cities15000_wdedup_pop50000.parquet"
R_SEED = 12345

# Asserted before use, every time (task spec §1). These are the shas of the
# float64 buffers, not of any file: X is computed, not stored.
X_SHA = "3907782cacde29a1"
R_SHA = "c4507027a1a6ec1b"
REGION_SHA = "da1ccf45741825eb"


def _sha(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()[:16]


def pca_rotation(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(V, eigenvalues). Columns of V are unit eigenvectors of X'X/n, descending."""
    C = X.T @ X / len(X)
    w, V = np.linalg.eigh(C)
    o = np.argsort(w)[::-1]
    w, V = w[o], V[:, o]
    # sign convention: dominant component of each eigenvector positive
    for j in range(V.shape[1]):
        V[:, j] *= np.sign(V[np.argmax(np.abs(V[:, j])), j])
    if np.linalg.det(V) < 0:            # last column only -- ranks 1,2 unaffected
        V[:, -1] *= -1.0
    return V, w


def geometry(assert_sha: bool = True):
    """The frozen objects. Returns (idx, X, Xp, V, eigenvalues, R, km_per_unit)."""
    idx = CityIndex.load(CACHE / FRAME)
    X, km_per_unit = F.unit_rms(idx.xyz)
    R = F.random_R(64, 3, R_SEED)
    if assert_sha:
        if _sha(X) != X_SHA:
            raise SystemExit(f"X sha {_sha(X)} != {X_SHA}: coordinates are not the "
                             f"Task 45/46 preprocessing. Refusing.")
        if _sha(R) != R_SHA:
            raise SystemExit(f"R sha {_sha(R)} != {R_SHA}: not the frozen basis. "
                             f"Refusing.")
        got = F.sha256_file(CACHE / "t43_region.npz")[:16]
        if got != REGION_SHA:
            raise SystemExit(f"region file sha {got} != {REGION_SHA}. Refusing.")
    V, w = pca_rotation(X)
    return idx, X, X @ V, V, w, R, km_per_unit


def signal(Xp: np.ndarray, R: np.ndarray, r: int) -> np.ndarray:
    """S_r, normalised to row-RMS exactly 1 -- `task46_pin.build`'s `S`, generalised.

    Note the normalisation is GLOBAL (one scalar over the whole table), as Task 46's
    was, so it does not distort the relative spacing of cities.
    """
    S = Xp[:, :r] @ R[:, :r].T
    return S / np.sqrt((S ** 2).sum(1).mean())
