"""
The structural claim Task 43's Stage 1 turns on, checked on synthetic geometry.

§43's framing predicts that a k=6 rank test breaks the chain at the junction: "a skeleton
node adjacent to a dense cluster has all six of its nearest drawn neighbours inside that
cluster, so the next skeleton node several hundred kilometres away never enters the
candidate set... The union convention does not rescue it, since the next skeleton node is
symmetrically placed."

The measurement says otherwise, and the reason is that the symmetry premise is false.
These tests isolate that from the generator so the finding does not rest on one harness.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from swm.graph import knn_union_mask                                  # noqa: E402


def _cluster_plus_chain(n_cluster: int = 40, cluster_km: float = 200.0,
                        gap_km: float = 400.0, spacing_km: float = 400.0,
                        n_chain: int = 6, seed: int = 0):
    """
    A dense disc of `n_cluster` points, then a chain of `n_chain` points leaving it.

    Returns the [n, n] distance matrix and the index of the first chain node. Planar
    rather than spherical: the argument is entirely about *ranks*, which a local tangent
    plane preserves at these scales, and the generator's own numbers are the spherical
    check.
    """
    rng = np.random.default_rng(seed)
    r = cluster_km * np.sqrt(rng.random(n_cluster))
    th = 2 * np.pi * rng.random(n_cluster)
    cluster = np.stack([r * np.cos(th), r * np.sin(th)], axis=1)
    chain = np.stack([cluster_km + gap_km + spacing_km * np.arange(n_chain),
                      np.zeros(n_chain)], axis=1)
    pts = np.vstack([cluster, chain])
    return np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2), n_cluster


def _sym_mask(d: np.ndarray, k: int) -> np.ndarray:
    m = knn_union_mask(d, k)
    np.fill_diagonal(m, False)
    return m & m.T


# Rank capture needs the cluster nearer to the adjacent node than the next chain node
# is, i.e. gap < spacing. That is a real condition and not the generic case, which is
# already half the answer: measured on the frame it holds for 4.1% of skeleton nodes.
CAPTURED = dict(gap_km=150.0, spacing_km=600.0)


def test_first_chain_node_is_rank_captured():
    """The premise holds for the *adjacent* node when gap < spacing."""
    d, first = _cluster_plus_chain(**CAPTURED)
    dd = d.copy()
    np.fill_diagonal(dd, np.inf)
    nearest = np.argsort(dd[first])[:6]
    assert (nearest < first).all(), "expected all six nearest to lie inside the cluster"


def test_capture_needs_gap_below_spacing():
    """With the chain no closer to the cluster than to itself, capture does not occur."""
    d, first = _cluster_plus_chain(gap_km=400.0, spacing_km=400.0)
    dd = d.copy()
    np.fill_diagonal(dd, np.inf)
    assert not (np.argsort(dd[first])[:6] < first).all()


def test_union_convention_rescues_the_captured_junction():
    """
    And the conclusion does not follow even where the premise holds. The *second* chain
    node is not symmetrically placed: the cluster is further from it than its own chain
    neighbour is, so it keeps the first chain node in its own k-NN list and the union
    admits the edge the first node's own ranking refused.
    """
    d, first = _cluster_plus_chain(**CAPTURED)
    mask = _sym_mask(d, 6)
    assert mask[first, first + 1], "union should admit the first chain hop"
    assert mask[first, :first].any(), "and the junction into the cluster"

    dd = d.copy()
    np.fill_diagonal(dd, np.inf)
    assert first in np.argsort(dd[first + 1])[:6], "second node must keep the first"


def test_chain_stays_connected_end_to_end():
    """Every consecutive chain hop survives the rank test under the union convention."""
    d, first = _cluster_plus_chain(**CAPTURED)
    mask = _sym_mask(d, 6)
    for i in range(first, len(d) - 1):
        assert mask[i, i + 1], f"chain hop {i}->{i+1} was cut by the rank test"


@pytest.mark.parametrize("spacing_km", [250.0, 400.0, 800.0, 1500.0])
def test_rescue_is_not_an_artifact_of_one_spacing(spacing_km):
    """The rescue is a fact about the ordering, not about the numbers chosen above."""
    d, first = _cluster_plus_chain(spacing_km=spacing_km)
    assert _sym_mask(d, 6)[first, first + 1]


def test_symmetric_placement_is_what_would_break_it():
    """
    The control the prediction actually describes: put two nodes equidistant from the
    cluster and far from each other, so neither can prefer the other, and the hop is
    indeed cut. The reasoning is sound; it is the premise that does not hold for a chain.
    """
    rng = np.random.default_rng(0)
    r = 200.0 * np.sqrt(rng.random(40))
    th = 2 * np.pi * rng.random(40)
    cluster = np.stack([r * np.cos(th), r * np.sin(th)], axis=1)
    twin = np.array([[900.0, 0.0], [-900.0, 0.0]])
    pts = np.vstack([cluster, twin])
    d = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
    assert not _sym_mask(d, 6)[40, 41], "symmetric nodes should not see each other"
