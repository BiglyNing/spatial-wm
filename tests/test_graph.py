"""
Graph construction invariants (§3.3).

The load-bearing claim these protect: conditions 2 and 3 are *orthogonal* -- the length
cap scales with subset density, the water budget does not, so a generous cap in a sparse
region cannot purchase an ocean crossing. That is asserted here rather than trusted,
because a bug that quietly couples them would produce a corpus in which sparse regions
have transatlantic edges and nothing would look obviously wrong.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from swm.graph import (EdgeRules, build_subset_graph, candidate_mask, knn_union_mask,  # noqa: E402
                       median_nn_distance, on_path_exposure, path_to, shortest_paths)
from swm.geo import pairwise_haversine_km  # noqa: E402


def line_of_cities(n=10, spacing_deg=1.0):
    """n cities along a meridian, evenly spaced -- an unambiguous chain graph."""
    return np.array([[0.0, i * spacing_deg] for i in range(n)])


def dry(_i, _j):
    return 0.0


# --------------------------------------------------------------------------

def test_knn_union_is_symmetric():
    latlon = np.random.default_rng(0).uniform(-30, 30, size=(25, 2))
    gc = pairwise_haversine_km(latlon)
    m = knn_union_mask(gc, k=4)
    assert np.array_equal(m, m.T)
    assert not m.diagonal().any()


def test_knn_union_keeps_isolated_city_connected():
    """
    Union rather than mutual kNN: a far-flung city must keep at least one edge.
    Mutual kNN would strip it exactly where the interesting detours are.
    """
    latlon = np.vstack([line_of_cities(8, 0.5), [[20.0, 20.0]]])   # last one is remote
    gc = pairwise_haversine_km(latlon)
    m = knn_union_mask(gc, k=3)
    assert m[-1].any(), "the remote city lost every edge"


def test_length_cap_scales_with_density():
    """Condition 2 is relative: doubling all spacing must not change the graph."""
    rules = EdgeRules(k=4, alpha=3.0, w_km=np.inf)
    a = line_of_cities(12, 0.5)
    b = line_of_cities(12, 1.0)          # same configuration, twice the scale
    ga = build_subset_graph(np.arange(12), a, dry, rules)
    gb = build_subset_graph(np.arange(12), b, dry, rules)
    assert np.array_equal(ga.adj, gb.adj)


def test_water_budget_is_not_purchasable_by_a_generous_cap():
    """
    The orthogonality claim. Two clusters separated by a wide 'ocean': no matter how
    large alpha grows, a W below the gap width must never admit the crossing.
    """
    latlon = np.vstack([line_of_cities(6, 0.4),
                        line_of_cities(6, 0.4) + np.array([40.0, 0.0])])
    gap_km = 4000.0

    def wet(i, j):
        # any edge spanning the two clusters is entirely 'over water'
        return gap_km if (i < 6) != (j < 6) else 0.0

    for alpha in (3.0, 30.0, 300.0, 3000.0):
        g = build_subset_graph(np.arange(12), latlon, wet,
                               EdgeRules(k=8, alpha=alpha, w_km=50.0))
        cross = g.adj[:6, 6:]
        assert not cross.any(), f"alpha={alpha} bought an ocean crossing"


def test_w_infinite_ignores_water_entirely():
    """W = inf is the H4 control: the graph reduces to locality + length cap."""
    latlon = np.random.default_rng(1).uniform(-20, 20, size=(20, 2))
    rules = EdgeRules(k=5, alpha=3.0, w_km=np.inf)

    def soaking(_i, _j):
        return 1e9

    g = build_subset_graph(np.arange(20), latlon, soaking, rules)
    gc = pairwise_haversine_km(latlon)
    expected = candidate_mask(gc, rules, median_nn_distance(gc))
    assert np.array_equal(g.adj, expected)


def test_w_zero_is_land_only():
    latlon = np.vstack([line_of_cities(5, 0.4),
                        line_of_cities(5, 0.4) + np.array([10.0, 0.0])])

    def wet(i, j):
        return 500.0 if (i < 5) != (j < 5) else 0.0

    g = build_subset_graph(np.arange(10), latlon, wet,
                           EdgeRules(k=9, alpha=100.0, w_km=0.0))
    assert not g.adj[:5, 5:].any()


def test_adjacency_symmetric_and_loopless():
    latlon = np.random.default_rng(2).uniform(-40, 40, size=(30, 2))
    g = build_subset_graph(np.arange(30), latlon, dry, EdgeRules(k=5, alpha=2.5,
                                                                 w_km=np.inf))
    assert np.array_equal(g.adj, g.adj.T)
    assert not g.adj.diagonal().any()


# --------------------------------------------------------------------------

def test_dijkstra_matches_networkx():
    nx = pytest.importorskip("networkx")
    latlon = np.random.default_rng(3).uniform(-25, 25, size=(24, 2))
    g = build_subset_graph(np.arange(24), latlon, dry, EdgeRules(k=4, alpha=3.0,
                                                                 w_km=np.inf))
    G = nx.Graph()
    G.add_nodes_from(range(g.n))
    for i in range(g.n):
        for j in range(i + 1, g.n):
            if g.adj[i, j]:
                G.add_edge(i, j, weight=g.gc[i, j])

    dist, _ = shortest_paths(g, 0)
    ref = nx.single_source_dijkstra_path_length(G, 0, weight="weight")
    for t in range(g.n):
        if np.isfinite(dist[t]):
            assert dist[t] == pytest.approx(ref[t], rel=1e-9)
        else:
            assert t not in ref


def test_chain_distances_are_exact():
    """On a chain, travel distance is the sum of hops -- no shortcuts, no detour."""
    # k=2 with a 1.5x length cap yields exactly the chain: k=1 is ambiguous because
    # an interior city's two neighbours are equidistant, and k=2 alone would add
    # skip edges (i, i+2) that the cap removes.
    latlon = line_of_cities(6, 0.5)
    g = build_subset_graph(np.arange(6), latlon, dry, EdgeRules(k=2, alpha=1.5,
                                                                w_km=np.inf))
    dist, _ = shortest_paths(g, 0)
    hop = g.gc[0, 1]
    for t in range(6):
        assert dist[t] == pytest.approx(hop * t, rel=1e-6)


def test_path_reconstruction_and_exposure():
    """On a chain from one end, city v is on the path to every city beyond it."""
    # k=2 with a 1.5x length cap yields exactly the chain: k=1 is ambiguous because
    # an interior city's two neighbours are equidistant, and k=2 alone would add
    # skip edges (i, i+2) that the cap removes.
    latlon = line_of_cities(6, 0.5)
    g = build_subset_graph(np.arange(6), latlon, dry, EdgeRules(k=2, alpha=1.5,
                                                                w_km=np.inf))
    dist, pred = shortest_paths(g, 0)
    assert path_to(pred, 0, 5) == [0, 1, 2, 3, 4, 5]

    counts = on_path_exposure(g, 0, dist, pred)
    # city 1 is interior to paths 0->2..0->5 (4 of them), city 4 only to 0->5
    assert counts.tolist() == [0, 4, 3, 2, 1, 0]


def test_unreachable_is_infinite():
    latlon = np.vstack([line_of_cities(4, 0.4),
                        line_of_cities(4, 0.4) + np.array([60.0, 0.0])])

    def wet(i, j):
        return 5000.0 if (i < 4) != (j < 4) else 0.0

    g = build_subset_graph(np.arange(8), latlon, wet,
                           EdgeRules(k=7, alpha=1000.0, w_km=50.0))
    dist, _ = shortest_paths(g, 0)
    assert np.isfinite(dist[:4]).all()
    assert not np.isfinite(dist[4:]).any()


def test_candidate_mask_never_smaller_than_adjacency():
    """Water can only remove edges, never add them."""
    latlon = np.random.default_rng(4).uniform(-50, 50, size=(30, 2))
    rng = np.random.default_rng(5)

    def wet(i, j):
        return float(rng.uniform(0, 200))

    rules = EdgeRules(k=5, alpha=3.0, w_km=50.0)
    g = build_subset_graph(np.arange(30), latlon, wet, rules)
    cand = candidate_mask(g.gc, rules, g.median_nn_km)
    assert (g.adj <= cand).all()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "--no-header"]))
