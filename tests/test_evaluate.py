"""
The barrier stratification key and the Split-B variants (§6.4, §9.2).

`water_determined_mask` decides whether *water* or *graph sparsity* produced each
adversarial triple. Getting it backwards would silently invert a §7.1 conclusion, and
the answer is not observable from the corpus alone -- it requires a counterfactual
rebuild -- so it is worth pinning down on a case whose answer is known by construction.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from swm.dataset import Corpus  # noqa: E402
from swm.evaluate import TripletSet, evaluate, water_determined_mask  # noqa: E402
from swm.graph import EdgeRules  # noqa: E402


# Four cities on the equator, one degree apart. With alpha large the w_km=inf graph is
# complete, so counterfactual travel distance is just great-circle distance and the
# w_km=inf ordering of any pair is known by inspection.
LATLON = np.array([[0.0, 0.0], [0.0, 1.0], [0.0, 2.0], [0.0, 3.0]])


@pytest.fixture
def corpus():
    return Corpus(
        city_ids=np.array([[0, 1, 2, 3]], dtype=np.int32),
        n=np.array([4], dtype=np.int16),
        source_pos=np.array([0], dtype=np.int16),
        # stored (W=50) labels: city 1 is *farther* than city 2, which the barrier-free
        # graph would never produce -- so a b=1/c=2 triple is water-determined
        log_dist=np.array([[np.nan, np.log(500.0), np.log(300.0), np.log(400.0)]],
                          dtype=np.float32),
        gc_km=np.array([[0.0, 111.2, 222.4, 333.6]], dtype=np.float32),
        valid=np.array([[False, True, True, True]]),
        density_stratum=np.array([0], dtype=np.int8),
        window_radius_km=np.array([1000.0], dtype=np.float32),
        median_nn_km=np.array([111.2], dtype=np.float32),
        max_detour=np.array([1.5], dtype=np.float32),
        meta={"n_cities": 4, "edge_rules": {"k": 6, "alpha": 10.0, "w_km": 50.0}})


@pytest.fixture
def triplets():
    #  triple 0: b=1, c=2, labelled "c closer"  -> the barrier-free graph says b closer
    #  triple 1: b=2, c=3, labelled "b closer"  -> the barrier-free graph agrees
    return TripletSet(example=np.array([0, 0]), b=np.array([1, 2]),
                      c=np.array([2, 3]), label=np.array([1, 0], dtype=np.int8),
                      margin=np.array([0.5, 0.3], dtype=np.float32),
                      adversarial=np.array([True, True]),
                      density_stratum=np.array([0, 0], dtype=np.int8), meta={})


def test_water_determined_detects_only_the_flipped_triple(corpus, triplets):
    wd, stats = water_determined_mask(corpus, triplets, LATLON)
    assert wd.tolist() == [True, False]
    assert stats["n_subsets_rebuilt"] == 1
    assert stats["n_ties"] == 0
    assert stats["water_determined_frac_adversarial"] == pytest.approx(0.5)


def test_counterfactual_must_be_built_without_a_water_budget(corpus, triplets):
    with pytest.raises(ValueError):
        water_determined_mask(corpus, triplets, LATLON,
                              rules=EdgeRules(k=6, alpha=10.0, w_km=50.0))


def test_barrier_key_reaches_the_metric_block(corpus, triplets):
    triplets.water_determined = np.array([True, False])
    # a predictor that reproduces the labels exactly
    pred = np.array([[0.0, np.log(500.0), np.log(300.0), np.log(400.0)]])
    out = evaluate(pred, corpus, triplets, corpus.valid)
    bb = out["by_barrier"]
    assert bb["water_determined"]["n"] == 1 and bb["graph_determined"]["n"] == 1
    assert bb["water_determined"]["acc"] == 1.0
    assert bb["graph_determined"]["acc"] == 1.0
    assert bb["water_determined_frac_adversarial"] == pytest.approx(0.5)
    assert len(bb["by_margin_quartile"]) == 4


def test_no_barrier_key_means_no_barrier_block(corpus, triplets):
    pred = np.zeros((1, 4))
    assert "by_barrier" not in evaluate(pred, corpus, triplets, corpus.valid)


def test_annotating_a_frozen_triplet_set_does_not_rewrite_it(tmp_path, triplets):
    """
    Cross-run comparability depends on every model being scored on the identical exam,
    so the barrier key has to be strictly additive: a sidecar, never a rewrite.
    """
    path = tmp_path / "triplets_split_A.npz"
    triplets.save(path)
    before = path.read_bytes()

    triplets.water_determined = np.array([True, False])
    triplets.save_strata(path)

    assert path.read_bytes() == before
    assert triplets.strata_path(path).exists()

    reloaded = TripletSet.load(path)
    assert reloaded.water_determined is not None
    assert reloaded.water_determined.tolist() == [True, False]
    assert reloaded.b.tolist() == triplets.b.tolist()


def test_a_set_without_the_key_loads_with_none(tmp_path, triplets):
    path = tmp_path / "triplets_split_B.npz"
    triplets.save(path)
    assert TripletSet.load(path).water_determined is None
