"""
Unreachable-position handling (§7.1).

The failure this guards against is silent: a behavioural reconstruction that reads the
head at unreachable positions produces a distorted map with no error and no warning. So
the tests are about what gets *excluded*, not only about what gets reconstructed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from swm.dataset import Corpus  # noqa: E402
from swm.recover import (component_labels, keep_component, on_path_candidates,  # noqa: E402
                         reconstruct, symmetrize, triangle_violation_rate,
                         unreachable_readout_stats, weighted_smacof)


def _dist(x: np.ndarray) -> np.ndarray:
    return np.linalg.norm(x[:, None, :] - x[None, :, :], axis=-1)


@pytest.fixture(scope="module")
def config2d():
    rng = np.random.default_rng(0)
    return rng.normal(size=(24, 2))


# -- MDS ---------------------------------------------------------------

def test_smacof_recovers_a_complete_configuration(config2d):
    d = _dist(config2d)
    x, stress = weighted_smacof(d, np.ones_like(d), n_dims=2, seed=0)
    assert stress < 1e-3
    # coordinates are identified only up to isometry, so compare distances
    assert np.allclose(_dist(x), d, atol=1e-3)


def test_smacof_ignores_masked_entries_rather_than_imputing(config2d):
    """
    The point of the weighted variant: entries marked missing must contribute nothing.
    Poisoning them with garbage must not move the solution.
    """
    d = _dist(config2d)
    rng = np.random.default_rng(1)
    drop = rng.random(d.shape) < 0.3
    drop = drop | drop.T
    np.fill_diagonal(drop, False)

    w = (~drop).astype(float)
    np.fill_diagonal(w, 0.0)

    poisoned = d.copy()
    poisoned[drop] = 1e6

    x, stress = weighted_smacof(poisoned, w, n_dims=2, seed=0)
    assert stress < 1e-2
    kept = w > 0
    assert np.allclose(_dist(x)[kept], d[kept], atol=5e-2)


def test_smacof_treats_nan_as_missing(config2d):
    d = _dist(config2d)
    d_nan = d.copy()
    d_nan[0, 5] = d_nan[5, 0] = np.nan
    x, stress = weighted_smacof(d_nan, np.ones_like(d), n_dims=2, seed=0)
    assert np.isfinite(x).all()
    assert stress < 1e-2


# -- disconnection -----------------------------------------------------

def _two_blocks():
    """8 cities in two components of 5 and 3; cross-component distances are infinite."""
    d = np.full((8, 8), np.inf)
    a, b = np.arange(5), np.arange(5, 8)
    rng = np.random.default_rng(2)
    xa, xb = rng.normal(size=(5, 2)), rng.normal(size=(3, 2))
    d[np.ix_(a, a)] = _dist(xa)
    d[np.ix_(b, b)] = _dist(xb)
    np.fill_diagonal(d, 0.0)
    return d


def test_component_labels_finds_the_two_blocks():
    labels = component_labels(np.isfinite(_two_blocks()))
    assert len(set(labels)) == 2
    assert len(set(labels[:5])) == 1 and len(set(labels[5:])) == 1


def test_component_strategy_keeps_the_source_component_not_the_largest():
    d = _two_blocks()
    # source sits in the *smaller* block: the corpus only labels distances from the
    # source, so that is the component the data describes.
    coords, keep, stress, report = reconstruct(d, n_dims=2, strategy="component",
                                               source=6)
    assert set(keep.tolist()) == {5, 6, 7}
    assert report.n_components == 2
    assert report.n_kept == 3 and report.n_total == 8
    assert report.excluded_frac == pytest.approx(5 / 8)
    assert report.entry_missing_frac_before > 0
    assert report.entry_missing_frac_after == 0.0
    assert len(coords) == 3


def test_component_strategy_defaults_to_the_largest_component():
    _, keep, _, report = reconstruct(_two_blocks(), n_dims=2, strategy="component")
    assert set(keep.tolist()) == {0, 1, 2, 3, 4}
    assert report.excluded_frac == pytest.approx(3 / 8)


def test_weighted_strategy_keeps_everything_and_says_what_is_missing():
    _, keep, _, report = reconstruct(_two_blocks(), n_dims=2, strategy="weighted")
    assert len(keep) == 8 and report.excluded_frac == 0.0
    # it declines to invent the cross-component entries rather than filling them
    assert report.entry_missing_frac_after == pytest.approx(
        report.entry_missing_frac_before)
    assert report.entry_missing_frac_after > 0


def test_unknown_strategy_is_refused():
    with pytest.raises(ValueError):
        reconstruct(_two_blocks(), strategy="impute")


def test_keep_component_on_a_fully_connected_matrix_keeps_everything(config2d):
    keep = keep_component(np.isfinite(_dist(config2d)), source=3)
    assert len(keep) == len(config2d)


# -- symmetry ----------------------------------------------------------

def test_symmetrize_reports_asymmetry_and_preserves_missingness():
    d = np.array([[0.0, 10.0, np.inf],
                  [12.0, 0.0, np.inf],
                  [np.inf, np.inf, 0.0]])
    sym, asym = symmetrize(d)
    assert sym[0, 1] == pytest.approx(11.0) and sym[1, 0] == pytest.approx(11.0)
    assert not np.isfinite(sym[0, 2])          # missing both ways stays missing
    assert asym == pytest.approx(2.0 / 11.0)


# -- diagnostics that assume finite distances --------------------------

def test_triangle_rate_skips_triples_with_a_missing_leg():
    """A violation hidden behind a missing entry must not be counted, and the skip must
    be visible in the report rather than silently absorbed."""
    # cities 0,1,2 are equilateral; 3 hangs off 1 and 2 but is unreachable from 0, so
    # every triple whose legs include the (0,3) pair is unjudgeable
    d = np.array([[0.0, 1.0, 1.0, np.inf],
                  [1.0, 0.0, 1.0, 1.0],
                  [1.0, 1.0, 0.0, 1.0],
                  [np.inf, 1.0, 1.0, 0.0]])
    out = triangle_violation_rate(d, max_triples=None)
    assert out["n_triples_skipped_missing"] > 0
    assert out["n_triples_examined"] > 0
    assert out["violation_rate"] == 0.0

    complete = np.array([[0.0, 1.0, 9.0],
                         [1.0, 0.0, 1.0],
                         [9.0, 1.0, 0.0]])
    assert triangle_violation_rate(complete, max_triples=None)["violation_rate"] > 0


def test_on_path_candidates_excludes_unjudgeable_cities():
    # 0 -> 1 -> 2 is the path; city 3 is unreachable from 0
    d = np.array([[0.0, 1.0, 2.0, np.inf],
                  [1.0, 0.0, 1.0, 1.0],
                  [2.0, 1.0, 0.0, 1.0],
                  [np.inf, 1.0, 1.0, 0.0]])
    assert on_path_candidates(d, 0, 2, eps=1e-9).tolist() == [1]
    # an endpoint pair with no finite distance yields nothing rather than everything
    assert on_path_candidates(d, 0, 3, eps=1.0).size == 0


# -- corpus-side accounting --------------------------------------------

def test_unreachable_readout_stats_counts_slots_not_tokens():
    city_ids = np.array([[0, 1, 2, -1]], dtype=np.int32)
    valid = np.array([[False, True, False, False]])       # pos 0 is the source
    corpus = Corpus(city_ids=city_ids, n=np.array([3], dtype=np.int16),
                    source_pos=np.array([0], dtype=np.int16),
                    log_dist=np.array([[np.nan, np.log(100.0), np.nan, np.nan]],
                                      dtype=np.float32),
                    gc_km=np.zeros((1, 4), dtype=np.float32), valid=valid,
                    density_stratum=np.array([0], dtype=np.int8),
                    window_radius_km=np.zeros(1, dtype=np.float32),
                    median_nn_km=np.zeros(1, dtype=np.float32),
                    max_detour=np.zeros(1, dtype=np.float32), meta={"n_cities": 3})

    pred = np.array([[0.0, np.log(100.0), np.log(3000.0), 0.0]])
    out = unreachable_readout_stats(pred, corpus)
    assert out["n_destination_slots"] == 2        # cities 1 and 2; pad and source excluded
    assert out["n_unreachable"] == 1
    assert out["unreachable_frac"] == pytest.approx(0.5)
    assert out["examples_with_any_unreachable"] == pytest.approx(1.0)
    assert out["readout_km"]["mean"] == pytest.approx(3000.0, rel=1e-6)
