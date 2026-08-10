"""
The pair-MLP baseline (§5) and the coverage mask of the ordering ceiling (§5.2).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from swm.baselines import (PairMLP, SetBlindTripletOracle,  # noqa: E402
                           match_hidden_width, pair_mlp_param_count)
from swm.dataset import Corpus  # noqa: E402
from swm.evaluate import TripletSet  # noqa: E402


def make_corpus(n_examples=40, n=6, n_cities=12, seed=0) -> Corpus:
    rng = np.random.default_rng(seed)
    city_ids = np.stack([rng.choice(n_cities, size=n, replace=False)
                         for _ in range(n_examples)]).astype(np.int32)
    log_dist = rng.uniform(4.0, 8.0, size=(n_examples, n)).astype(np.float32)
    valid = np.ones((n_examples, n), dtype=bool)
    src = np.zeros(n_examples, dtype=np.int16)
    valid[np.arange(n_examples), src.astype(np.int64)] = False
    log_dist[~valid] = np.nan
    return Corpus(city_ids=city_ids, n=np.full(n_examples, n, dtype=np.int16),
                  source_pos=src, log_dist=log_dist,
                  gc_km=np.exp(log_dist), valid=valid,
                  density_stratum=np.zeros(n_examples, dtype=np.int8),
                  window_radius_km=np.zeros(n_examples, dtype=np.float32),
                  median_nn_km=np.zeros(n_examples, dtype=np.float32),
                  max_detour=np.zeros(n_examples, dtype=np.float32),
                  meta={"n_cities": n_cities})


# -- parameter matching -------------------------------------------------

def test_param_count_matches_a_hand_computed_case():
    # embedding 10*4 + Linear(8->5) + Linear(5->1)
    assert pair_mlp_param_count(10, 4, 5, 1) == 40 + (8 * 5 + 5) + (5 + 1)


def test_match_hidden_width_is_the_smallest_width_that_reaches_the_budget():
    target = 1_205_121
    h = match_hidden_width(800, 16, 3, target)
    assert pair_mlp_param_count(800, 16, h, 3) >= target
    assert pair_mlp_param_count(800, 16, h - 1, 3) < target
    # and the match is tight enough to call the budgets comparable
    assert pair_mlp_param_count(800, 16, h, 3) / target < 1.01


def test_pair_mlp_requires_a_width_or_a_budget():
    with pytest.raises(ValueError):
        PairMLP(n_cities=10, d_embed=4)


# -- the baseline itself ------------------------------------------------

def test_pair_mlp_trains_and_predicts_everywhere_real():
    pytest.importorskip("torch")
    corpus = make_corpus()
    mask = corpus.valid.copy()
    mlp = PairMLP(n_cities=corpus.n_cities, d_embed=4, n_hidden=2, hidden=16, seed=0)
    mlp.fit(corpus, mask, steps=50, batch_size=64, device="cpu", verbose=False)

    pred = mlp.predict(corpus)
    real = corpus.city_ids >= 0
    assert np.isfinite(pred[real]).all()
    assert mlp.embedding_table.shape == (corpus.n_cities, 4)


def test_pair_mlp_is_set_blind_by_construction():
    """
    The property the baseline exists to have: the same (source, destination) pair gets
    the same prediction no matter which other cities share the example. If that ever
    stops being true the baseline is no longer bounded by the §5.2 ceilings.
    """
    pytest.importorskip("torch")
    corpus = make_corpus()
    mlp = PairMLP(n_cities=corpus.n_cities, d_embed=4, n_hidden=2, hidden=16, seed=0)
    mlp.fit(corpus, corpus.valid, steps=50, batch_size=64, device="cpu", verbose=False)
    pred = mlp.predict(corpus)

    seen: dict[tuple[int, int], float] = {}
    for e in range(corpus.n_examples):
        s = int(corpus.city_ids[e, int(corpus.source_pos[e])])
        for t in range(corpus.n_max):
            d = int(corpus.city_ids[e, t])
            if d < 0 or not corpus.valid[e, t]:
                continue
            prev = seen.setdefault((s, d), float(pred[e, t]))
            assert prev == pytest.approx(float(pred[e, t]), abs=1e-6)


def test_pair_mlp_sees_exactly_the_masked_in_positions():
    """
    The Split-B defence rests on held-out pairs contributing *nothing*. For the pair MLP
    that is enforced by `_pairs`, not by a loss mask, so it is worth asserting directly:
    a city masked out as a destination everywhere must never appear in the training set.
    """
    corpus = make_corpus()
    mask = corpus.valid.copy()
    banned = 3
    mask[corpus.city_ids == banned] = False

    src, dst, y = PairMLP._pairs(corpus, mask)
    assert len(src) == int(mask.sum())
    assert banned not in set(dst.tolist())
    assert np.isfinite(y).all()


# -- ceiling coverage ---------------------------------------------------

def test_covered_mask_agrees_with_the_score_it_is_derived_from():
    corpus = make_corpus()
    rng = np.random.default_rng(1)
    ex = rng.integers(0, corpus.n_examples, size=60)
    b = rng.integers(1, corpus.n_max, size=60)
    c = (b % (corpus.n_max - 1)) + 1
    keep = b != c
    ex, b, c = ex[keep], b[keep], c[keep]
    label = (corpus.log_dist[ex, b] > corpus.log_dist[ex, c]).astype(np.int8)
    ts = TripletSet(example=ex, b=b, c=c, label=label,
                    margin=np.ones(len(ex), dtype=np.float32),
                    adversarial=np.ones(len(ex), dtype=bool),
                    density_stratum=np.zeros(len(ex), dtype=np.int8), meta={})

    oracle = SetBlindTripletOracle().fit(corpus, corpus.valid, ts)
    cov = oracle.covered_mask(corpus, ts)
    assert int(cov.sum()) == oracle.score(corpus, ts)["n_covered"]
