"""
Draw-time Split B (§30b).

Split B is the evidence separating *pair-level* from *example-level* memorisation, so
the properties below are the ones the claim rests on. They are asserted rather than
assumed because the old saved-corpus Split B has no fresh-per-batch analogue and must
not be quoted as carrying over (§27f).

    pytest tests/test_splitb_drawtime.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from swm.model import ModelConfig, SetTransformer, masked_mse   # noqa: E402
from swm.splits import PairHoldout                              # noqa: E402
from swm.train import _tensors_stream                           # noqa: E402


def test_realised_fraction_matches_target():
    ph = PairHoldout(9521, frac=0.05, seed=0)
    rng = np.random.default_rng(0)
    i, j = rng.integers(0, 9521, 200_000), rng.integers(0, 9521, 200_000)
    assert abs(ph.held(i, j).mean() - 0.05) < 0.002


@pytest.mark.parametrize("frac", [0.01, 0.10, 0.25])
def test_fraction_tracks_the_knob(frac):
    ph = PairHoldout(9521, frac=frac, seed=3)
    rng = np.random.default_rng(1)
    i, j = rng.integers(0, 9521, 200_000), rng.integers(0, 9521, 200_000)
    assert abs(ph.held(i, j).mean() - frac) < max(0.003, 0.05 * frac)


def test_order_independent():
    """`held(a,b)` must equal `held(b,a)`, or a pair is withheld one way only."""
    ph = PairHoldout(9521, 0.05, 0)
    rng = np.random.default_rng(2)
    i, j = rng.integers(0, 9521, 50_000), rng.integers(0, 9521, 50_000)
    assert np.array_equal(ph.held(i, j), ph.held(j, i))


def test_deterministic_across_instances_and_processes():
    """
    The whole point of a rule over a set: every worker must agree without sharing state.
    Reconstructing from `as_dict` must reproduce it exactly.
    """
    ph = PairHoldout(9521, 0.05, 7)
    rng = np.random.default_rng(3)
    i, j = rng.integers(0, 9521, 50_000), rng.integers(0, 9521, 50_000)
    assert np.array_equal(ph.held(i, j), PairHoldout(9521, 0.05, 7).held(i, j))
    assert np.array_equal(ph.held(i, j), PairHoldout.from_dict(ph.as_dict()).held(i, j))


def test_different_seeds_give_different_holdouts():
    ph0, ph1 = PairHoldout(9521, 0.05, 0), PairHoldout(9521, 0.05, 1)
    rng = np.random.default_rng(4)
    i, j = rng.integers(0, 9521, 50_000), rng.integers(0, 9521, 50_000)
    assert 0.05 < (ph0.held(i, j) != ph1.held(i, j)).mean() < 0.15


def test_withheld_everywhere_it_appears():
    """
    The property that makes Split B evidence about pairs rather than examples: a
    withheld pair must be withheld in *every* subset it turns up in, not a random 5% of
    its appearances. Simulated over many synthetic subsets containing the same pair.
    """
    ph = PairHoldout(500, 0.20, seed=11)
    a, b = 7, 199
    if not ph.held(a, b):
        a, b = next((x, y) for x in range(500) for y in range(x + 1, 500)
                    if ph.held(x, y))
    rng = np.random.default_rng(5)
    for _ in range(200):
        others = rng.choice([c for c in range(500) if c not in (a, b)], 20,
                            replace=False)
        rows = np.sort(np.concatenate([[a, b], others]))
        src = int(np.nonzero(rows == a)[0][0])
        m = ph.mask_for_example(rows, src)
        assert m[np.nonzero(rows == b)[0][0]], "withheld pair leaked into supervision"


def test_source_position_never_masked():
    ph = PairHoldout(500, 0.9, seed=2)          # withhold almost everything
    rows = np.arange(10)
    for src in range(10):
        assert not ph.mask_for_example(rows, src)[src]


def test_withheld_positions_receive_exactly_zero_gradient():
    """
    §4.3's guarantee, re-asserted for the streaming path: a withheld *readout position*
    contributes exactly zero -- not 'small' -- to the loss gradient.

    The guarantee is about POSITIONS, not cities, and the distinction is the whole
    design. A city sitting at a withheld position still shapes the predictions at every
    other position through attention, and still receives embedding gradient from doing
    so. That is not a leak: it is the stepping-stone mechanism the task is built on
    (§3.2). What Split B withholds is *supervision of that pair's distance*, never the
    city's presence. An earlier version of this test asserted zero embedding gradient
    for such cities and failed correctly -- the assertion, not the code, was wrong.
    """
    torch.manual_seed(0)
    B, n, V = 4, 12, 60
    rng = np.random.default_rng(0)
    ph = PairHoldout(V, frac=0.5, seed=0)
    city_ids = np.stack([rng.choice(V, n, replace=False)
                         for _ in range(B)]).astype(np.int32)
    source_pos = rng.integers(0, n, B).astype(np.int16)
    valid = np.ones((B, n), bool)
    for e in range(B):
        valid[e, source_pos[e]] = False
    held = np.stack([ph.mask_for_example(city_ids[e], int(source_pos[e]))
                     for e in range(B)])
    assert held.any() and (~held & valid).any(), "degenerate fixture"

    batch = {"city_ids": city_ids, "source_pos": source_pos, "valid": valid,
             "held_b": held, "log_dist": rng.normal(size=(B, n)).astype(np.float32),
             "n": np.full(B, n, np.int16)}
    ids, src, pad, y, m = _tensors_stream(batch, 0.0, 1.0, "cpu")

    # the mask the loss actually uses is valid & ~held -- Split B applied, not ignored
    assert np.array_equal(m.numpy() > 0, valid & ~held)

    model = SetTransformer(ModelConfig(n_cities=V, d_embed=8, d_model=16, n_layers=2,
                                       n_heads=2, d_ff=32))
    pred = model(ids, src, pad)
    pred.retain_grad()
    masked_mse(pred, y, m).backward()

    gp = pred.grad.detach().numpy()
    assert np.all(gp[held] == 0.0), "a withheld position contributed loss gradient"
    assert np.all(gp[~valid] == 0.0), "an invalid position contributed loss gradient"
    assert np.any(gp[valid & ~held] != 0.0), "supervised positions got no gradient"


def test_withheld_pair_still_participates_as_a_stepping_stone():
    """
    The complement of the test above, asserted so the two cannot be confused: a city at
    a withheld position DOES receive embedding gradient, because it still informs the
    other predictions. If this ever became zero, Split B would be removing the city
    from the set rather than removing its label, and the corpus would no longer be the
    same task.
    """
    torch.manual_seed(0)
    B, n, V = 4, 12, 60
    rng = np.random.default_rng(0)
    ph = PairHoldout(V, frac=0.5, seed=0)
    city_ids = np.stack([rng.choice(V, n, replace=False)
                         for _ in range(B)]).astype(np.int32)
    source_pos = rng.integers(0, n, B).astype(np.int16)
    valid = np.ones((B, n), bool)
    for e in range(B):
        valid[e, source_pos[e]] = False
    held = np.stack([ph.mask_for_example(city_ids[e], int(source_pos[e]))
                     for e in range(B)])
    batch = {"city_ids": city_ids, "source_pos": source_pos, "valid": valid,
             "held_b": held, "log_dist": rng.normal(size=(B, n)).astype(np.float32),
             "n": np.full(B, n, np.int16)}
    ids, src, pad, y, m = _tensors_stream(batch, 0.0, 1.0, "cpu")
    model = SetTransformer(ModelConfig(n_cities=V, d_embed=8, d_model=16, n_layers=2,
                                       n_heads=2, d_ff=32))
    masked_mse(model(ids, src, pad), y, m).backward()
    g = model.embed.weight.grad
    held_cities = {int(city_ids[e, t]) for e in range(B) for t in range(n)
                   if held[e, t]}
    assert any(torch.count_nonzero(g[c]) > 0 for c in held_cities), \
        "no withheld-position city received gradient -- Split B is deleting cities, " \
        "not just their labels"
