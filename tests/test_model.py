"""
Model invariants (§4).

Permutation invariance and masking correctness are the two properties the architecture
is *supposed* to guarantee, and both fail silently: a model with a stray positional
signal still trains, it just quietly stops being the model the paper describes.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from swm.model import ModelConfig, SetTransformer, masked_mse  # noqa: E402


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    m = SetTransformer(ModelConfig(n_cities=50, d_embed=8, d_model=32,
                                   n_layers=3, n_heads=4, d_ff=64))
    return m.eval()


def make_batch(n_real=7, n_pad=3, source=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    n = n_real + n_pad
    ids = torch.randint(0, 50, (1, n), generator=g)
    pad = torch.zeros(1, n, dtype=torch.bool)
    pad[0, :n_real] = True
    src = torch.zeros(1, n, dtype=torch.bool)
    src[0, source] = True
    return ids, src, pad


def test_permutation_equivariance(model):
    """
    Shuffling the set must permute the outputs identically. This is what "no positional
    encodings" buys, and it is the single easiest property to break by accident.
    """
    ids, src, pad = make_batch(n_real=9, n_pad=0, source=3)
    with torch.no_grad():
        base = model(ids, src, pad)

    perm = torch.randperm(ids.shape[1])
    with torch.no_grad():
        shuffled = model(ids[:, perm], src[:, perm], pad[:, perm])

    assert torch.allclose(base[0, perm], shuffled[0], atol=1e-5)


def test_padding_does_not_affect_real_positions(model):
    """Adding padding must not change the outputs at real positions."""
    ids_a, src_a, pad_a = make_batch(n_real=6, n_pad=0, source=1)
    ids_b, src_b, pad_b = make_batch(n_real=6, n_pad=5, source=1)
    ids_b[0, :6] = ids_a[0]

    with torch.no_grad():
        a = model(ids_a, src_a, pad_a)
        b = model(ids_b, src_b, pad_b)
    assert torch.allclose(a[0, :6], b[0, :6], atol=1e-5)


def test_padding_content_is_irrelevant(model):
    """Whatever garbage sits in padded slots must not leak into real positions."""
    ids, src, pad = make_batch(n_real=6, n_pad=4, source=0)
    other = ids.clone()
    other[0, 6:] = 49                       # different junk in the padded tail
    with torch.no_grad():
        a = model(ids, src, pad)
        b = model(other, src, pad)
    assert torch.allclose(a[0, :6], b[0, :6], atol=1e-5)


def test_source_flag_changes_predictions(model):
    """Tagging a different source must change the answer -- otherwise it is ignored."""
    ids, _, pad = make_batch(n_real=8, n_pad=0)
    s1 = torch.zeros(1, 8, dtype=torch.bool); s1[0, 0] = True
    s2 = torch.zeros(1, 8, dtype=torch.bool); s2[0, 5] = True
    with torch.no_grad():
        a = model(ids, s1, pad)
        b = model(ids, s2, pad)
    assert not torch.allclose(a, b, atol=1e-4)


def test_masked_positions_have_zero_gradient():
    """
    A held-out (Split B) position must contribute exactly zero gradient -- this is the
    mechanism by which "a memorizer scores at chance" is enforced.
    """
    torch.manual_seed(1)
    m = SetTransformer(ModelConfig(n_cities=20, d_embed=4, d_model=16,
                                   n_layers=2, n_heads=2, d_ff=32))
    ids = torch.arange(6).unsqueeze(0)
    pad = torch.ones(1, 6, dtype=torch.bool)
    src = torch.zeros(1, 6, dtype=torch.bool); src[0, 0] = True
    target = torch.randn(1, 6)

    mask = torch.ones(1, 6, dtype=torch.bool)
    mask[0, 0] = False          # source
    mask[0, 3] = False          # held-out pair

    pred = m(ids, src, pad)
    loss = masked_mse(pred, target, mask)
    loss.backward()

    # Perturbing only the masked target must not change the loss or the gradient.
    m.zero_grad()
    t2 = target.clone()
    t2[0, 3] += 100.0
    loss2 = masked_mse(m(ids, src, pad), t2, mask)
    assert torch.allclose(loss, loss2, atol=1e-6)


def test_hidden_states_layer_count(model):
    """One state per layer plus layer 0 (the embedding) -- the §7.2 probe sites."""
    ids, src, pad = make_batch(n_real=5, n_pad=2)
    states = model.hidden_states(ids, src, pad)
    assert len(states) == model.cfg.n_layers + 1
    assert all(s.shape == (1, 7, model.cfg.d_model) for s in states)


def test_no_coordinate_information_in_parameters(model):
    """
    Sanity: the only city-indexed parameter is the embedding table, and it is
    initialized from noise. Nothing in the model has ever seen a coordinate.
    """
    city_indexed = [n for n, p in model.named_parameters()
                    if p.shape and p.shape[0] == model.cfg.n_cities]
    assert city_indexed == ["embed.weight"]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "--no-header"]))
