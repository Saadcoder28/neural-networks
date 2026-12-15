"""Checks the hand-written backward pass against numerical gradients."""
import numpy as np
import pytest

from neural_network import TwoLayerNN, Vectoriser


@pytest.mark.parametrize("name", ["W1", "b1", "W2", "b2"])
def test_gradients_match_finite_differences(name):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(6, 5))
    y = np.array([0, 1, 1, 0, 1, 0])
    model = TwoLayerNN(input_dim=5, hidden_dim=4)
    model.W1 = rng.normal(size=model.W1.shape)
    model.W2 = rng.normal(size=model.W2.shape)

    model.forward(X)
    model.backward(X, y)
    analytic = getattr(model, "d" + name)

    param = getattr(model, name)
    numeric = np.zeros_like(param)
    eps = 1e-5
    for i in np.ndindex(param.shape):
        original = param[i]
        param[i] = original + eps
        up = model.xent(model.forward(X), y)
        param[i] = original - eps
        down = model.xent(model.forward(X), y)
        param[i] = original
        numeric[i] = (up - down) / (2 * eps)

    np.testing.assert_allclose(analytic, numeric, atol=1e-6)


def test_forward_returns_probabilities():
    X = np.random.default_rng(0).normal(size=(3, 5))
    probs = TwoLayerNN(input_dim=5, hidden_dim=4).forward(X)
    assert probs.shape == (3, 2)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0)


def test_vectoriser_counts_tokens_and_maps_unknowns():
    v = Vectoriser([["good", "good", "film"]], vocab_size=3)
    vec = v.encode(["good", "good", "unseen"])
    assert vec[v.stoi["good"]] == 2
    assert vec[0] == 1
