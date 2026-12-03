"""Known-answer tests of the single-direction search and of stuck_check (kanscope.starts). No training is run."""
import numpy as np
import pytest
import torch

import kanscope as ks
from kanscope.gauge import random_gauge
from kanscope.starts import pursuit, stuck_check

torch.set_default_dtype(torch.float64)
W0 = np.array([0.6, 0.0, -0.5, -0.6])


def data(kind, n=1000, noise=0.5, seed=0):
    r = np.random.default_rng(seed)
    X = r.uniform(-1, 1, (n, 4)) * 1.7
    f = {"bump": np.exp(-(X @ W0) ** 2 * 2), "linear": X @ W0, "additive": X[:, 0] ** 2 + np.sin(2 * X[:, 1]),
         "null": np.zeros(n)}[kind]
    s = f.std() if f.std() > 0 else 1.0
    return X, f / s + noise * r.normal(size=n)


def additive_ls(X, y, K=6):
    """Depth-1 KAN at its least-squares solution: the best additive model."""
    m = ks.KAN([4, 1], K=K, seed=0, domain=(-1.8, 1.8))
    L, Xt = m.layers[0], torch.tensor(X)
    with torch.no_grad():
        D = np.c_[L.basis(L.t(Xt)).numpy().reshape(len(X), -1), np.ones(len(X))]
        c = np.linalg.lstsq(D, y, rcond=None)[0]
        L.coef.copy_(torch.tensor(c[:-1]).reshape(1, 4, K))
        L.bias.copy_(torch.tensor(c[-1:]))
    return m


def index_model(X, y, w, K=6):
    """[4, 1, 1] with linear inner edges along w and a least-squares outer edge."""
    m = ks.KAN([4, 1, 1], K=K, seed=0, domain=(-1.8, 1.8))
    Xt = torch.tensor(X)
    with torch.no_grad():
        L0, L1 = m.layers
        B = L0.basis(L0.t(Xt))
        L0.coef.zero_(), L0.bias.zero_()
        for i in range(4):
            L0.coef[0, i] = torch.linalg.lstsq(B[:, i], (float(w[i]) * Xt[:, i])[:, None]).solution[:, 0]
        h = L0(Xt)
        L1.set_domain(h.min(0).values - .1, h.max(0).values + .1)
        L1.coef[0, 0] = torch.linalg.lstsq(L1.basis(L1.t(h))[:, 0], torch.tensor(y)[:, None]).solution[:, 0]
        L1.bias.zero_()
    return m


def test_pursuit_finds_an_even_index():
    X, y = data("bump")
    p = pursuit(X, y)
    assert abs(np.corrcoef(X @ p.directions[0], X @ W0)[0, 1]) > 0.98
    assert np.allclose((X @ p.directions.T).std(0, ddof=1), 1.0, atol=1e-6) and (np.diff(p.mse) >= 0).all()
    assert np.allclose(pursuit(X, y).directions, p.directions)           # deterministic


def test_alarm_on_a_planted_additive_solution():
    X, y = data("bump")
    r = stuck_check(additive_ls(X, y), X, y)
    assert r.stuck and r.pursuit_mse < r.model_mse and "POSSIBLY STUCK" in r.summary()
    Xv, yv = data("bump", seed=1)
    assert stuck_check(additive_ls(X, y), X, y, val=(Xv, yv)).stuck


def test_no_alarm_on_the_right_model():
    X, y = data("bump")
    r = stuck_check(index_model(X, y, W0), X, y)
    assert not r.stuck and "no alarm" in r.summary()


@pytest.mark.parametrize("kind", ["linear", "additive", "null"])
def test_no_alarm_where_the_additive_model_is_right(kind):
    for seed in range(5):
        X, y = data(kind, seed=seed)
        assert not stuck_check(additive_ls(X, y), X, y).stuck, (kind, seed)


def test_gauge_invariance_and_inputs():
    X, y = data("bump")
    m = index_model(X, y, np.array([1.0, 1.0, 0.0, 0.0]))
    a = stuck_check(m, X, y)
    b = stuck_check(random_gauge(m, torch.Generator().manual_seed(0)), torch.tensor(X), torch.tensor(y)[:, None])
    assert a.stuck and abs(a.z - b.z) < 1e-6
    with pytest.raises(ValueError):
        stuck_check(ks.KAN([4, 2], K=4, seed=0), X, y)
