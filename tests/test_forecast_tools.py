"""Known-answer tests of the probabilistic losses, the resampling helpers and the linear anchor."""
import math

import numpy as np
import torch

import kanscope as ks
from kanscope import resample
from kanscope.experimental import losses

torch.set_default_dtype(torch.float64)


def test_crps_matches_numerical_integral():
    mu, raw, y = 0.3, 0.2, torch.tensor([[1.1]])
    pred = torch.tensor([[mu, raw]])
    sd = float(losses.gaussian_params(pred)[1])
    F = lambda x: 0.5 * (1 + torch.erf((x - mu) / (sd * math.sqrt(2))))
    lo, hi = torch.linspace(-12, 1.1, 200001), torch.linspace(1.1, 12, 200001)     # split at y: the integrand jumps there
    num = torch.trapz(F(lo) ** 2, lo) + torch.trapz((F(hi) - 1) ** 2, hi)
    assert abs(float(losses.gaussian_crps(pred, y)) - float(num)) < 1e-6


def test_pinball_minimiser_is_the_quantile():
    y = torch.randn(20001, 1, generator=torch.Generator().manual_seed(0))
    grid = torch.linspace(-2, 2, 801)
    for q in (0.1, 0.5, 0.9):
        f = losses.pinball([q])
        best = grid[int(torch.stack([f(torch.full_like(y, float(c)), y) for c in grid]).argmin())]
        assert abs(float(best) - float(torch.quantile(y[:, 0], q))) < 0.01
    assert losses.crossing_fraction(torch.tensor([[0.0, 1.0], [1.0, 0.0]])) == 0.5


def test_crps_fit_recovers_mean_and_spread():
    g = torch.Generator().manual_seed(1)
    X = torch.rand(4000, 1, generator=g) * 2 - 1
    y = X[:, 0] + (0.3 + 0.2 * X[:, 0]) * torch.randn(4000, generator=g)
    m = ks.KAN([1, 2], K=4, seed=0)
    ks.fit(m, X, y, steps=2000, lr=2e-2, loss=losses.gaussian_crps)
    with torch.no_grad():
        mu, sd = losses.gaussian_params(m(torch.tensor([[-0.8], [0.8]])))
    assert torch.allclose(mu[:, 0], torch.tensor([-0.8, 0.8]), atol=0.05)
    assert abs(float(sd[0]) / 0.14 - 1) < 0.25 and abs(float(sd[1]) / 0.46 - 1) < 0.25


def test_default_loss_is_unchanged():
    X = torch.rand(200, 3, generator=torch.Generator().manual_seed(0)) * 2 - 1
    y = torch.sin(2 * X[:, 0]) + X[:, 1]
    a, b = ks.KAN([3, 2, 1], K=5, seed=0), ks.KAN([3, 2, 1], K=5, seed=0)
    ks.fit(a, X, y, steps=200)
    ks.fit(b, X, y, steps=200, loss=lambda p, t: ((p - t) ** 2).mean())
    assert all(torch.equal(p, q) for p, q in zip(a.state_dict().values(), b.state_dict().values()))


def test_block_bootstrap_and_folds():
    b = resample.block_ids(100, 7)
    assert b[6] == 0 and b[7] == 1 and b[-1] == 14
    assert list(resample.block_ids(np.array([0.0, 1, 6, 7, 30]), 7)) == [0, 0, 0, 1, 4]
    idx = resample.block_bootstrap(b, np.random.default_rng(0))
    assert len(idx) == 100
    p = 0
    while p < 100:                                                # the resample is a sequence of whole blocks (last one cut)
        rows = np.flatnonzero(b == b[idx[p]])
        assert np.array_equal(idx[p:p + len(rows)], rows[:100 - p])
        p += len(rows)
    F = resample.blocked_folds(100, 5, purge=7)
    assert np.array_equal(np.sort(np.concatenate([te for _, te in F])), np.arange(100))
    for tr, te in F:
        assert np.abs(tr[:, None] - te[None]).min() > 7


def _ols(X, y):
    A = torch.cat([torch.ones(len(X), 1), X], 1)
    return A @ torch.linalg.lstsq(A, y[:, None]).solution


def test_anchor_limit_is_linear_mos():
    g = torch.Generator().manual_seed(2)
    X = torch.randn(600, 3, generator=g)
    y = X @ torch.tensor([1.0, -0.5, 0.2]) + 0.6 * X[:, 0] ** 2 + 0.3 * torch.randn(600, generator=g)
    m = ks.experimental.fit_anchored([3, 1, 1], X, y, slope=1e4, steps=1500)
    with torch.no_grad():
        assert float((m(X) - _ols(X, y)).abs().max()) < 0.02
        assert float(m.nonlinear_fraction(X)) < 1e-3


def test_anchor_finds_the_nonlinear_part():
    g = torch.Generator().manual_seed(2)
    X = torch.randn(600, 3, generator=g)
    y = X @ torch.tensor([1.0, -0.5, 0.2]) + 0.6 * X[:, 0] ** 2 + 0.3 * torch.randn(600, generator=g)
    m = ks.experimental.fit_anchored([3, 1], X, y, curvature=1e-3, steps=1500)
    with torch.no_grad():
        mse, lin = float(((m(X)[:, 0] - y) ** 2).mean()), float(((_ols(X, y)[:, 0] - y) ** 2).mean())
        truth = 0.72 / (1.29 + 0.72)                               # Var(0.6 x^2) = 0.72; linear part 1.29
        assert mse < 0.5 * lin
        assert abs(float(m.nonlinear_fraction(X)) - truth) < 0.08


def test_monotone_quantiles_cannot_cross_and_are_calibrated():
    g = torch.Generator().manual_seed(3)
    assert losses.crossing_fraction(losses.monotone(torch.randn(500, 4, generator=g))) == 0.0
    X = torch.rand(3000, 1, generator=g) * 2 - 1
    y = X[:, 0] + (0.3 + 0.2 * X[:, 0]) * torch.randn(3000, generator=g)
    Xt = torch.rand(5000, 1, generator=g) * 2 - 1
    yt = Xt[:, 0] + (0.3 + 0.2 * Xt[:, 0]) * torch.randn(5000, generator=g)
    m = ks.KAN([1, 3], K=4, seed=0)
    ks.fit(m, X, y, steps=2000, lr=2e-2, loss=losses.pinball([0.1, 0.5, 0.9], monotone_outputs=True))
    with torch.no_grad():
        P = losses.monotone(m(Xt))
    assert losses.crossing_fraction(P) == 0.0
    for k, q in enumerate((0.1, 0.5, 0.9)):
        assert abs(float((yt < P[:, k]).double().mean()) - q) < 0.03


def test_spread_factor_known_answer():
    y = torch.randn(5000, generator=torch.Generator().manual_seed(4))
    raw = math.log(math.expm1(0.5))                                # softplus(raw) = 0.5: spread too small by a factor 2
    assert abs(losses.spread_factor(torch.stack([torch.zeros(5000), torch.full((5000,), raw)], 1), y) - 2.0) < 0.1


def test_penalty_on_a_subset_of_rows_still_gives_the_linear_limit():
    g = torch.Generator().manual_seed(5)
    X = torch.rand(600, 3, generator=g) * 2 - 1
    y = X @ torch.tensor([1.0, -0.5, 0.2]) + 0.8 * X[:, 0] ** 2
    m = ks.KAN([3, 1, 1], K=5, seed=0)
    ks.fit(m, X, y, steps=3000, curvature=10.0, penalty_rows=64, refresh_until=0.85)
    with torch.no_grad():
        assert float((m(X) - _ols(X, y)).abs().max()) < 0.05


def test_collapse_under_a_huge_curvature_weight_is_reported():
    """Known defect: at weight 1e3 the one-node model collapses to a constant instead of reaching the linear fit."""
    import pytest
    g = torch.Generator().manual_seed(5)
    X = torch.rand(600, 3, generator=g) * 2 - 1
    y = X @ torch.tensor([1.0, -0.5, 0.2]) + 0.8 * X[:, 0] ** 2
    with pytest.warns(UserWarning, match="almost constant"):
        ks.fit(ks.KAN([3, 1, 1], K=5, seed=0), X, y, steps=3000, curvature=1e3, refresh_until=0.85)


def test_clamping_warning():
    import pytest
    X = torch.rand(200, 3, generator=torch.Generator().manual_seed(6)) * 2 - 1
    m = ks.KAN([3, 2, 1], K=4, seed=0)
    m.layers[1].set_domain(-1e-3, 1e-3)
    with pytest.warns(UserWarning, match="outside their domain"):
        ks.fit(m, X, X[:, 0], steps=3, refresh_every=None)
