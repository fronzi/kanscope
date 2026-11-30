import numpy as np
import pytest
import torch
from numpy.polynomial import chebyshev as C, legendre as Lg

import kanscope as kl


def test_legendre_matches_numpy():
    t = torch.linspace(-1, 1, 101)
    B = kl.Legendre(7)(t).numpy()
    for k in range(7):
        e = np.zeros(7); e[k] = 1
        assert np.allclose(B[:, k], Lg.legval(t.numpy(), e), atol=1e-13)


def test_chebyshev_matches_numpy():
    t = torch.linspace(-1, 1, 101)
    B = kl.Chebyshev(7)(t).numpy()
    for k in range(7):
        e = np.zeros(7); e[k] = 1
        assert np.allclose(B[:, k], C.chebval(t.numpy(), e), atol=1e-13)


@pytest.mark.parametrize("grid,order", [(3, 1), (5, 2), (8, 3)])
def test_bspline_partition_of_unity_including_endpoints(grid, order):
    B = kl.BSpline(grid, order)
    t = torch.cat([torch.linspace(-1, 1, 2001), torch.tensor([-1.0, 1.0])])
    V = B(t)
    assert V.shape[-1] == grid + order
    assert torch.allclose(V.sum(-1), torch.ones_like(t), atol=1e-13)
    assert (V >= -1e-15).all()


@pytest.mark.parametrize("basis", [kl.Legendre(6), kl.Chebyshev(6), kl.BSpline(5, 3)])
def test_constant_coeffs(basis):
    t = torch.linspace(-1, 1, 301)
    u = basis.constant_coeffs(torch.float64)
    assert torch.allclose(basis(t) @ u, torch.ones_like(t), atol=1e-13)


def test_curvature_matrix_legendre():
    import kanscope as kl
    O = kl.curvature_matrix(kl.Legendre(4))
    # P2'' = 3 -> int 9 dt = 18;  P3'' = 15 t -> int 225 t^2 dt = 150
    assert torch.allclose(torch.diag(O), torch.tensor([0.0, 0.0, 18.0, 150.0]), atol=1e-10)


def test_fit_with_smoothing_and_validation_restores_best():
    import kanscope as kl
    g = torch.Generator().manual_seed(0)
    X = torch.rand(300, 2, generator=g) * 2 - 1
    y = torch.sin(3 * X[:, 0]) + 0.3 * torch.randn(300, generator=g)
    m = kl.KAN([2, 2, 1], K=8, seed=0)
    h = kl.fit(m, X[:200], y[:200], steps=600, smooth=1e-2, val=(X[200:], y[200:]))
    assert h.best_val is not None and 300 <= h.best_step < 600
    with torch.no_grad():
        v = float(((m(X[200:])[:, 0] - y[200:]) ** 2).mean())
    assert abs(v - h.best_val) < 1e-12
