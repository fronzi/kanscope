"""Checks for the speed-ups of 0.1.1 (analytic Jacobian, vectorised moment convolution).

Both are validations: the reference is exact rational arithmetic (convolution) or the previous algorithm
(reverse-mode Jacobian), nothing is fitted.
"""
import importlib
import math
from fractions import Fraction

import numpy as np
import pytest
import torch

import kanscope as kl
from kanscope.identifiability import _jacobian

sobol_module = importlib.import_module("kanscope.sobol")


def _conv2_exact(A, B):
    """out[r, s] = sum_{a<=r, b<=s} C(r,a) C(s,b) A[a,b] B[r-a, s-b] in exact rational arithmetic."""
    R = A.shape[0] - 1
    Af = [[Fraction(float(v)) for v in row] for row in A]
    Bf = [[Fraction(float(v)) for v in row] for row in B]
    out = np.empty_like(A)
    for r in range(R + 1):
        for s in range(R + 1):
            out[r, s] = float(sum(math.comb(r, a) * math.comb(s, b) * Af[a][b] * Bf[r - a][s - b]
                                  for a in range(r + 1) for b in range(s + 1)))
    return out


def _conv2_loops(A, B):
    """The algorithm used up to 0.1.0, kept here as a second reference."""
    R = A.shape[0] - 1
    out = np.zeros_like(A)
    for r in range(R + 1):
        for s in range(R + 1):
            out[r, s] = sum(math.comb(r, a) * math.comb(s, b) * A[a, b] * B[r - a, s - b]
                            for a in range(r + 1) for b in range(s + 1))
    return out


@pytest.mark.parametrize("R", [0, 1, 2, 5, 7, 12, 20])
def test_moment_convolution_matches_exact_arithmetic(R):
    rng = np.random.default_rng(R)
    for _ in range(5):
        # moment-like arrays: entries spread over several orders of magnitude, mixed signs
        A = rng.normal(size=(R + 1, R + 1)) * 10.0 ** rng.uniform(-3, 3, size=(R + 1, R + 1))
        B = rng.normal(size=(R + 1, R + 1)) * 10.0 ** rng.uniform(-3, 3, size=(R + 1, R + 1))
        exact = _conv2_exact(A, B)
        scale = np.abs(exact).max()
        new = sobol_module._conv2(A, B)
        assert np.abs(new - exact).max() <= 1e-14 * scale
        assert np.abs(new - _conv2_loops(A, B)).max() <= 1e-14 * scale


def _model(widths, basis, seed):
    d = widths[0]
    kw = {"K": 6} if basis != "bspline" else {"grid": 5}
    m = kl.KAN(widths, basis=basis, seed=seed, domain=(-torch.ones(d), torch.ones(d)), init_scale=0.5, **kw)
    X = torch.rand(300, d, generator=torch.Generator().manual_seed(seed)) * 2 - 1
    return m, X


@pytest.mark.parametrize("widths,basis", [
    ([3, 1], "legendre"), ([2, 2, 1], "legendre"), ([3, 2, 1], "chebyshev"), ([3, 2, 1], "bspline"),
    ([2, 2, 2, 1], "legendre"), ([2, 3, 2], "legendre"), ([2, 3, 2, 2], "bspline"),
])
@pytest.mark.parametrize("hidden_domain", [(-3.0, 3.0), (-0.2, 0.2)])     # the second clamps hidden units
def test_analytic_jacobian_matches_automatic_differentiation(widths, basis, hidden_domain):
    d = widths[0]
    kw = {"K": 6} if basis != "bspline" else {"grid": 5}
    m = kl.KAN(widths, basis=basis, seed=len(widths), domain=(-torch.ones(d), torch.ones(d)),
               hidden_domain=hidden_domain, init_scale=0.5, **kw)
    X = torch.rand(300, d, generator=torch.Generator().manual_seed(1)) * 2.4 - 1.2    # some inputs outside the box
    J = _jacobian(m, X)
    J_rev = _jacobian(m, X, mode="rev")
    J_fwd = _jacobian(m, X, mode="fwd")
    assert J.shape == J_rev.shape == (len(X) * widths[-1], sum(p.numel() for p in m.parameters()))
    scale = float(J_rev.abs().max())
    assert float((J - J_rev).abs().max()) <= 1e-12 * scale
    assert float((J_fwd - J_rev).abs().max()) <= 1e-12 * scale
    with pytest.raises(ValueError):
        _jacobian(m, X, mode="sideways")


def test_forced_quadrature_refuses_a_grid_that_is_too_large():
    m = kl.KAN([6, 2, 1], K=8, seed=0)
    with pytest.raises(ValueError, match="max_grid"):
        kl.sobol(m, method="quadrature")
