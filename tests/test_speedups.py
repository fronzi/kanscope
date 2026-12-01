"""Checks for the two speed-ups of 0.1.1 (forward-mode Jacobian, vectorised moment convolution).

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
    ([2, 2, 2, 1], "legendre"), ([2, 3, 2], "legendre"),
])
def test_forward_and_reverse_jacobians_agree(widths, basis):
    m, X = _model(widths, basis, seed=len(widths))
    J_fwd = _jacobian(m, X, mode="fwd")
    J_rev = _jacobian(m, X, mode="rev")
    assert J_fwd.shape == J_rev.shape == (len(X) * widths[-1], sum(p.numel() for p in m.parameters()))
    assert float((J_fwd - J_rev).abs().max()) <= 1e-12 * float(J_rev.abs().max())


def test_automatic_jacobian_mode_follows_the_stated_rule(monkeypatch):
    import kanscope.identifiability as ident
    used = []
    monkeypatch.setattr(ident, "jacfwd", lambda f: (used.append("fwd"), torch.func.jacfwd(f))[1])
    monkeypatch.setattr(ident, "jacrev", lambda f: (used.append("rev"), torch.func.jacrev(f))[1])
    small, X = _model([3, 2, 1], "legendre", seed=0)      # P = 43, rows = 300: forward mode
    _jacobian(small, X)
    big, Xb = _model([4, 30, 1], "legendre", seed=1)       # P = 931 > rows / 2: reverse mode
    _jacobian(big, Xb)
    assert used == ["fwd", "rev"]
    with pytest.raises(ValueError):
        _jacobian(small, X, mode="sideways")
