"""Univariate bases on the reference interval t in [-1, 1].

Every basis maps t of shape (...) to values of shape (..., K) and exposes
``constant_coeffs()``: coefficients u with sum_k u_k B_k(t) = 1 on [-1, 1]
(needed for exact constant-gauge operations).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class Basis(nn.Module):
    K: int
    polynomial: bool = False   # span closed under affine reparametrisation of t

    def constant_coeffs(self, dtype=None, device=None) -> torch.Tensor:
        raise NotImplementedError


class Legendre(Basis):
    polynomial = True

    def __init__(self, K: int):
        super().__init__()
        if K < 1:
            raise ValueError("K >= 1")
        self.K = K

    def forward(self, t):
        P = [torch.ones_like(t)]
        if self.K > 1:
            P.append(t)
        for n in range(1, self.K - 1):
            P.append(((2 * n + 1) * t * P[n] - n * P[n - 1]) / (n + 1))
        return torch.stack(P, -1)

    def constant_coeffs(self, dtype=None, device=None):
        u = torch.zeros(self.K, dtype=dtype, device=device)
        u[0] = 1.0
        return u

    def extra_repr(self):
        return f"K={self.K}"


class Chebyshev(Legendre):
    def forward(self, t):
        T = [torch.ones_like(t)]
        if self.K > 1:
            T.append(t)
        for n in range(1, self.K - 1):
            T.append(2 * t * T[n] - T[n - 1])
        return torch.stack(T, -1)


class BSpline(Basis):
    """Uniform B-splines of degree ``order`` on ``grid`` intervals of [-1, 1]; K = grid + order.

    Partition of unity holds on [-1, 1]. The span is NOT closed under affine maps of t
    with fixed knots (relevant for gauge/identifiability, see kanscope.identifiability).
    """

    def __init__(self, grid: int = 8, order: int = 3):
        super().__init__()
        self.grid, self.order = grid, order
        self.K = grid + order
        h = 2.0 / grid
        self.register_buffer("knots", -1.0 + h * torch.arange(-order, grid + order + 1, dtype=torch.float64))

    def forward(self, t):
        kn = self.knots.to(t.dtype)
        tt = t[..., None]
        B = ((tt >= kn[:-1]) & (tt < kn[1:])).to(t.dtype)
        # t = 1 falls in [1, 1 + h) of the extended knot vector: partition of unity still holds
        # there, because the only missing basis function starts at t = 1 with value 0.
        for p in range(1, self.order + 1):
            left = (tt - kn[: -(p + 1)]) / (kn[p:-1] - kn[: -(p + 1)])
            right = (kn[p + 1:] - tt) / (kn[p + 1:] - kn[1:-p])
            B = left * B[..., :-1] + right * B[..., 1:]
        return B

    def constant_coeffs(self, dtype=None, device=None):
        return torch.ones(self.K, dtype=dtype, device=device)

    def extra_repr(self):
        return f"grid={self.grid}, order={self.order}"


def make_basis(name: str, K: int = 8, grid: int = 8, order: int = 3) -> Basis:
    name = name.lower()
    if name == "legendre":
        return Legendre(K)
    if name == "chebyshev":
        return Chebyshev(K)
    if name in ("bspline", "b-spline", "spline"):
        return BSpline(grid, order)
    raise ValueError(f"unknown basis {name!r}")
