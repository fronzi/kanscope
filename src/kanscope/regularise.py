"""Function-level (gauge-invariant) regularisation of KANs of depth 1 or 2 with a polynomial basis.

The penalty ``smooth`` of ``fit`` acts on coefficients. For depth >= 2 it changes under hidden-node rescalings that
leave f unchanged. The two terms below are constant on gauge orbits (tests/test_stability_tools.py):

    slope = E ||grad f||^2
    curv  = sum_j Var(psi_j) sum_i int phi~_ji''(t)^2 dt + sum_j E[psi~_j''^2],   depth 2, scalar or vector output
            (phi~ = phi / sd(h_j), psi~(u) = psi(mean(h_j) + sd(h_j) u); t = reference coordinate of the fixed input domain)
            sum_i int phi_i''(t)^2 dt                                             depth 1

With curv -> infinity f is linear (inside the domains) and slope is the ridge penalty on its coefficients.
Outside a hidden domain the outer edge is constant: check ``hidden_clamped_fraction``.
Evidence status: invariance is exact; whether it improves models is an open empirical question."""

from __future__ import annotations

import numpy as np
import torch

from .model import KAN, curvature_matrix


def derivative_matrix(basis):
    """D with B_k'(t) = sum_m D[k, m] B_m(t) (exact for polynomial bases)."""
    if not basis.polynomial:
        raise NotImplementedError("function-level penalties need a polynomial basis")
    g, _ = np.polynomial.legendre.leggauss(4 * basis.K + 8)
    t = torch.tensor(g, dtype=torch.float64, requires_grad=True)
    with torch.enable_grad():
        B = basis(t)
        cols = [torch.autograd.grad(B[:, k].sum(), t, retain_graph=True, allow_unused=True)[0] if B.requires_grad else None
                for k in range(basis.K)]
    dB = torch.stack([torch.zeros_like(t) if c is None else c for c in cols], 1).detach()
    return torch.linalg.lstsq(B.detach(), dB).solution.T


class FunctionPenalty:
    """Callable penalty with cached derivative matrices. ``terms(model, X)`` -> (slope, curv)."""

    def __init__(self, model: KAN):
        if model.depth > 2:
            raise NotImplementedError("depth 1 and 2 only")
        dt = model.layers[0].coef.dtype
        self.D = [derivative_matrix(L.basis).to(dt) for L in model.layers]
        self.O = curvature_matrix(model.layers[0].basis).to(dt)

    @staticmethod
    def _jac(L, coef_d, x):
        u = L.a * x + L.b
        inside = ((u >= -1) & (u <= 1)).to(x.dtype)
        return torch.einsum("nik,jik->nji", L.basis(u.clamp(-1.0, 1.0)), coef_d) * (L.a * inside)[:, None, :]

    def terms(self, model, X):
        L = model.layers[0]
        first = torch.einsum("jik,kl,jil->j", L.coef, self.O, L.coef)
        J0 = self._jac(L, L.coef @ self.D[0], X)                                    # d h_j / d x_i
        if model.depth == 1:
            return (J0 ** 2).mean(0).sum(), first.sum()
        N, D = model.layers[1], self.D[1]
        h = L(X)
        s2 = h.var(0, unbiased=False).clamp_min(1e-12)
        E = N.edges(h)
        J1 = self._jac(N, N.coef @ D, h)                                            # psi_kj'(h_j)
        u = N.a * h + N.b
        inside = ((u >= -1) & (u <= 1)).to(h.dtype)
        P2 = torch.einsum("nik,jik->nji", N.basis(u.clamp(-1.0, 1.0)), N.coef @ D @ D) * (N.a ** 2 * inside)[:, None, :]
        slope = (torch.einsum("nkj,nji->nki", J1, J0) ** 2).mean(0).sum()
        curv = (E.var(0, unbiased=False).sum(0) * first / s2).sum() + (s2 ** 2 * (P2 ** 2).mean(0)).sum()
        return slope, curv


@torch.no_grad()
def hidden_clamped_fraction(model: KAN, X):
    """Fraction of (sample, hidden node) pairs outside the domain of the next layer (0 for depth 1)."""
    h, out = X, []
    for l, L in enumerate(model.layers):
        if l:
            out.append(float(L.clamped_fraction(h).mean()))
        h = L(h)
    return max(out) if out else 0.0
