"""Linear anchor: f(x) = b0 + beta . x + g(x), with the linear part fitted first by least squares (linear MOS) and
the KAN g fitted to its residual under the gauge-invariant penalties of regularise.py.

With ``slope`` -> infinity g is constant and f is the least-squares linear model. With ``curvature`` -> infinity g is
linear. The split between beta and g is not unique (g can carry a linear trend); function-level summaries below do not
depend on it. Evidence status: construction tested; benefit on real data not tested."""

from __future__ import annotations

import torch

from ..model import KAN, fit


class AnchoredKAN(torch.nn.Module):
    def __init__(self, beta, b0, kan: KAN):
        super().__init__()
        self.register_buffer("beta", beta)
        self.register_buffer("b0", b0)
        self.kan = kan

    def linear(self, x):
        return x @ self.beta + self.b0

    def forward(self, x):
        return self.linear(x) + self.kan(x)

    @torch.no_grad()
    def nonlinear_fraction(self, X):
        """1 - R^2 of the best linear approximation of f on X, per output: 0 means "linear MOS is enough on these inputs"."""
        F = self(X)
        A = torch.cat([torch.ones(len(X), 1, dtype=X.dtype), X], 1)
        R = F - A @ torch.linalg.lstsq(A, F).solution
        return R.var(0, unbiased=False) / F.var(0, unbiased=False).clamp_min(1e-300)


def fit_anchored(widths, X, y, *, slope: float = 0.0, curvature: float = 0.0, ridge: float = 0.0, K: int = 6, seed: int = 0,
                 domain=None, **fit_kwargs) -> AnchoredKAN:
    """Least-squares (or ridge) linear model, then a KAN on its residual. Returns the sum. ``fit_kwargs`` go to ``fit``."""
    y = y[:, None] if y.ndim == 1 else y
    xm, ym = X.mean(0), y.mean(0)
    A = X - xm
    G = A.T @ A / len(X) + ridge * torch.eye(X.shape[1], dtype=X.dtype)
    beta = torch.linalg.solve(G, A.T @ (y - ym) / len(X))
    b0 = ym - xm @ beta
    if domain is None:
        lo, hi = X.min(0).values, X.max(0).values
        domain = (lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
    kan = KAN(list(widths), K=K, seed=seed, domain=domain)
    fit_kwargs.setdefault("refresh_until", 0.85)
    fit(kan, X, y - (X @ beta + b0), slope=slope, curvature=curvature, **fit_kwargs)
    return AnchoredKAN(beta, b0, kan)
