"""Laplace posterior of a KAN on the gauge quotient.

Model: y = f(x; theta) + eps, eps ~ N(0, sigma^2), Gaussian prior theta ~ N(theta_hat, (lambda sigma^2)^-1 I) on the
directions orthogonal to the gauge orbit. Linearising f around the trained theta_hat (generalised Gauss-Newton),
    Sigma = sigma^2 Q_perp (Q_perp^T (J^T J + lambda I) Q_perp)^-1 Q_perp^T,
where Q_perp is an orthonormal basis of the complement of the analytic gauge tangent space V_G (kanscope.gauge_basis).
Along gauge directions f does not change and the likelihood is flat: the posterior is defined on the quotient, and
Sigma is zero along V_G by construction. sigma^2 is the residual mean square (N - p_eff dof correction).

The model is put in canonical gauge first, so edge functions are comparable across seeds; ``edge`` returns the
posterior mean and pointwise standard deviation of one canonical edge function, and the coefficient covariance used
by kanscope.symbolic. The Gauss-Newton Laplace approximation is local: it ignores other basins (kanscope.basins) and is
exact only for models linear in their parameters (depth 1).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .gauge import canonicalize
from .identifiability import _jacobian, _layout, gauge_basis
from .model import KAN


@dataclass
class LaplacePosterior:
    model: KAN                  # canonical copy
    X: torch.Tensor
    sigma2: float
    lam: float
    cov: np.ndarray             # (P, P) on the gauge quotient
    p_eff: float                # effective number of parameters tr(J^T J (J^T J + lambda)^-1) on the quotient
    excess_warning: bool

    def edge_coef(self, l: int, j: int, i: int):
        """Mean and covariance of the coefficients of edge (l, j, i): ((K,), (K, K))."""
        lay, _ = _layout(self.model)
        off, shape = lay[f"layers.{l}.coef"]
        K = shape[2]
        s = off + (j * shape[1] + i) * K
        c = self.model.layers[l].coef[j, i].detach().cpu().numpy()
        return c, self.cov[s:s + K, s:s + K]

    @torch.no_grad()
    def edge(self, l: int, j: int, i: int, x):
        """Posterior mean and pointwise sd of the canonical edge function phi_ji^(l) at inputs x (1-D)."""
        L = self.model.layers[l]
        x = torch.as_tensor(x, dtype=L.coef.dtype)
        B = L.basis(L.t(x[:, None].expand(-1, L.d_in)))[:, i, :].cpu().numpy()      # (n, K)
        c, C = self.edge_coef(l, j, i)
        return B @ c, np.sqrt(np.maximum(np.einsum("nk,kl,nl->n", B, C, B), 0.0))

    def edge_inputs(self, l: int):
        """Training-data inputs of layer l in the canonical model: (N, d_in)."""
        with torch.no_grad():
            return self.model.activations(self.X)[l]


def laplace_posterior(model: KAN, X, y, *, prior_precision: float = 1e-6, max_samples: int = 4000) -> LaplacePosterior:
    """Gauss-Newton Laplace posterior on the gauge quotient of the canonical form of ``model`` (see module doc).
    prior_precision lambda is relative to the data term: the prior is N(theta_hat, sigma^2 / lambda)."""
    X = torch.as_tensor(X)[:max_samples]
    y = torch.as_tensor(y).reshape(len(torch.as_tensor(y)), -1)[:max_samples]
    m, _ = canonicalize(model, X)
    with torch.no_grad():
        r = (m(X) - y).cpu().numpy()
    J = _jacobian(m, X).cpu().numpy()
    P = J.shape[1]
    V, _ = gauge_basis(m)
    V = V.cpu().numpy()
    resid_g = np.linalg.norm(J @ V, axis=0) / (np.linalg.norm(J, 2) * np.linalg.norm(V, axis=0))
    U, s, _ = np.linalg.svd(V, full_matrices=True)
    g = int((s > 1e-12 * s[0]).sum())
    Qp = U[:, g:]                                                    # complement of the gauge tangent space
    A = Qp.T @ (J.T @ J) @ Qp
    lam = prior_precision * np.trace(A) / A.shape[0]
    Ainv = np.linalg.inv(A + lam * np.eye(A.shape[0]))
    p_eff = float(np.trace(A @ Ainv))
    n = r.size
    sigma2 = float((r ** 2).sum() / max(n - p_eff, 1.0))
    cov = sigma2 * Qp @ Ainv @ Qp.T
    ev = np.linalg.eigvalsh(A)
    excess = bool((ev < 1e-9 * ev.max()).sum() > 0)
    lp = LaplacePosterior(m, X, sigma2, lam, cov, p_eff, excess)
    if float(resid_g.max()) > 1e-8:
        lp.excess_warning = True                                     # gauge broken (clamping): quotient not exact
    return lp
