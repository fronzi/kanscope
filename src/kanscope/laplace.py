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

    def edge(self, l: int, j: int, i: int, x, gauge: str = "complement"):
        """Posterior mean and pointwise sd of the canonical edge function phi_ji^(l) at inputs x (1-D).

        gauge="complement" (default, the behaviour of 0.1.1): sd of B(x) c with the coefficient covariance on the
        Euclidean complement of the gauge orbit. The canonical edge is not B(x) c for a perturbed model: centring and the
        scale and shift of the nodes are functions of the parameters too. This sd is therefore not that of the plotted edge
        (about twice too large on a [4, 1, 1] test problem).
        gauge="canonical": delta method on the canonical edge as a function of all parameters, at the training inputs:
        (phi_ji(m_i + s_i u) - mean phi_ji) / s_j, with m, s the training mean and sd of the hidden nodes (u = x for the first
        layer, no division in the last one). Does not depend on the choice of complement. Sign and node order are locally constant."""
        if gauge == "canonical":
            return self._edge_canonical(l, j, i, x)
        if gauge != "complement":
            raise ValueError("gauge must be 'complement' or 'canonical'")
        return self._edge_complement(l, j, i, x)

    def _edge_canonical(self, l, j, i, x):
        m, layers = self.model, self.model.layers
        lay, P = _layout(m)
        u = torch.as_tensor(x, dtype=layers[0].coef.dtype)
        X = self.X.to(u.dtype)

        def part(theta, name):
            off, shape = lay[name]
            return theta[off:off + int(np.prod(shape))].reshape(shape)

        def values(theta):
            h, mu, sd = X, None, None
            for q in range(l):
                L = layers[q]
                h = torch.einsum("nik,jik->nj", L.basis(L.t(h)), part(theta, f"layers.{q}.coef")) + part(theta, f"layers.{q}.bias")
                mu, sd = h.mean(0), h.std(0, unbiased=False)
            L, coef = layers[l], part(theta, f"layers.{l}.coef")
            E = torch.einsum("nik,ik->ni", L.basis(L.t(h)), coef[j])
            grid = u if l == 0 else mu[i] + sd[i] * u
            phi = L.basis(L.t(grid[:, None].expand(-1, L.d_in)))[:, i] @ coef[j, i]
            scale = E.sum(-1).std(unbiased=False) if l < len(layers) - 1 else 1.0
            return (phi - E[:, i].mean()) / scale

        theta = torch.cat([p.detach().reshape(-1) for p in m.parameters()])
        J = torch.func.jacfwd(values)(theta).cpu().numpy()
        sd = np.sqrt(np.maximum(np.einsum("np,pq,nq->n", J, self.cov, J), 0.0))
        return values(theta).cpu().numpy(), sd

    @torch.no_grad()
    def _edge_complement(self, l: int, j: int, i: int, x):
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
