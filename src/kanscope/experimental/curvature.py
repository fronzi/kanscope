"""Nested tests of the shape of one edge on the gauge quotient: "is it absent?" and "is it a straight line?".

The form posterior (kanscope.symbolic) compares named forms with each other. Forms with a free shape parameter
(sqrt, log, exp) contain the straight line as a limit, so they take probability from "linear" on a linear edge, and on
a pure-noise edge some form always fits. A nested test asks the simpler question first and needs no library.

For edge (l, j, i) of the canonical model, with coefficients c (K numbers) and Laplace covariance C on the gauge
quotient (kanscope.laplace):

    H0_zero   : c in span{u0}            (u0 = coefficients of the constant; the edge is constant, i.e. absent)
    H0_linear : c in span{u0, c_x}       (B c_x = x on the edge's training inputs; the edge is a straight line)

With M an orthonormal basis of the complement of the null space, the Wald statistic is
    W = (M c)^T (M C M^T)^+ (M c),      F = W / df,      df = rank(M C M^T),
referred to F(df, n - p_eff), because C carries the estimated noise variance. W does not depend on the choice of M.
Both hypotheses are gauge invariant: a shift of constants and an affine map of a hidden node send constants to
constants and straight lines to straight lines.

For a model that is linear in its parameters (depth 1) at the least-squares solution, F equals the classical nested
F statistic (tests/test_curvature.py). For deeper models the test is local (Gauss-Newton) and conditional on the
fitted basin; its size and power must be measured, not assumed.

Not covered: a penalty used in training (``smooth``, ``curvature``) pulls edges towards straight lines and is not in
the covariance, so the linearity test loses power under a strong penalty.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy import stats

from ..laplace import LaplacePosterior, laplace_posterior


@dataclass
class EdgeTest:
    edge: tuple
    f_zero: float
    df_zero: int
    p_zero: float
    f_linear: float
    df_linear: int
    p_linear: float
    df_resid: float
    alpha: float
    linear_fit_residual: float      # relative error of representing x in the edge basis (should be ~0)

    @property
    def label(self) -> str:
        """'absent' if the edge is not distinguishable from a constant at level alpha; 'linear' if it is, but not
        from a straight line; 'nonlinear' otherwise. 'absent' and 'linear' mean "not rejected", not "proven"."""
        if not self.p_zero < self.alpha:
            return "absent"
        return "nonlinear" if self.p_linear < self.alpha else "linear"


def _wald(c, C, null, df_resid):
    """F statistic, df and p-value of H0: c in span(null columns)."""
    Q, _ = np.linalg.qr(np.column_stack([null, np.eye(len(c))]))
    M = Q[:, null.shape[1]:len(c)].T
    v, S = M @ c, M @ C @ M.T
    S = 0.5 * (S + S.T)
    w, U = np.linalg.eigh(S)
    keep = w > 1e-10 * w.max() if w.max() > 0 else np.zeros(len(w), bool)
    df = int(keep.sum())
    if df == 0:
        return float("nan"), 0, float("nan")
    z = (U[:, keep].T @ v) / np.sqrt(w[keep])
    F = float(z @ z) / df
    return F, df, float(stats.f.sf(F, df, df_resid))


def edge_test(lp: LaplacePosterior, l: int, j: int, i: int, alpha: float = 0.05) -> EdgeTest:
    """Tests of 'absent' and 'straight line' for canonical edge (l, j, i) (see module docstring)."""
    L = lp.model.layers[l]
    x = lp.edge_inputs(l)[:, i]
    with torch.no_grad():
        B = L.basis(L.t(x[:, None].expand(-1, L.d_in)))[:, i, :].cpu().numpy()
    x = x.cpu().numpy()
    c, C = lp.edge_coef(l, j, i)
    u0 = L.basis.constant_coeffs().cpu().numpy().astype(float)
    cx = np.linalg.lstsq(B, x - x.mean(), rcond=None)[0]
    res = float(np.std(B @ cx - (x - x.mean())) / (np.std(x) or 1.0))
    df_resid = max(float(len(lp.X)) - lp.p_eff, 1.0)
    f0, d0, p0 = _wald(c, C, u0[:, None], df_resid)
    f1, d1, p1 = _wald(c, C, np.column_stack([u0, cx]), df_resid)
    return EdgeTest((l, j, i), f0, d0, p0, f1, d1, p1, df_resid, alpha, res)


def shape_tests(model, X, y, *, edges=None, alpha: float = 0.05, prior_precision: float = 1e-6):
    """Laplace posterior on the gauge quotient, then edge_test for every edge (or the listed ones).
    Returns (LaplacePosterior, {edge: EdgeTest}). No correction for multiple edges is applied."""
    lp = laplace_posterior(model, X, y, prior_precision=prior_precision)
    m = lp.model
    if edges is None:
        edges = [(l, j, i) for l, L in enumerate(m.layers) for j in range(L.d_out) for i in range(L.d_in)]
    return lp, {e: edge_test(lp, *e, alpha=alpha) for e in edges}
