"""Did the training converge, and how to finish it.

``convergence``: at a stationary point of the squared error the residual is orthogonal to the tangent space of the
model, i.e. to the columns of the Jacobian J. The report gives the fraction of the squared residual that a linearised
(Gauss-Newton) step would remove,

    tangent_fraction = 1 - min_d |r + J d|^2 / |r|^2      in [0, 1],

0 at a stationary point. It does not depend on the gauge (the column space of J is the same for every gauge copy).
It says nothing about the quality of the minimum: a poor local minimum is stationary too.

``polish``: Levenberg-Marquardt on all parameters with the domain maps fixed, for the same objective as ``fit``
(mean squared error + ``smooth`` x curvature penalty). Only steps that decrease the objective are accepted, so the
training objective never increases. For a one-layer KAN the problem is linear and this is linear least squares.
Opt-in: ``fit`` itself is unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .identifiability import _jacobian
from .model import KAN, curvature_matrix


@dataclass
class ConvergenceReport:
    rmse: float
    rel_rmse: float              # rmse / sd of the target
    tangent_fraction: float      # share of the squared residual (or objective) a Gauss-Newton step would remove
    tol: float

    @property
    def converged(self) -> bool:
        return self.tangent_fraction <= self.tol

    def summary(self) -> str:
        s = (f"rmse={self.rmse:.3e} ({self.rel_rmse:.2%} of the target sd)  "
             f"tangent fraction={self.tangent_fraction:.2e}  converged={self.converged}")
        if not self.converged:
            s += (f"\n  ! a linearised step would remove {self.tangent_fraction:.1%} of the squared residual: "
                  "training is not finished (see kanscope.polish)")
        return s


@dataclass
class PolishReport:
    loss_before: float
    loss_after: float
    n_accepted: int
    stop: str
    before: ConvergenceReport
    after: ConvergenceReport
    best_val: float | None = None
    warnings: list = field(default_factory=list)

    def summary(self) -> str:
        s = (f"objective {self.loss_before:.3e} -> {self.loss_after:.3e} in {self.n_accepted} steps ({self.stop})\n"
             f"tangent fraction {self.before.tangent_fraction:.2e} -> {self.after.tangent_fraction:.2e}")
        if self.best_val is not None:
            s += f"\nbest validation MSE {self.best_val:.3e}"
        return s + "".join(f"\n  ! {w}" for w in self.warnings)


def _flat(model):
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])


@torch.no_grad()
def _assign(model, theta):
    k = 0
    for p in model.parameters():
        p.copy_(theta[k:k + p.numel()].view_as(p))
        k += p.numel()


def _penalty_rows(model, smooth):
    """Matrix S with |S theta|^2 = smooth * sum_layers mean_edges c^T Omega c (the penalty of ``fit``)."""
    if not smooth:
        return None
    P = sum(p.numel() for p in model.parameters())
    rows, k = [], 0
    for L in model.layers:
        w, V = torch.linalg.eigh(curvature_matrix(L.basis).to(L.coef.dtype))
        root = (V * w.clamp_min(0).sqrt()).T                          # root^T root = Omega
        n_edges, K = L.d_out * L.d_in, L.basis.K
        block = torch.zeros(n_edges * K, P, dtype=L.coef.dtype)
        for e in range(n_edges):
            block[e * K:(e + 1) * K, k + e * K:k + (e + 1) * K] = root
        rows.append((smooth / n_edges) ** 0.5 * block)
        k += L.coef.numel() + L.bias.numel()
    return torch.cat(rows)


def _residual(model, X, y, S):
    with torch.no_grad():
        r = (model(X) - y).reshape(-1) / y.numel() ** 0.5             # |r|^2 = mean squared error
    return r if S is None else torch.cat([r, S @ _flat(model)])


def _system(model, X, y, S):
    J = _jacobian(model, X) / y.numel() ** 0.5
    return J if S is None else torch.cat([J, S])


def _tangent_fraction(J, r):
    rr = float(r @ r)
    if rr == 0.0:
        return 0.0
    U, s, _ = torch.linalg.svd(J, full_matrices=False)
    U = U[:, s > 1e-12 * s[0]]
    return min(1.0, float((U.T @ r).square().sum()) / rr)


def _as2d(y):
    return y[:, None] if y.ndim == 1 else y


def convergence(model: KAN, X, y, *, smooth: float = 0.0, tol: float = 1e-3) -> ConvergenceReport:
    """Is the trained model a stationary point of its objective on (X, y)? See module docstring.

    smooth: the value used in ``fit`` (the penalty is part of the objective). tol: ``converged`` means
    tangent_fraction <= tol (a choice; 1e-3 = a linearised step would improve the objective by less than 0.1%)."""
    y = _as2d(y)
    S = _penalty_rows(model, smooth)
    with torch.no_grad():
        rmse = float(((model(X) - y) ** 2).mean().sqrt())
        sd = float((y - y.mean(0)).square().mean().sqrt())
    rel = rmse / sd if sd > 0 else float("inf")
    tf = 0.0 if rel < 1e-13 else _tangent_fraction(_system(model, X, y, S), _residual(model, X, y, S))
    return ConvergenceReport(rmse, rel, tf, tol)


def _inside(model, support, margin: float = 0.02):
    """All hidden ranges over the box lie inside the hidden domains, at least ``margin`` x width from their ends
    (no clamping anywhere in the box, with room for the different grids used here and in ``sobol``)."""
    for L, (lo, hi) in zip(model.layers[1:], model.support_ranges(*support)[1:]):
        dom = L.domain()
        pad = margin * (dom[:, 1] - dom[:, 0])
        if bool((lo < dom[:, 0] + pad).any() or (hi > dom[:, 1] - pad).any()):
            return False
    return True


def polish(model: KAN, X, y, *, steps: int = 50, smooth: float = 0.0, support=None, val=None, patience: int = 5,
           rtol: float = 1e-9, tol: float = 1e-3) -> PolishReport:
    """Finish a training run by Levenberg-Marquardt, in place (see module docstring).

    smooth: same meaning as in ``fit``. support=(lo, hi): if no hidden unit clamps on the box at the start, steps
    that would make one clamp are rejected (exact Sobol indices stay available). val=(Xv, yv): keep the parameters
    with the lowest validation MSE (the starting point included), stop after ``patience`` steps without progress.
    Without ``smooth`` or ``val`` a least-squares optimum on noisy data fits the noise better than Adam does."""
    if any(not bool(L.mask.all()) for L in model.layers):
        raise ValueError("polish does not support networks with removed edges yet: use fit, or prune.compact first "
                         "when only whole nodes or inputs were removed")
    y = _as2d(y)
    S = _penalty_rows(model, smooth)
    warns = []
    before = convergence(model, X, y, smooth=smooth, tol=tol)
    guard = support is not None and _inside(model, support)
    if support is not None and not guard:
        warns.append("hidden units already reach the ends of their domain on the box: support not enforced")

    def val_mse():
        with torch.no_grad():
            return float(((model(val[0]) - _as2d(val[1])) ** 2).mean())

    theta = _flat(model)
    r = _residual(model, X, y, S)
    loss = loss0 = float(r @ r)
    best = (val_mse(), theta.clone(), loss) if val is not None else None
    mu, accepted, since, stop = 1e-3, 0, 0, "max steps"
    eye = torch.eye(theta.numel(), dtype=theta.dtype)
    for _ in range(steps):
        J = _system(model, X, y, S)
        scale = float(J.square().sum() / J.shape[1]) ** 0.5
        ok = False
        for _ in range(12):
            A = torch.cat([J, mu ** 0.5 * scale * eye])
            d = torch.linalg.lstsq(A, -torch.cat([r, torch.zeros_like(theta)])[:, None]).solution[:, 0]
            _assign(model, theta + d)
            r_new = _residual(model, X, y, S)
            new = float(r_new @ r_new)
            if new < loss and (not guard or _inside(model, support)):
                ok = True
                break
            mu *= 4
        if not ok:
            _assign(model, theta)
            stop = "no further decrease"
            break
        gain, theta, r, loss = (loss - new) / loss, theta + d, r_new, new
        accepted += 1
        mu = max(mu / 10, 1e-15)
        if val is not None:
            v = val_mse()
            since = 0 if v < best[0] else since + 1
            if v < best[0]:
                best = (v, theta.clone(), loss)
            if since >= patience:
                stop = "validation"
                break
        if gain < rtol:
            stop = "converged"
            break
    if val is not None:
        _assign(model, best[1])
        loss = best[2]
    after = convergence(model, X, y, smooth=smooth, tol=tol)
    return PolishReport(loss0, loss, accepted, stop, before, after, best[0] if val is not None else None, warns)
