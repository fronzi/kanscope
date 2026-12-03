"""Single-direction fits (projection pursuit) and a check for training that got stuck.

A KAN with a hidden node can converge, from almost every initialisation, to the same poor solution (for example an
additive function where the law depends on one linear index). Agreement between seeds does not reveal it. ``stuck_check``
compares the trained model with the simplest model with one hidden node,
    g(w.x),   g = polynomial of degree K - 1,   R(w) = min_c ||y - B(w.x) c||^2 / n,
whose direction is searched globally (least squares, principal Hessian directions, random) and then refined.

Without ``val`` the model's errors are in sample (optimistic) and those of g(w.x) are out of sample (block
cross-validation, direction and g refitted without the scored block); with ``val`` both are scored on those rows. The alarm is a
paired z statistic above ``z_alarm``: a convention, not a calibrated level (rows are treated as independent, so z is too
large for autocorrelated errors).

An alarm means that a one-direction model predicts better, so training missed a better function. Silence does not mean that
training is fine: the better solution may need curved inner edges or several directions. The result depends only on
model(X), so it is gauge invariant.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from numpy.polynomial.legendre import legvander
from scipy.optimize import minimize


def _unit(h, lo, hi):
    return np.clip(2.0 * (h - lo) / max(hi - lo, 1e-300) - 1.0, -1.0, 1.0)


def _risk(w, X, y, K):
    h = X @ w
    if not np.ptp(h) > 1e-12:
        return float(y.var())
    B = legvander(_unit(h, h.min(), h.max()), K - 1)
    r = y - B @ np.linalg.lstsq(B, y, rcond=None)[0]
    return float(r @ r) / len(y)


@dataclass
class Pursuit:
    directions: np.ndarray      # (m, d), unit variance of X @ w on the fitting rows, best first
    mse: np.ndarray             # (m,) in-sample mean squared error
    K: int

    def predictor(self, X, y, k: int = 0):
        """Z -> g(Z @ w_k), g fitted by least squares on (X, y); constant outside the range of X @ w."""
        w = self.directions[k]
        h = X @ w
        lo, hi = float(h.min()), float(h.max())
        c = np.linalg.lstsq(legvander(_unit(h, lo, hi), self.K - 1), y, rcond=None)[0]
        return lambda Z: legvander(_unit(Z @ w, lo, hi), self.K - 1) @ c


def pursuit(X, y, K: int = 6, n_random: int = 300, n_refine: int = 4, seed: int = 0) -> Pursuit:
    """Best single directions for y ~ g(w.x). X: (n, d), y: (n,). Deterministic for a given seed."""
    X, y = np.asarray(X, float), np.asarray(y, float).ravel()
    n, d = X.shape
    Xc, yc = X - X.mean(0), y - y.mean()
    ev, U = np.linalg.eigh(np.cov(Xc.T).reshape(d, d))
    W = U / np.sqrt(np.maximum(ev, 1e-10 * ev.max()))           # Xc @ W is white
    Z = Xc @ W
    ols = np.linalg.lstsq(Z, yc, rcond=None)[0]
    hess, V = np.linalg.eigh((Z * (yc - Z @ ols)[:, None]).T @ Z / n)   # principal Hessian directions
    cand = ([ols] if np.linalg.norm(ols) > 0 else []) + [V[:, k] for k in np.argsort(-np.abs(hess))[:min(3, d)]]
    cand = np.array(cand + list(np.random.default_rng(seed).normal(size=(n_random, d))))
    cand = cand / np.linalg.norm(cand, axis=1)[:, None]

    def f(v):
        return _risk(v / max(np.linalg.norm(v), 1e-300), Z, yc, K)

    e = np.array([f(c) for c in cand])
    out = []
    for k in np.argsort(e)[:n_refine]:
        res = minimize(f, cand[k], method="BFGS", options={"maxiter": 40, "gtol": 1e-6})
        s, v = (float(res.fun), res.x) if res.fun < e[k] else (float(e[k]), cand[k])
        out.append((s, v / np.linalg.norm(v)))
    out.sort(key=lambda t: t[0])
    return Pursuit(np.array([W @ v for _, v in out]), np.array([s for s, _ in out]), K)


@dataclass
class StuckReport:
    model_mse: float
    pursuit_mse: float
    z: float                    # paired z statistic; positive = the one-direction model is better
    z_alarm: float
    direction: np.ndarray       # best direction on all rows
    used_val: bool

    @property
    def stuck(self) -> bool:
        return self.z > self.z_alarm

    def summary(self) -> str:
        s = (f"model MSE {self.model_mse:.4g} ({'validation' if self.used_val else 'training'} rows), one-direction model "
             f"{self.pursuit_mse:.4g} (out of sample), z = {self.z:.2f} (alarm above {self.z_alarm:g})")
        if self.stuck:
            return s + ": POSSIBLY STUCK, a one-direction model predicts better; agreement between seeds is not evidence"
        return s + ": no alarm (this does not show that training found the best solution)"


def _np(a):
    return torch.as_tensor(a).detach().cpu().numpy().astype(float)


def stuck_check(model, X, y, *, val=None, K: int = 6, folds: int = 5, n_random: int = 300, z_alarm: float = 3.0,
                seed: int = 0) -> StuckReport:
    """Does a searched one-direction model predict better than the trained ``model``? (see module docstring).
    One output only. val=(Xv, yv): rows that were not used for training."""
    Xn, yn = _np(X), _np(y)
    yn = yn.reshape(len(yn), -1)
    if yn.shape[1] != 1 or model.widths[-1] != 1:
        raise ValueError("stuck_check needs one output")
    yn = yn[:, 0]
    full = pursuit(Xn, yn, K, n_random, seed=seed)
    if val is not None:
        Xs, ys = _np(val[0]), _np(val[1]).ravel()
        p = full.predictor(Xn, yn)(Xs)
    else:
        Xs, ys, p, rows = Xn, yn, np.empty(len(yn)), np.arange(len(yn))
        for te in np.array_split(rows, folds):
            tr = np.setdiff1d(rows, te)
            p[te] = pursuit(Xn[tr], yn[tr], K, n_random, seed=seed).predictor(Xn[tr], yn[tr])(Xn[te])
    par = next(model.parameters())
    with torch.no_grad():
        m = _np(model(torch.as_tensor(Xs, dtype=par.dtype, device=par.device))[:, 0])
    em, ep = (m - ys) ** 2, (p - ys) ** 2
    diff = em - ep
    sd = float(diff.std(ddof=1))
    z = float(diff.mean() / (sd / np.sqrt(len(diff)))) if sd > 0 else 0.0
    return StuckReport(float(em.mean()), float(ep.mean()), z, z_alarm, full.directions[0], val is not None)
