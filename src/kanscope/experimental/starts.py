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


# ---------------------------------------------------------------- starting points for training

def _check_start(model, what):
    if model.depth != 2 or model.widths[-1] != 1:
        raise ValueError(f"{what} needs one hidden layer and one output")
    if model.basis_name not in ("legendre", "chebyshev"):
        raise ValueError(f"{what} needs a polynomial basis (element k of degree k)")


@torch.no_grad()
def set_directions(model, X, y, directions, margin: float = 0.1):
    """In place: hidden node j becomes the linear function X @ directions[j] (linear inner edges), and the outer edges are the
    joint least-squares fit to y. One direction per hidden node. Returns the training MSE of this starting point."""
    _check_start(model, "set_directions")
    L0, L1 = model.layers
    if len(directions) != L0.d_out:
        raise ValueError("one direction per hidden node")
    W = torch.as_tensor(np.asarray(directions), dtype=L0.coef.dtype)
    X, y = X.to(L0.coef.dtype), y.reshape(-1).to(L0.coef.dtype)
    B = L0.basis(L0.t(X))
    L0.coef.zero_()
    L0.bias.zero_()
    for i in range(L0.d_in):
        c = torch.linalg.lstsq(B[:, i], X[:, [i]] - X[:, i].mean(), driver="gelsd").solution[:, 0]
        for j in range(L0.d_out):
            L0.coef[j, i] = W[j, i] * c
    h = L0(X)
    g = margin * (h.max(0).values - h.min(0).values)
    L1.set_domain(h.min(0).values - g, h.max(0).values + g)
    A = L1.basis(L1.t(h)).reshape(len(X), -1)
    L1.bias.copy_(y.mean().reshape(1))
    L1.coef.copy_(torch.linalg.lstsq(A, (y - y.mean())[:, None], driver="gelsd").solution.reshape(L1.coef.shape))
    return float(((model(X)[:, 0] - y) ** 2).mean())


def pursuit_directions(X, y, width: int, K: int, rank: int = 0, **kw):
    """One direction per hidden node, stagewise: node j is searched on the residual of nodes < j. rank: which of the refined
    directions is used for the first node (0 = best)."""
    X, r, out = _np(X), _np(y).ravel(), []
    for j in range(width):
        p = pursuit(X, r, K, **kw)
        k = min(rank, len(p.directions) - 1) if j == 0 else 0
        out.append(p.directions[k])
        r = r - p.predictor(X, r, k)(X)
    return np.array(out)


def fit_curriculum(model, X, y, *, steps: int = 3000, linear_fraction: float = 0.3, **kw):
    """Train with inner edges restricted to straight lines for the first ``linear_fraction`` of the steps, then free.
    Two cosine schedules; the total number of steps is ``steps``. kw as in ``fit``."""
    from ..model import fit
    _check_start(model, "fit_curriculum")
    n1, L0 = int(round(linear_fraction * steps)), model.layers[0]
    with torch.no_grad():
        L0.coef[..., 2:] = 0.0

    def mask(g):
        g = g.clone()
        g[..., 2:] = 0.0
        return g

    hook = L0.coef.register_hook(mask)
    try:
        fit(model, X, y, steps=n1, **{k: v for k, v in kw.items() if k != "val"})
    finally:
        hook.remove()
    return fit(model, X, y, steps=steps - n1, **kw)


@dataclass
class StartReport:
    chosen: str                 # 'default' or the challenger's name
    z: float                    # paired z of the best challenger against the best default on val (nan without challengers)
    z_gain: float
    rows: list                  # one dict per training run: start, stage ('race' or 'full'), steps, smooth, score
    states: dict                # {'default': parameters, challenger: parameters} of the two finalists

    def summary(self) -> str:
        lines = [f"{r['start']:12s} {r['stage']:5s} steps {r['steps']:5d} smooth {r['smooth']:g} score {r['score']:.5g}" for r in self.rows]
        return "\n".join(lines + [f"chosen: {self.chosen} (challenger against default on val: z = {self.z:.2f}, needs > {self.z_gain:g})"])


def clipped_predictor(model, X):
    """Z -> model(Z) limited to the range of the model's predictions on the training rows X. Not a KAN any more: use it for
    prediction, not for reading edges. It cannot help inside the range."""
    with torch.no_grad():
        f = model(X)
        lo, hi = f.min(0).values, f.max(0).values

    def predict(Z):
        with torch.no_grad():
            return torch.minimum(torch.maximum(model(Z), lo), hi)
    return predict


def paired_z(model_a, model_b, val) -> float:
    """z statistic of mean(squared error of a - squared error of b) on val = (Xv, yv): positive = b is better."""
    yv = val[1].reshape(-1)
    with torch.no_grad():
        d = (model_a(val[0])[:, 0] - yv) ** 2 - (model_b(val[0])[:, 0] - yv) ** 2
    sd = float(d.std())
    return float(d.mean()) / (sd / len(d) ** 0.5) if sd > 0 else 0.0


def fit_started(model, X, y, *, val=None, starts=("pursuit", "pursuit2", "curriculum"), steps: int = 3000,
                race_steps: int = 300, smooth=0.0, smooth_floor: float = 1e-4, z_gain: float = 1.0, **kw) -> StartReport:
    """Train ``model`` in place from its current parameters (the default start) and from other starting points.

    Every challenger ('pursuit': searched directions with linear inner edges; 'pursuit2': the same with the second best
    first direction; 'curriculum') runs for ``race_steps``; the best one by validation MSE and the default start are trained in
    full. ``smooth`` is one value or a sequence (grid, chosen by validation separately for the default and the challenger).
    Guards against a wrong choice on a noisy validation sample (challengers cannot be used without ``val``):
      - the challenger replaces the default only if it is better on val by more than ``z_gain`` standard errors of the
        paired difference of squared errors (1 = one-standard-error rule in favour of the default);
      - challengers use smooth values not below ``smooth_floor`` (they can fit the tails without a penalty).
    The guards lower the risk of a bad choice; they do not remove it. See also clipped_predictor.
    Cost: len(starts) * race_steps + steps * (number of smooth values of default and challenger) steps plus the search.
    kw as in ``fit``. One hidden layer, one output, polynomial basis."""
    from ..model import fit
    _check_start(model, "fit_started")
    unknown = set(starts) - {"pursuit", "pursuit2", "curriculum"}
    if unknown:
        raise ValueError(f"unknown starts: {sorted(unknown)}")
    if starts and val is None:
        raise ValueError("challenger starts need val=(Xv, yv): without it the choice would be made on training error")
    grid = [float(s) for s in np.atleast_1d(smooth)]
    cgrid = sorted({max(s, smooth_floor) for s in grid})
    copy_ = lambda: {k: v.detach().clone() for k, v in model.state_dict().items()}
    init = copy_()
    rows = []

    def prepare(name):
        model.load_state_dict(init)
        if name.startswith("pursuit"):
            set_directions(model, X, y, pursuit_directions(X, y, model.widths[1], model.layers[1].basis.K, rank=int(name == "pursuit2")))
        return copy_()

    def train(name, state, n, sm, stage):
        model.load_state_dict(state)
        h = (fit_curriculum if name == "curriculum" else fit)(model, X, y, steps=n, val=val, smooth=sm, **kw)
        s = float(h.best_val if h.best_val is not None else h[-1])
        rows.append(dict(start=name, stage=stage, steps=n, smooth=sm, score=s))
        return s

    def best_of(name, state, values):
        out = None
        for sm in values:
            s = train(name, state, steps, sm, "full")
            if out is None or s < out[0]:
                out = (s, copy_())
        return out[1]

    states = {"default": best_of("default", init, grid)}
    z, chosen = float("nan"), "default"
    if starts:
        start_states = {n: prepare(n) for n in starts}
        winner = min(starts, key=lambda n: train(n, start_states[n], race_steps, cgrid[0], "race"))
        states[winner] = best_of(winner, start_states[winner], cgrid)
        import copy
        a, b = copy.deepcopy(model), copy.deepcopy(model)
        a.load_state_dict(states["default"]), b.load_state_dict(states[winner])
        z = paired_z(a, b, val)
        chosen = winner if z > z_gain else "default"
    model.load_state_dict(states[chosen])
    return StartReport(chosen, z, z_gain, rows, states)
