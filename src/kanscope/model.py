"""KAN model and a minimal training loop."""

from __future__ import annotations

import torch
import torch.nn as nn

from .basis import make_basis
from .layers import KANLayer


class KAN(nn.Module):
    """Kolmogorov-Arnold network with widths [n_0, ..., n_L].

    basis: 'legendre' | 'chebyshev' | 'bspline'. K = number of basis functions for the
    polynomial bases; for B-splines K = grid + order.
    domain: input domain (lo, hi) for layer 1 (scalars or per-input tensors).
    hidden_domain: initial domain for hidden layers (refresh with ``refresh_domains``).
    """

    def __init__(self, widths, basis: str = "legendre", K: int = 8, grid: int = 8, order: int = 3,
                 domain=(-1.0, 1.0), hidden_domain=(-3.0, 3.0), init_scale: float = 0.1, seed: int | None = None):
        super().__init__()
        if seed is not None:
            torch.manual_seed(seed)
        self.widths = list(widths)
        self.basis_name = basis
        layers = []
        for l, (a, b) in enumerate(zip(widths[:-1], widths[1:])):
            layers.append(KANLayer(a, b, make_basis(basis, K, grid, order),
                                   domain if l == 0 else hidden_domain, init_scale))
        self.layers = nn.ModuleList(layers)

    @property
    def depth(self):
        return len(self.layers)

    @property
    def polynomial(self):
        return bool(self.layers[0].basis.polynomial)

    def forward(self, x):
        for L in self.layers:
            x = L(x)
        return x

    def activations(self, x):
        """[x^(0), x^(1), ..., x^(L)]: the input of every layer and the output."""
        out = [x]
        for L in self.layers:
            x = L(x)
            out.append(x)
        return out

    @torch.no_grad()
    def support_ranges(self, lo, hi, G: int = 2001):
        """Range of every layer input when x ranges over the box [lo, hi]: list of (lo_l, hi_l), l = 0..L.
        Interval propagation through additive layers: exact for the first hidden layer up to the grid resolution G
        (the range of a sum of functions of independent coordinates is the sum of their ranges); an outer bound
        for deeper layers."""
        dt = self.layers[0].coef.dtype
        a, b = torch.as_tensor(lo, dtype=dt), torch.as_tensor(hi, dtype=dt)
        out = [(a, b)]
        for L in self.layers:
            Z = a + torch.linspace(0, 1, G, dtype=dt)[:, None] * (b - a)
            E = L.edges(Z)
            a, b = E.min(0).values.sum(-1) + L.bias, E.max(0).values.sum(-1) + L.bias
            out.append((a, b))
        return out

    @torch.no_grad()
    def refresh_domains(self, x, margin: float = 0.1, support=None):
        """Refit hidden-layer domains to current activations (approximate; see KANLayer.refresh_domain).
        support=(lo, hi): cover the range over the whole input box instead of the data range, so that no hidden
        unit clamps anywhere in the box (needed for exact Sobol indices under the uniform measure)."""
        h = self.layers[0](x)
        for l, L in enumerate(self.layers[1:], start=1):
            if support is not None:
                lo_l, hi_l = self.support_ranges(*support)[l]
                L.refresh_domain(h, margin, lo=lo_l, hi=hi_l)
            else:
                L.refresh_domain(h, margin)
            h = L(h)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


def curvature_matrix(basis, n: int = 64):
    """Omega_kl = int_{-1}^{1} B_k''(t) B_l''(t) dt (Gauss-Legendre, exact for polynomial bases of degree < n).
    c^T Omega c is the integrated squared curvature of an edge in its reference coordinate t."""
    import numpy as np
    g, w = np.polynomial.legendre.leggauss(n)
    t = torch.tensor(g, dtype=torch.get_default_dtype(), requires_grad=True)
    with torch.enable_grad():
        B = basis(t)
        d2 = []
        for k in range(basis.K):
            d1 = torch.autograd.grad(B[:, k].sum(), t, create_graph=True, allow_unused=True)[0]
            if d1 is None or not d1.requires_grad:
                d2.append(torch.zeros_like(t))
                continue
            dd = torch.autograd.grad(d1.sum(), t, retain_graph=True, allow_unused=True)[0]
            d2.append(torch.zeros_like(t) if dd is None else dd)
    D = torch.stack(d2, 1).detach()
    return (D * torch.tensor(w, dtype=D.dtype)[:, None]).T @ D


def fit(model: KAN, X, y, steps: int = 3000, lr: float = 1e-2, refresh_every: int | None = 500,
        refresh_until: float | None = None, l2: float = 0.0, verbose: bool = False, support=None,
        support_margin: float = 0.25, smooth: float = 0.0, val=None, val_every: int = 50,
        slope: float = 0.0, curvature: float = 0.0, loss=None,
        penalty_rows: int | None = None, dy=None, sobolev="auto"):
    """Adam + cosine schedule on MSE. Hidden domains are refreshed every ``refresh_every`` steps
    during the first ``refresh_until`` fraction of training (default 0.5; 0.85 when ``support`` is given, so
    that hidden units stay inside their domains on the whole box at the end: exploratory choice, 3 seeds on the
    noisy Friedman task, docs/validation.md). Returns the loss history.
    support=(lo, hi): refresh hidden domains to the range over the whole input box (margin ``support_margin``,
    to absorb the drift after the last refresh); see KAN.refresh_domains.
    smooth: weight of the curvature penalty, mean over edges of c^T Omega c (see curvature_matrix); it damps
    wiggles fitted to noise. It is NOT gauge invariant for depth >= 2.
    slope, curvature: weights of the gauge-invariant penalties of regularise.py (depth 1-2, polynomial basis).
    penalty_rows: evaluate slope/curvature on this many rows, redrawn at every step (None: all rows). The penalty
    stays gauge invariant on any subset; it becomes a noisy estimate, which is cheaper.
    A warning is issued at the end when more than 1 % of hidden inputs fall outside their domain (constant
    extrapolation); training is not changed by it.
    loss: None (squared error) or a callable (prediction, target) -> scalar, e.g. losses.gaussian_crps; it is also
    used for the validation checkpoint.
    val=(Xv, yv): every ``val_every`` steps after the last domain refresh the validation
    MSE is evaluated and the best parameters are restored at the end (checkpoint selection, not a stopping rule).
    The returned history gets attributes .best_val and .best_step when val is given.
    dy: observed gradients of the target, shape (N, n_inputs), for a single-output model. The loss becomes
    mean (f - y)^2 + w * mean |grad f - dy|^2 (a Sobolev loss). sobolev: the weight w, or "auto" for
    w = Var(y) / mean_p Var(dy_p), which makes the two terms comparable in relative size. It needs gradient data:
    with noisy gradients the second term fits that noise. The history then contains the full loss; the validation
    checkpoint still uses values only. Not available together with ``loss``."""
    if y.ndim == 1:
        y = y[:, None]
    w_sob = 0.0
    if dy is not None:
        if loss is not None or y.shape[1] != 1:
            raise ValueError("dy needs a single-output model and the default squared-error loss")
        if dy.shape != X.shape:
            raise ValueError(f"dy must have the shape of X, {tuple(X.shape)}; got {tuple(dy.shape)}")
        w_sob = float(y.var() / dy.var(0).mean().clamp_min(1e-300)) if sobolev == "auto" else float(sobolev)
        if w_sob < 0:
            raise ValueError("sobolev must be >= 0")
    if refresh_until is None:
        refresh_until = 0.85 if support is not None else 0.5
    omegas = [curvature_matrix(L.basis).to(L.coef.dtype) for L in model.layers] if smooth else None
    if val is not None:
        Xv, yv = val
        yv = yv[:, None] if yv.ndim == 1 else yv
    best = (float("inf"), None, -1)
    fpen = None
    if slope or curvature:
        from .regularise import FunctionPenalty
        fpen = FunctionPenalty(model)
    loss_fn = loss
    pgen = torch.Generator().manual_seed(0)
    masked = any(not bool(L.mask.all()) for L in model.layers)        # edges removed by prune stay at zero
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    hist = []
    for it in range(steps):
        if refresh_every and it > 0 and it % refresh_every == 0 and it < refresh_until * steps:
            if support is None:
                model.refresh_domains(X)
            else:
                model.refresh_domains(X, support_margin, support=support)
        opt.zero_grad()
        if w_sob:
            Xg = X.detach().clone().requires_grad_(True)
            pred = model(Xg)
            (g,) = torch.autograd.grad(pred.sum(), Xg, create_graph=True)
            loss = ((pred - y) ** 2).mean() + w_sob * ((g - dy) ** 2).sum(1).mean()
        else:
            loss = ((model(X) - y) ** 2).mean() if loss_fn is None else loss_fn(model(X), y)
        if l2:
            loss = loss + l2 * sum((L.coef ** 2).mean() for L in model.layers)
        if smooth:
            loss = loss + smooth * sum(torch.einsum("jik,kl,jil->ji", L.coef, O, L.coef).mean()
                                       for L, O in zip(model.layers, omegas))
        if fpen is not None:
            Xp = X if not penalty_rows or penalty_rows >= len(X) else X[torch.randperm(len(X), generator=pgen)[:penalty_rows]]
            ps, pc = fpen.terms(model, Xp)
            loss = loss + slope * ps + curvature * pc
        loss.backward()
        opt.step()
        if masked:
            for L in model.layers:
                L.apply_mask()
        sched.step()
        hist.append(float(loss.detach()))
        last_refresh = (not refresh_every) or it >= refresh_until * steps
        if val is not None and last_refresh and (it % val_every == 0 or it == steps - 1):
            with torch.no_grad():
                v = float(((model(Xv) - yv) ** 2).mean() if loss_fn is None else loss_fn(model(Xv), yv))
            if v < best[0]:
                best = (v, {k: t.detach().clone() for k, t in model.state_dict().items()}, it)
        if verbose and it % max(1, steps // 10) == 0:
            print(f"{it:6d}  {hist[-1]:.3e}")
    hist = History(hist)
    if model.depth > 1:
        with torch.no_grad():
            h, worst = X, 0.0
            for l, L in enumerate(model.layers):
                if l:
                    worst = max(worst, float(L.clamped_fraction(h).mean()))
                h = L(h)
        if (slope or curvature) and loss_fn is None and float(model(X).var()) < 1e-3 * float(y.var()):
            import warnings
            warnings.warn("the fitted function is almost constant: the slope/curvature weight is too large (with very "
                          "large curvature weights the optimiser can collapse to a constant instead of the linear fit)", stacklevel=2)
        if worst > 0.01 and (val is None or best[1] is None):
            import warnings
            warnings.warn(f"{100 * worst:.1f} % of hidden inputs are outside their domain (constant extrapolation); "
                          "consider refresh_until=0.85", stacklevel=2)
    if val is not None and best[1] is not None:
        model.load_state_dict(best[1])
        hist.best_val, hist.best_step = best[0], best[2]
    return hist


class History(list):
    """Loss history (a list) with optional attributes best_val and best_step."""
    best_val = None
    best_step = None
