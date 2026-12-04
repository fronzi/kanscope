"""Bayesian posterior over the symbolic form of each KAN edge, including "edge absent".

What the data say about an edge is its coefficient vector c_hat (K numbers) and the Laplace covariance Sigma_c
(kanscope.laplace, gauge quotient, canonical gauge). The constant component of an edge is not identifiable (constant
redistribution), so everything is done in the (K-1)-dimensional space R c orthogonal to the constant.
Model discrepancy: the edge equals the form up to a discrepancy added in coefficient space as tau^2 G^-1
(G = B^T B / N; tau is a per-coefficient scale, the expected RMS discrepancy on the training inputs is about
sqrt(K - 1) tau, not tau) and integrated out with a log-uniform prior. Without it the
noise-only Laplace covariance rejects every form, because the KAN's approximation error (and compensation between
edges) is much larger than the noise-induced uncertainty of the coefficients.
A candidate form M is phi(x) = a g(b u + c) (+ constant), with u = (x - mean) / sd the standardised edge input on the
training data. Its prediction in coefficient space is the least-squares projection of g_theta onto the edge basis,
on the training inputs of that edge: c(theta) = (B^T B)^-1 B^T g_theta. Then
    p(c_hat | M) = int N(R c_hat ; R c(theta), R Sigma_c R^T) p(theta | M) d theta     (Laplace approximation),
with broad Gaussian priors on theta: a ~ N(0, (10 s_node)^2) with s_node the sd of the target node's input sum
(NOT the edge's own sd, which would make the test for an absent edge circular); b, c, r ~ N(0, 3^2) in
standardised units.
P(M | data) is proportional to p(c_hat | M) P(M) (uniform P(M) by default). The Occam factor of the Laplace evidence
penalises extra parameters; nothing else does.

Caveats (stated with every result): the Laplace posterior is local (one basin) and Gauss-Newton; the evidence assumes
the other edges fixed (conditional posterior); forms outside the library cannot win; nearly equivalent forms on the
data range (e.g. sin with small frequency vs linear) split the posterior mass, which is the honest answer.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from scipy.optimize import least_squares

from .laplace import LaplacePosterior, laplace_posterior


def _pos(r):
    return np.exp(np.clip(r, -30, 30))


# name: (n_params, g(u, theta_without_a, umin) -> array, list of initial theta_without_a, latex template)
FORMS = {
    "zero": 0,
    "linear": (1, lambda u, t, m: u, [()], "{a} u"),
    "quadratic": (2, lambda u, t, m: (u + t[0]) ** 2, [(0.0,), (1.0,), (-1.0,)], "{a} (u {c:+})^2"),
    "cubic": (2, lambda u, t, m: (u + t[0]) ** 3, [(0.0,), (1.0,), (-1.0,)], "{a} (u {c:+})^3"),
    "sin": (3, lambda u, t, m: np.sin(t[0] * u + t[1]),
            [(b, c) for b in (0.5, 1.0, 2.0, 3.0) for c in (0.0, 1.5)], "{a} sin({b} u {c:+})"),
    "tanh": (3, lambda u, t, m: np.tanh(t[0] * u + t[1]), [(1.0, 0.0), (2.0, 0.0), (0.5, 0.0)],
             "{a} tanh({b} u {c:+})"),
    "gauss": (3, lambda u, t, m: np.exp(-(t[0] * u + t[1]) ** 2), [(1.0, 0.0), (0.5, 0.0), (1.0, 1.0)],
              "{a} exp(-({b} u {c:+})^2)"),
    "exp": (2, lambda u, t, m: np.exp(t[0] * u), [(0.5,), (1.0,), (-1.0,), (2.0,)], "{a} exp({b} u)"),
    "log": (2, lambda u, t, m: np.log(u - m + _pos(t[0])), [(-1.0,), (0.0,), (1.0,)], "{a} log(u - u_min + e^{r})"),
    "sqrt": (2, lambda u, t, m: np.sqrt(u - m + _pos(t[0])), [(-1.0,), (0.0,), (1.0,)],
             "{a} sqrt(u - u_min + e^{r})"),
    "inverse": (2, lambda u, t, m: 1.0 / (u - m + _pos(t[0])), [(-1.0,), (0.0,), (1.0,)],
                "{a} / (u - u_min + e^{r})"),
}
FORMS.update({
    "abs": (2, lambda u, t, m: np.abs(u + t[0]), [(0.0,), (0.5,), (-0.5,)], "{a} |u {c:+}|"),
    "quartic": (2, lambda u, t, m: (u + t[0]) ** 4, [(0.0,), (0.5,), (-0.5,)], "{a} (u {c:+})^4"),
    "lorentz": (3, lambda u, t, m: 1.0 / (1.0 + (t[0] * u + t[1]) ** 2), [(1.0, 0.0), (2.0, 0.0), (0.5, 0.0)],
                "{a} / (1 + ({b} u {c:+})^2)"),
})
_SYMPY = {}                 # name -> callable(a, t, u, m) returning a sympy expression (for expression_x)


def register_form(name, n_params, g, inits, template="{a} g(u)", sympy_fn=None):
    """Add a candidate form phi = a * g(u, t, u_min) to the library. n_params counts a and the shape parameters t;
    inits is a list of starting tuples for t; sympy_fn(a, t, u, m) optionally gives the formula in x."""
    if name in ("zero", "unknown"):
        raise ValueError("reserved name")
    FORMS[name] = (n_params, g, list(inits), template)
    if sympy_fn is not None:
        _SYMPY[name] = sympy_fn


PRIOR_SD_SHAPE = 3.0        # prior sd of b, c, r in standardised units
PRIOR_SD_AMPL = 10.0        # prior sd of a, in units of the edge's sd on the data


@dataclass
class EdgeForms:
    edge: tuple                  # (layer, out node, in node) in the canonical model
    names: list
    log_evidence: np.ndarray
    posterior: np.ndarray
    theta: dict                  # name -> (MAP theta incl. a, Laplace sd)
    expression: dict             # name -> human-readable formula in the standardised input u
    expression_x: dict           # name -> formula in the original edge input x (sympy, 4 significant digits)
    u_mean: float
    u_sd: float
    rel_misfit: dict             # name -> sd(phi - form) / sd(phi) on the training inputs (function space)
    tau: dict                    # name -> most probable discrepancy tau / s_node
    tau_warn: float = 2e-3       # the MAP form is "approximate" above this discrepancy
    edge_scale: float = 0.0      # sd of the fitted edge on the data / sd of the target node
    tau_max: float = 0.03
    imitates: dict = field(default_factory=dict)   # form name -> polynomial form it imitates on the data

    @property
    def status(self) -> str:
        """'exact-like': the MAP form describes the edge to within tau_warn; 'approximate': a library form wins
        but leaves a visible discrepancy (it may be a look-alike of a form outside the library); 'unknown': no
        library form describes the edge; 'absent': the fitted edge is negligible; 'undetermined': "zero" wins
        although the fitted edge is not small, i.e. the posterior uncertainty of the edge is larger than the edge
        (weakly identified model: see local_identifiability margin). Not evidence that the edge is absent."""
        name = self.ranked()[0][0]
        if name == "zero":
            return "absent" if self.edge_scale <= self.tau_max else "undetermined"
        if name == "unknown":
            return "unknown"
        return "approximate" if self.tau[name] >= self.tau_warn else "exact-like"

    def ranked(self):
        o = np.argsort(-self.posterior)
        return [(self.names[k], float(self.posterior[k])) for k in o]

    def credible_set(self, level: float = 0.95):
        out, acc = [], 0.0
        for name, p in self.ranked():
            out.append(name)
            acc += p
            if acc >= level:
                break
        return out

    def summary(self, top: int = 4) -> str:
        l, j, i = self.edge
        lines = [f"edge layer {l}, node {j} <- input {i}  (u = (x - {self.u_mean:.3g}) / {self.u_sd:.3g})"]
        for name, p in self.ranked()[:top]:
            lines.append(f"  P = {p:.3f}  {name:10s} {self.expression_x[name]}   misfit {self.rel_misfit[name]:.1e}"
                         f"  tau {self.tau[name]:.1e}")
        lines.append(f"  95% credible set: {self.credible_set()}   status: {self.status}")
        if self.imitates:
            lines.append("  degenerate fits (imitate a polynomial): "
                         + ", ".join(f"{k} ~ {v}" for k, v in self.imitates.items()))
        return "\n".join(lines)


def _fmt(template, theta):
    names = ["a", "b", "c"] if "{b}" in template else (["a", "r"] if "{r}" in template else ["a", "c"])
    vals = dict(zip(names, theta))
    if not any("{" + k for k in names if "{" + k in template):
        return template
    return template.format(**{k: (f"{v:.3g}" if k != "c" else float(f"{v:.3g}")) for k, v in vals.items()})


IMITATION_TOL = 1e-3        # a fitted form "imitates" a polynomial when they differ by less than this (relative sd)


def _imitated_polynomial(gb, u, names):
    """Name of the polynomial form ("linear", "quadratic") that the fitted curve gb reproduces on the data to within
    IMITATION_TOL, or None. Example: a sin(b u + pi/2) with tiny b and huge a is a parabola."""
    sd = np.std(gb)
    if sd == 0:
        return None
    for deg, poly in ((1, "linear"), (2, "quadratic")):
        if poly in names:
            fit = np.polynomial.Polynomial.fit(u, gb, deg)(u)
            if np.std(gb - fit) < IMITATION_TOL * sd:
                return poly
    return None


def edge_forms(lp: LaplacePosterior, l: int, j: int, i: int, forms=None, prior=None, n_tau: int = 25,
               tau_range=(1e-4, 1.0), tau_max: float = 0.03, degenerate: str = "keep", gauge: str = "complement"):
    """Posterior over symbolic forms of canonical edge (l, j, i) (see module docstring).

    Coefficient-space likelihood with model discrepancy: R c_hat ~ N(R c(theta), R Sigma_c R^T + tau^2 R G^-1 R^T),
    G = B^T B / N, i.e. the edge equals the form up to a discrepancy of per-coefficient scale tau (expected RMS on
    the training inputs about sqrt(K - 1) tau; KAN
    approximation error, compensation between edges). tau is integrated out with a log-uniform prior on
    [tau_range[0], tau_max] x s_node (grid of n_tau points); theta by Laplace at each tau.

    A named form (including "zero") may only leave a SMALL discrepancy (tau <= tau_max, in units of the target
    node's sd). The extra form "unknown" is a zero-mean edge with discrepancy in [tau_max, tau_range[1]]: "a real
    edge that no library form describes". Without it, "zero" with a large tau absorbs every out-of-library edge
    and relevant edges are reported as absent (docs/validation.md, misspecification test). tau_max is a choice.

    degenerate: a non-polynomial form can imitate a line or a parabola in a limit of its parameters (huge amplitude,
    tiny frequency). Its Laplace evidence is then unreliable (flat valley). Such fits are always listed in
    ``.imitates``. "keep" (default, the behaviour of 0.1.0) leaves them in the posterior; "merge" removes them, so
    that their probability goes to the remaining forms: in that limit the form IS the polynomial."""
    if degenerate not in ("keep", "merge"):
        raise ValueError("degenerate must be 'keep' or 'merge'")
    L = lp.model.layers[l]
    x = lp.edge_inputs(l)[:, i].cpu().numpy()
    with torch.no_grad():
        xt = torch.as_tensor(x, dtype=L.coef.dtype)
        B = L.basis(L.t(xt[:, None].expand(-1, L.d_in)))[:, i, :].cpu().numpy()
        node = L.edges(lp.edge_inputs(l))[:, j, :].sum(-1).cpu().numpy()
    N, K = B.shape
    c_hat, C = lp.edge_coef(l, j, i, gauge=gauge)
    u0 = L.basis.constant_coeffs().cpu().numpy()
    Qc, _ = np.linalg.qr(np.column_stack([u0 / np.linalg.norm(u0), np.eye(K)]))
    R = Qc[:, 1:K].T                                            # (K-1, K), rows orthogonal to the constant
    G = B.T @ B / N
    Pm = np.linalg.solve(B.T @ B, B.T)                          # (K, N) least-squares projection on the edge basis
    SR = R @ C @ R.T
    GR = R @ np.linalg.solve(G, R.T)
    rc = R @ c_hat
    phi = B @ c_hat
    mu, sd = float(x.mean()), float(x.std()) or 1.0
    u = (x - mu) / sd
    umin = float(u.min())
    s_node = float(np.std(node)) or 1e-12                       # scale of the target node, not of this edge
    sa = PRIOR_SD_AMPL * s_node
    taus = s_node * np.geomspace(tau_range[0], tau_max, n_tau)
    log_w_tau = -np.log(n_tau)                                  # log-uniform prior on the grid

    def _chol(tt):
        out = []
        for tau in tt:
            S = SR + tau ** 2 * GR
            S = S + 1e-12 * np.trace(S) / len(S) * np.eye(len(S))
            Lc = np.linalg.cholesky(S)
            out.append((Lc, 2 * np.log(np.diag(Lc)).sum()))
        return out

    chol = _chol(taus)
    d = len(rc)
    names = list(forms or FORMS)
    if "unknown" not in names:
        names.append("unknown")
    logZ, theta, expr, mis, tau_hat, imitates = {}, {}, {}, {}, {}, {}
    for name in names:
        if name in ("zero", "unknown"):
            tt = taus if name == "zero" else s_node * np.geomspace(tau_max, tau_range[1], n_tau)
            lzs = []
            for Lc, logdet in (chol if name == "zero" else _chol(tt)):
                z = np.linalg.solve(Lc, rc)
                lzs.append(-0.5 * z @ z - 0.5 * logdet - 0.5 * d * np.log(2 * np.pi))
            lzs = np.array(lzs)
            logZ[name] = float(np.logaddexp.reduce(lzs + log_w_tau))
            tau_hat[name] = float(tt[np.argmax(lzs)] / s_node)
            theta[name] = (np.zeros(0), np.zeros(0))
            expr[name] = "0 (edge absent)" if name == "zero" else "no library form"
            mis[name] = 1.0
            continue
        k, g, inits, tmpl = FORMS[name]
        # stage 1: least squares in function space (robust start): phi ~ a g(u; t) + const
        best1 = None
        for t0 in inits:
            gv = g(u, t0, umin)
            if not np.all(np.isfinite(gv)) or np.std(gv) == 0:
                continue
            a0 = float(np.cov(gv, phi)[0, 1] / np.var(gv))

            def f1(th):
                gv = g(u, th[1:], umin)
                if not np.all(np.isfinite(gv)):
                    return np.full(N, 1e6)
                r = phi - th[0] * gv
                return (r - r.mean()) / s_node
            try:
                r1 = least_squares(f1, np.concatenate([[a0], t0]), max_nfev=3000)
            except Exception:
                continue
            if best1 is None or r1.cost < best1.cost:
                best1 = r1
        if best1 is None:
            logZ[name], theta[name], expr[name], mis[name], tau_hat[name] = -np.inf, (np.full(k, np.nan),) * 2, \
                "fit failed", np.nan, np.nan
            continue
        # stage 2: Laplace evidence in coefficient space at every tau, warm-started
        lzs, sols = [], []
        th = best1.x.copy()
        log_prior_norm = -np.log(np.sqrt(2 * np.pi) * sa) - (k - 1) * np.log(np.sqrt(2 * np.pi) * PRIOR_SD_SHAPE)
        for Lc, logdet in chol[::-1]:                           # from large tau (easy) to small tau
            def f2(t2, Lc=Lc):
                gv = g(u, t2[1:], umin)
                if not np.all(np.isfinite(gv)):
                    return np.full(d + k, 1e6)
                z = np.linalg.solve(Lc, rc - R @ (Pm @ (t2[0] * gv)))
                return np.concatenate([z, [t2[0] / sa], np.asarray(t2[1:]) / PRIOR_SD_SHAPE])
            try:
                res = least_squares(f2, th, method="lm" if k > 1 else "trf", max_nfev=2000)
            except Exception:
                lzs.append(-np.inf)
                sols.append(th)
                continue
            H = res.jac.T @ res.jac
            sign, logdetH = np.linalg.slogdet(H)
            lz = (-0.5 * res.fun @ res.fun - 0.5 * logdet - 0.5 * d * np.log(2 * np.pi) + log_prior_norm
                  + 0.5 * k * np.log(2 * np.pi) - 0.5 * logdetH) if sign > 0 else -np.inf
            lzs.append(lz)
            sols.append((res.x, H))
            th = res.x
        lzs = np.array(lzs[::-1])
        sols = sols[::-1]
        logZ[name] = float(np.logaddexp.reduce(lzs + log_w_tau))
        kbest = int(np.argmax(lzs))
        tau_hat[name] = float(taus[kbest] / s_node)
        xb, Hb = sols[kbest] if isinstance(sols[kbest], tuple) else (sols[kbest], None)
        try:
            theta[name] = (xb, np.sqrt(np.maximum(np.diag(np.linalg.inv(Hb)), 0)) if Hb is not None else None)
        except np.linalg.LinAlgError:
            theta[name] = (xb, np.full(k, np.nan))
        expr[name] = _fmt(tmpl, xb)
        gb = xb[0] * g(u, xb[1:], umin)
        if np.std(gb) < 1e-6 * s_node:                          # degenerate (e.g. sin(0 u + 0)): this IS the zero
            logZ[name] = -np.inf                                # model; do not count it twice
            expr[name] = "collapsed to the zero form"
        elif name not in ("linear", "quadratic"):
            poly = _imitated_polynomial(gb, u, names)
            if poly is not None:
                imitates[name] = poly
                if degenerate == "merge":
                    logZ[name] = -np.inf
                    expr[name] = f"degenerate: imitates the {poly} form"
        r = phi - gb
        mis[name] = float(np.std(r) / (np.std(phi) or 1e-300))
    lz = np.array([logZ[n] for n in names])
    lpri = np.log(np.full(len(names), 1.0 / len(names)) if prior is None else np.array([prior[n] for n in names]))
    w = lz + lpri
    w = w - np.max(w[np.isfinite(w)])
    post = np.where(np.isfinite(w), np.exp(w), 0.0)
    post = post / post.sum()
    ex = {n: _to_x(n, theta[n][0], mu, sd, umin) for n in names}
    return EdgeForms((l, j, i), names, lz, post, theta, expr, ex, mu, sd, mis, tau_hat,
                     edge_scale=float(np.std(phi) / s_node), tau_max=tau_max, imitates=imitates)


def _to_x(name, th, mu, sd, umin):
    """Formula in the original variable x (u = (x - mu) / sd), up to an additive constant."""
    import sympy as sp
    if name == "zero":
        return "0 (edge absent)"
    if name == "unknown":
        return "no library form (discrepancy > tau_max)"
    if th is None or len(th) == 0 or not np.all(np.isfinite(th)):
        return "fit failed"
    x = sp.Symbol("x")
    u = (x - sp.Float(mu)) / sp.Float(sd)
    a = sp.Float(th[0])
    t = [sp.Float(v) for v in th[1:]]
    m = sp.Float(umin)
    e = {"linear": lambda: a * u, "quadratic": lambda: a * (u + t[0]) ** 2, "cubic": lambda: a * (u + t[0]) ** 3,
         "sin": lambda: a * sp.sin(t[0] * u + t[1]), "tanh": lambda: a * sp.tanh(t[0] * u + t[1]),
         "gauss": lambda: a * sp.exp(-(t[0] * u + t[1]) ** 2), "exp": lambda: a * sp.exp(t[0] * u),
         "log": lambda: a * sp.log(u - m + sp.exp(t[0])), "sqrt": lambda: a * sp.sqrt(u - m + sp.exp(t[0])),
         "inverse": lambda: a / (u - m + sp.exp(t[0])), "abs": lambda: a * sp.Abs(u + t[0]),
         "quartic": lambda: a * (u + t[0]) ** 4, "lorentz": lambda: a / (1 + (t[0] * u + t[1]) ** 2)}
    if name in _SYMPY:
        return str(sp.N(_SYMPY[name](a, t, u, m), 4))
    if name not in e:
        return f"{name}: a = {float(a):.4g}, shape = {[float(v) for v in t]} (in u = (x - {mu:.4g}) / {sd:.4g})"
    e = e[name]()
    e = sp.expand(e) if name in ("linear", "quadratic", "cubic", "quartic") else e
    return str(e.xreplace({v: sp.Float(v, 4) for v in e.atoms(sp.Float)}))


def symbolic_posterior(model, X, y, *, edges=None, forms=None, prior_precision: float = 1e-6,
                       degenerate: str = "keep", gauge: str = "complement"):
    """Laplace posterior (canonical gauge) + form posterior for every edge (or the listed (l, j, i) edges).
    Returns (LaplacePosterior, {edge: EdgeForms}). degenerate: see edge_forms.
    gauge: covariance of the edge coefficients, "complement" (default, 0.1.1) or "canonical" (covariance of the canonical
    edge; see LaplacePosterior.edge_coef). The probabilities say how compatible an edge of THIS trained model is with a
    form, given the form library, the priors and the discrepancy model; they are not probabilities that a law is true."""
    lp = laplace_posterior(model, X, y, prior_precision=prior_precision)
    m = lp.model
    if gauge == "complement" and m.depth > 1:
        import warnings
        warnings.warn("symbolic_posterior on a model with a hidden layer uses gauge='complement' by default (kept for "
                      "reproducibility of 0.1.0 and 0.1.1). Its covariance is several times too wide on inner edges; on "
                      "refined models it reported real edges as 'undetermined'. Use polish() and gauge='canonical' "
                      "(docs/validation.md).", UserWarning, stacklevel=2)
    if edges is None:
        edges = [(l, j, i) for l, L in enumerate(m.layers) for j in range(L.d_out) for i in range(L.d_in)]
    return lp, {e: edge_forms(lp, *e, forms=forms, degenerate=degenerate, gauge=gauge) for e in edges}
