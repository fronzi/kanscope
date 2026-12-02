"""Exact Sobol (functional ANOVA) indices of KANs.

Sobol indices are properties of the function f, not of its parametrisation: they are invariant under the whole
gauge group G_0 and identical for any two models computing the same f (different basins, Ritt pairs).

Input measure: a product measure mu = mu_1 x ... x mu_n0 (independent inputs), either
  "uniform":   uniform on the layer-0 domain of every input, or
  "empirical": the product of the empirical marginals of data X (NOT the joint data distribution).
Closed index of a subset u:  S^clo_u = Var(E[f | x_u]) / Var(f).
First order S_i = S^clo_{i};  total S_Ti = 1 - S^clo_{-i};  second-order interaction
S_ij = S^clo_{ij} - S_i - S_j.

Methods
- "additive" (depth 1): f_o = sum_i phi_oi(x_i) + b, S_i = Var(phi_oi) / sum_k Var(phi_ok). Exact.
- "moments" (depth 2, polynomial basis, no clamping on the support): exact closed form. With
  t_q = sum_i phi~_qi(x_i) + c_q (downstream variable of hidden unit q) and f_o = sum_q g_oq(t_q) + b_o,
  g_oq a polynomial of degree R = K - 1,
      E[f_o | x_u] = sum_q G_oq(U_q),   U_q = sum_{i in u} phi~_qi(x_i),
      G_oq(U) = sum_r gamma_qr U^r,  gamma_qr = sum_{m>=r} beta_oqm C(m, r) E[(V_q + c_q)^(m-r)],
  V_q = sum_{i not in u} phi~_qi. Var(E[f|x_u]) needs only bivariate moments E[U_q^r U_q'^s], obtained by
  binomial convolution over i in u of the one-dimensional joint moments E[phi~_qi^a phi~_q'i^b], which are exact
  (Gauss-Legendre for "uniform", sample means for "empirical"). Cost: polynomial in n0, H and K; no grid.
  Exactness needs every t_q to stay in [-1, 1] on the support (checked exactly: the range of an additive unit
  is the sum of the per-input ranges).
- "quadrature" (any depth, polynomial basis, uniform measure): tensor Gauss-Legendre with (K-1)^L + 1 nodes per
  input, exact for polynomials; used when the grid has <= max_grid points. Clamping is checked numerically on the
  grid and on random points only, so exactness rests on that check.
- "mc": Saltelli (first order) and Jansen (total) estimators on scrambled Sobol' points (uniform) or column-
  resampled data (empirical), with bootstrap 95% intervals. An ESTIMATE, never labelled exact.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
import torch

from .model import KAN


@dataclass
class SobolReport:
    first: np.ndarray            # (n_out, n_in)
    total: np.ndarray            # (n_out, n_in)
    second: np.ndarray | None    # (n_out, n_in, n_in), symmetric interaction indices S_ij, zero diagonal
    variance: np.ndarray         # (n_out,) Var f under the measure
    mean: np.ndarray             # (n_out,)
    measure: str
    method: str
    exact: bool
    ci: dict | None = None       # mc only: {'first': (lo, hi), 'total': (lo, hi)} arrays
    warnings: list = field(default_factory=list)

    def summary(self, input_names=None, output=0) -> str:
        n = self.first.shape[1]
        names = input_names or [f"x{i + 1}" for i in range(n)]
        tag = "exact" if self.exact else "estimate"
        lines = [f"Sobol indices, output {output}: method={self.method} ({tag}), measure={self.measure}, "
                 f"Var f={self.variance[output]:.6g}",
                 f"{'input':>8} {'first':>9} {'total':>9}"]
        for i in range(n):
            lines.append(f"{names[i]:>8} {self.first[output, i]:9.5f} {self.total[output, i]:9.5f}")
        lines.append(f"sum of first-order = {self.first[output].sum():.5f} (1 - this = interaction share)")
        return "\n".join(lines + [f"! {w}" for w in self.warnings])


# --------------------------------------------------------------------------- measures

def _domain0(model):
    return model.layers[0].domain().detach().cpu().numpy()            # (n0, 2)


def _nodes(model, X, measure, m):
    """Per-input nodes Z (M, n0) and weights w (M,) summing to 1 (same weights for every input)."""
    if measure == "uniform":
        g, wg = np.polynomial.legendre.leggauss(m)
        lo, hi = _domain0(model).T
        Z = lo + (g[:, None] + 1) * 0.5 * (hi - lo)
        return Z, wg / 2.0
    if measure == "empirical":
        if X is None:
            raise ValueError("measure='empirical' needs data X")
        Xn = np.asarray(X.detach().cpu().numpy() if torch.is_tensor(X) else X, dtype=np.float64)
        return Xn, np.full(len(Xn), 1.0 / len(Xn))
    raise ValueError("measure must be 'uniform' or 'empirical'")


def _support_ranges(model, X, measure, phi_fn):
    """min / max of each edge function of layer 0 over the support of each input marginal: (H, n0) each."""
    if measure == "uniform":
        lo, hi = _domain0(model).T
        Z = lo + np.linspace(0, 1, 4001)[:, None] * (hi - lo)
    else:
        Z = np.asarray(X.detach().cpu().numpy() if torch.is_tensor(X) else X, dtype=np.float64)
    P = phi_fn(Z)                                                     # (M, H, n0)
    return P.min(0), P.max(0)


def _edges(L, Z):
    with torch.no_grad():
        return L.edges(torch.as_tensor(Z, dtype=L.coef.dtype)).cpu().numpy()


# --------------------------------------------------------------------------- moment algebra

def _binom(R):
    C = np.zeros((R + 1, R + 1))
    for r in range(R + 1):
        for a in range(r + 1):
            C[r, a] = math.comb(r, a)
    return C


def _conv1(a, b, C):
    """Moments of X + Y (independent) from moments of X and Y (length R+1 each)."""
    R = len(a) - 1
    return np.array([sum(C[r, k] * a[k] * b[r - k] for k in range(r + 1)) for r in range(R + 1)])


def _factorials(R):
    return np.array([math.factorial(i) for i in range(R + 1)], dtype=float)


def _conv2(A, B, C=None):
    """Bivariate moments of (X1+Y1, X2+Y2), (X1,X2) independent of (Y1,Y2); arrays (R+1, R+1).

    out[r, s] = sum_{a<=r, b<=s} C(r,a) C(s,b) A[a,b] B[r-a, s-b]. Dividing every moment by a! b! turns the binomial
    weights into a plain 2-D convolution, computed by scipy (exact sums, no FFT), then truncated and rescaled.
    C (binomial table) is accepted for backward compatibility and not needed."""
    from scipy.signal import convolve2d
    R = A.shape[0] - 1
    f = _factorials(R)
    F = np.outer(f, f)
    return convolve2d(A / F, B / F, mode="full")[: R + 1, : R + 1] * F


def _monomial_coeffs(basis, coef):
    """Monomial coefficients in t of sum_k coef[..., k] B_k(t) (exact interpolation at Chebyshev nodes)."""
    K = basis.K
    t = np.cos(np.pi * (np.arange(K) + 0.5) / K)
    with torch.no_grad():
        B = basis(torch.as_tensor(t)).cpu().numpy()                    # (K, K): B_k(t_n)
    V = np.vander(t, K, increasing=True)                              # t_n^m
    T = np.linalg.solve(V, B)                                         # B_k(t) = sum_m T[m, k] t^m
    return coef @ T.T                                                 # (..., K) in powers of t


class _Depth2:
    """Exact closed indices for a depth-2 polynomial KAN under a product measure."""

    def __init__(self, model, X, measure):
        L0, L1 = model.layers
        self.n0, self.H, self.n_out = L0.d_in, L0.d_out, L1.d_out
        K0, K1 = L0.basis.K, L1.basis.K
        self.R = R = K1 - 1
        m = max(1, (R * (K0 - 1)) + 1)                                # Gauss exact to degree 2R(K0-1)
        Z, w = _nodes(model, X, measure, m)
        a, b = L1.a.detach().cpu().numpy(), L1.b.detach().cpu().numpy()
        P = _edges(L0, Z) * a[None, :, None]                          # phi~_qi(z_i): (M, H, n0)
        self.c = a * L0.bias.detach().cpu().numpy() + b               # (H,)
        lo, hi = _support_ranges(model, X, measure, lambda ZZ: _edges(L0, ZZ) * a[None, :, None])
        self.t_range = np.stack([lo.sum(1) + self.c, hi.sum(1) + self.c], 1)
        pw = P[..., None] ** np.arange(R + 1)                         # (M, H, n0, R+1)
        # joint 1-D moments E[phi~_qi^a phi~_q'i^b]: (n0, H, H, R+1, R+1)
        self.M = np.einsum("n,nqia,nrib->iqrab", w, pw, pw)
        self.beta = _monomial_coeffs(L1.basis, L1.coef.detach().cpu().numpy())   # (n_out, H, K1)
        self.bias = L1.bias.detach().cpu().numpy()
        self.C = _binom(R)

    @property
    def clamped(self):
        return bool((self.t_range[:, 0] < -1 - 1e-12).any() or (self.t_range[:, 1] > 1 + 1e-12).any())

    def _univ(self, q, idx):
        """Moments of sum_{i in idx} phi~_qi + c_q."""
        R = self.R
        mom = self.c[q] ** np.arange(R + 1)
        for i in idx:
            mom = _conv1(mom, self.M[i, q, q, :, 0], self.C)
        return mom

    def _joint(self, q, p, idx):
        R = self.R
        J = np.zeros((R + 1, R + 1))
        J[0, 0] = 1.0
        for i in idx:
            J = _conv2(J, self.M[i, q, p], self.C)
        return J

    def closed_var(self, u):
        """Var(E[f_o | x_u]) for every output o: (n_out,)."""
        u = sorted(u)
        rest = [i for i in range(self.n0) if i not in u]
        R, C, H = self.R, self.C, self.H
        gam = np.zeros((self.n_out, H, R + 1))
        for q in range(H):
            mu = self._univ(q, rest)                                  # includes c_q
            for r in range(R + 1):
                gam[:, q, r] = sum(self.beta[:, q, mm] * C[mm, r] * mu[mm - r] for mm in range(r, R + 1))
        J = {(q, p): self._joint(q, p, u) for q in range(H) for p in range(q, H)}
        var = np.zeros(self.n_out)
        for q in range(H):
            for p in range(H):
                Jqp = J[(q, p)] if q <= p else J[(p, q)].T
                cov = Jqp - np.outer(J[(q, q)][:, 0], J[(p, p)][:, 0])
                var += np.einsum("or,rs,os->o", gam[:, q], cov, gam[:, p])
        return var

    def mean(self):
        rest = list(range(self.n0))
        out = self.bias.copy()
        for q in range(self.H):
            mu = self._univ(q, rest)
            out += self.beta[:, q] @ mu
        return out


# --------------------------------------------------------------------------- quadrature and MC

def _grid_eval(model, Z1, chunk=200_000):
    """f on the tensor grid of per-input nodes Z1 (m, n0): returns array (n_out, m, ..., m)."""
    m, n0 = Z1.shape
    idx = np.indices((m,) * n0).reshape(n0, -1).T
    out = []
    with torch.no_grad():
        for s in range(0, len(idx), chunk):
            I = idx[s:s + chunk]
            Xg = torch.as_tensor(Z1[I, np.arange(n0)], dtype=model.layers[0].coef.dtype)
            out.append(model(Xg).cpu().numpy())
    F = np.concatenate(out, 0)
    return F.T.reshape((F.shape[1],) + (m,) * n0)


def _closed_from_grid(F, w, u):
    n0 = F.ndim - 1
    rest = [i for i in range(n0) if i not in u]
    G = F
    for ax in sorted(rest, reverse=True):
        G = np.tensordot(G, w, axes=([ax + 1], [0]))
    # G now has axes (out, u...) in increasing order of u
    mean = G
    for _ in u:
        mean = np.tensordot(mean, w, axes=([1], [0]))
    D = G - mean.reshape((-1,) + (1,) * len(u))
    V = D ** 2
    for _ in u:
        V = np.tensordot(V, w, axes=([1], [0]))
    return V


def _mc(model, X, measure, n, seed, n_boot=200):
    from scipy.stats import qmc
    n0 = model.layers[0].d_in
    rng = np.random.default_rng(seed)
    if measure == "uniform":
        lo, hi = _domain0(model).T
        S = qmc.Sobol(2 * n0, scramble=True, seed=seed).random(n)
        A, B = lo + S[:, :n0] * (hi - lo), lo + S[:, n0:] * (hi - lo)
    else:
        Xn = np.asarray(X.detach().cpu().numpy() if torch.is_tensor(X) else X, dtype=np.float64)
        A = np.stack([Xn[rng.integers(0, len(Xn), n), i] for i in range(n0)], 1)
        B = np.stack([Xn[rng.integers(0, len(Xn), n), i] for i in range(n0)], 1)
    dt = model.layers[0].coef.dtype
    f = lambda Z: model(torch.as_tensor(Z, dtype=dt)).detach().cpu().numpy()
    with torch.no_grad():
        fA, fB = f(A), f(B)
        fAB = []
        for i in range(n0):
            ABi = A.copy()
            ABi[:, i] = B[:, i]
            fAB.append(f(ABi))
    fAB = np.stack(fAB, 0)                                            # (n0, n, n_out)

    def est(ix):
        a, b, ab = fA[ix], fB[ix], fAB[:, ix]
        var = np.concatenate([a, b]).var(0)
        S1 = (b[None] * (ab - a[None])).mean(1) / var
        ST = 0.5 * ((a[None] - ab) ** 2).mean(1) / var
        return S1.T, ST.T, var, np.concatenate([a, b]).mean(0)

    S1, ST, var, mean = est(np.arange(n))
    boots = [est(rng.integers(0, n, n)) for _ in range(n_boot)]
    q = lambda k: (np.percentile([bb[k] for bb in boots], 2.5, 0), np.percentile([bb[k] for bb in boots], 97.5, 0))
    return S1, ST, var, mean, {"first": q(0), "total": q(1)}


# --------------------------------------------------------------------------- public API

def sobol(model: KAN, X=None, *, measure: str = "uniform", method: str = "auto", second_order: bool = True,
          n_mc: int = 2 ** 14, seed: int = 0, max_grid: int = 2_000_000) -> SobolReport:
    """Sobol indices of every output of ``model`` under a product input measure (see module docstring)."""
    n0, L = model.layers[0].d_in, model.depth
    warns = []
    poly = model.polynomial
    if method == "auto":
        if L == 1:
            method = "additive"
        elif L == 2 and poly:
            method = "moments"
        elif poly and measure == "uniform" and ((model.layers[0].basis.K - 1) ** L + 1) ** n0 <= max_grid:
            method = "quadrature"
        else:
            method = "mc"

    if method == "additive":
        Lz = model.layers[0]
        Z, w = _nodes(model, X, measure, Lz.basis.K + 1)
        P = _edges(Lz, Z)                                             # (M, n_out, n0)
        mu = np.einsum("n,noi->oi", w, P)
        V = np.einsum("n,noi->oi", w, (P - mu) ** 2)
        tot = V.sum(1)
        S = V / tot[:, None]
        sec = np.zeros(S.shape + (n0,)) if second_order else None
        mean = mu.sum(1) + Lz.bias.detach().cpu().numpy()
        exact = poly or measure == "empirical"
        if not exact:
            warns.append("B-spline edges with the uniform measure: Gauss quadrature is not exact")
        return SobolReport(S, S.copy(), sec, tot, mean, measure, "additive", exact, None, warns)

    if method == "moments":
        if L != 2 or not poly:
            raise ValueError("method='moments' needs a depth-2 polynomial KAN")
        D2 = _Depth2(model, X, measure)
        if D2.clamped:
            warns.append("hidden units leave their domain on the support (clamping): f is not polynomial there; "
                         "falling back to the MC estimator. To get exact indices, train with "
                         "kl.fit(..., support=(lo, hi)) so that hidden domains cover the whole input box")
            method = "mc"
        else:
            allv = D2.closed_var(range(n0))
            first = np.stack([D2.closed_var([i]) for i in range(n0)], 1) / allv[:, None]
            total = 1 - np.stack([D2.closed_var([k for k in range(n0) if k != i]) for i in range(n0)], 1) / allv[:, None]
            sec = None
            if second_order:
                sec = np.zeros((model.layers[-1].d_out, n0, n0))
                for i, j in combinations(range(n0), 2):
                    s = D2.closed_var([i, j]) / allv - first[:, i] - first[:, j]
                    sec[:, i, j] = sec[:, j, i] = s
            if D2.R > 15:
                warns.append(f"outer edges of degree {D2.R}: the closed form loses digits by cancellation (rounding "
                             "spread about 1e-12 at degree 15 and 1e-7 at degree 20 in our tests); compare with "
                             "method='quadrature' or use a smaller K if you need more digits")
            return SobolReport(first, total, sec, allv, D2.mean(), measure, "moments", True, None, warns)

    if method == "quadrature":
        if measure != "uniform":
            raise ValueError("quadrature is implemented for the uniform measure")
        m = (model.layers[0].basis.K - 1) ** L + 1
        if m ** n0 > max_grid:
            raise ValueError(f"quadrature needs a tensor grid of {m}^{n0} = {m ** n0:.3g} points, more than "
                             f"max_grid = {max_grid}; use method='mc', or raise max_grid if the memory allows")
        Z, w = _nodes(model, None, "uniform", m)
        F = _grid_eval(model, Z)
        with torch.no_grad():
            Xg = torch.as_tensor(Z[np.random.default_rng(seed).integers(0, m, (20000, n0)), np.arange(n0)])
            lo, hi = _domain0(model).T
            Xr = torch.as_tensor(lo + np.random.default_rng(seed + 1).random((20000, n0)) * (hi - lo))
            cl = max(float(Lh.clamped_fraction(h).max()) for Xs in (Xg, Xr)
                     for Lh, h in zip(model.layers[1:], model.activations(Xs)[1:-1]))
        if cl > 0:
            warns.append("clamping detected in hidden layers: quadrature is not exact; use method='mc'")
        allv = _closed_from_grid(F, w, list(range(n0)))
        first = np.stack([_closed_from_grid(F, w, [i]) for i in range(n0)], 1) / allv[:, None]
        total = 1 - np.stack([_closed_from_grid(F, w, [k for k in range(n0) if k != i])
                              for i in range(n0)], 1) / allv[:, None]
        sec = None
        if second_order:
            sec = np.zeros((F.shape[0], n0, n0))
            for i, j in combinations(range(n0), 2):
                s = _closed_from_grid(F, w, [i, j]) / allv - first[:, i] - first[:, j]
                sec[:, i, j] = sec[:, j, i] = s
        mean = F
        for _ in range(n0):
            mean = np.tensordot(mean, w, axes=([1], [0]))
        warns.append("exactness of the quadrature assumes no clamping; checked on 40000 points only")
        return SobolReport(first, total, sec, allv, np.atleast_1d(mean), measure, "quadrature", cl == 0, None, warns)

    if method == "mc":
        S1, ST, var, mean, ci = _mc(model, X, measure, n_mc, seed)
        warns.append(f"Monte Carlo estimate (n={n_mc}, bootstrap 95% intervals in .ci); second order not computed")
        return SobolReport(S1, ST, None, var, mean, measure, "mc", False, ci, warns)
    raise ValueError(f"unknown method {method!r}")


def closed_index(model: KAN, u, X=None, *, measure: str = "uniform") -> np.ndarray:
    """Exact closed Sobol index Var(E[f|x_u]) / Var(f) of any input subset u (depth <= 2, polynomial basis)."""
    if model.depth == 1:
        rep = sobol(model, X, measure=measure, method="additive", second_order=False)
        return rep.first[:, sorted(u)].sum(1)
    D2 = _Depth2(model, X, measure)
    if D2.clamped:
        raise ValueError("hidden units are clamped on the support: no exact closed form")
    return D2.closed_var(u) / D2.closed_var(range(D2.n0))


def sobol_mc(fn, lo, hi, *, n: int = 2 ** 13, seed: int = 0, n_boot: int = 200) -> SobolReport:
    """Saltelli (first order) / Jansen (total) Monte Carlo estimate for ANY callable fn: (N, d) array -> (N,) or
    (N, n_out), with independent uniform inputs on the box [lo, hi]. Scrambled Sobol' points, bootstrap 95%
    intervals. An ESTIMATE (exact=False); used as the model-agnostic baseline."""
    from scipy.stats import qmc
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    d = len(lo)
    rng = np.random.default_rng(seed)
    S = qmc.Sobol(2 * d, scramble=True, seed=seed).random(n)
    A, B = lo + S[:, :d] * (hi - lo), lo + S[:, d:] * (hi - lo)
    ev = lambda Z: np.asarray(fn(Z), float).reshape(len(Z), -1)
    fA, fB = ev(A), ev(B)
    fAB = []
    for i in range(d):
        ABi = A.copy()
        ABi[:, i] = B[:, i]
        fAB.append(ev(ABi))
    fAB = np.stack(fAB, 0)

    def est(ix):
        a, b, ab = fA[ix], fB[ix], fAB[:, ix]
        var = np.concatenate([a, b]).var(0)
        return ((b[None] * (ab - a[None])).mean(1) / var).T, (0.5 * ((a[None] - ab) ** 2).mean(1) / var).T, var, \
            np.concatenate([a, b]).mean(0)

    S1, ST, var, mean = est(np.arange(n))
    boots = [est(rng.integers(0, n, n)) for _ in range(n_boot)]
    q = lambda k: (np.percentile([bb[k] for bb in boots], 2.5, 0), np.percentile([bb[k] for bb in boots], 97.5, 0))
    return SobolReport(S1, ST, None, var, mean, "uniform", "mc", False, {"first": q(0), "total": q(1)},
                       [f"Monte Carlo estimate (n={n}, bootstrap 95% intervals in .ci)"])


@dataclass
class DependentSobol:
    """Variance-based indices under the JOINT distribution of the data (dependent inputs allowed).
    first_full[i]  = Var(E[f | X_i]) / Var f      : what X_i explains, including what it shares with correlated inputs
    total_ind[i]   = E[Var(f | X_-i)] / Var f     : what only X_i explains once all other inputs are known
    With independent inputs these are the first-order and total Sobol indices. With dependence they are not a
    decomposition (first_full can sum to more than 1, total_ind to less than 1)."""
    first_full: np.ndarray
    total_ind: np.ndarray
    variance: float
    k: int
    n: int

    def summary(self, names=None) -> str:
        names = names or [f"x{i + 1}" for i in range(len(self.first_full))]
        lines = [f"dependent-input indices (joint data distribution, n={self.n}, k={self.k}), Var f={self.variance:.5g}",
                 f"{'input':>18} {'first (full)':>13} {'total (indep.)':>15}"]
        lines += [f"{nm:>18} {a:13.4f} {b:15.4f}" for nm, a, b in zip(names, self.first_full, self.total_ind)]
        return "\n".join(lines)


def sobol_dependent(fn, X, *, k: int = 30, output: int = 0) -> DependentSobol:
    """Nearest-neighbour estimates of variance-based indices under the empirical joint distribution of X.

    fn: callable (N, d) array -> (N,) or (N, n_out) (a KAN can be passed directly). Only points close to the data are
    evaluated: for total_ind, x_i of each sample is replaced by the x_i of its k nearest neighbours in the
    standardised space of the other inputs. first_full uses the k nearest neighbours along x_i, with the
    within-window noise (variance / k) subtracted.
    ESTIMATES with a smoothing bias that grows with k / n and with the number of inputs (curse of dimensionality for
    total_ind); check the sensitivity to k."""
    from scipy.spatial import cKDTree
    if isinstance(fn, torch.nn.Module):
        mod = fn

        def fn(Z, mod=mod):
            with torch.no_grad():
                return mod(torch.as_tensor(Z, dtype=next(mod.parameters()).dtype)).cpu().numpy()
    Xn = np.asarray(X.detach().cpu().numpy() if torch.is_tensor(X) else X, dtype=np.float64)
    n, d = Xn.shape
    k = min(k, n - 1)
    ev = lambda Z: np.asarray(fn(Z), float).reshape(len(Z), -1)[:, output]
    f = ev(Xn)
    V = float(f.var())
    Zs = (Xn - Xn.mean(0)) / np.where(Xn.std(0) > 0, Xn.std(0), 1.0)
    first, total = np.zeros(d), np.zeros(d)
    for i in range(d):
        _, nb = cKDTree(Zs[:, [i]]).query(Zs[:, [i]], k=k)                 # neighbours along x_i (incl. self)
        fw = f[nb]
        first[i] = max(float(fw.mean(1).var() - fw.var(1, ddof=1).mean() / k), 0.0) / V
        rest = [c for c in range(d) if c != i]
        if rest:
            _, nb = cKDTree(Zs[:, rest]).query(Zs[:, rest], k=k)           # neighbours in the other inputs
            H = np.repeat(Xn, k, axis=0)
            H[:, i] = Xn[nb, i].reshape(-1)
            total[i] = float(ev(H).reshape(n, k).var(1, ddof=1).mean()) / V
        else:
            total[i] = 1.0
    return DependentSobol(first, total, V, k, n)
