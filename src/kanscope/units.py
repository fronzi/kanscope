"""Dimensional analysis for KANs: dimensions, Buckingham Pi groups, dimensionally homogeneous models and a
homogeneity diagnostic for any model.

Dimensions are integer/rational exponent vectors over the SI base dimensions
    M (kg), L (m), T (s), Theta (K), I (A), N (mol), J (cd).
Values must be in coherent SI units (no prefixes): the parser reads dimensions, not conversion factors.

Buckingham Pi (exact rational arithmetic): with D the (n_base x n_vars) dimension matrix of rank k, choose k
"repeating" variables R with D_R of full column rank; every other variable j gives the group
    pi_j = x_j * prod_{r in R} x_r^(-a_r),   D_R a = D_j,
and the output y is made dimensionless by  y / prod_{r in R} x_r^(c_r),  D_R c = D_y.
The groups are a basis of the dimensionless monomials; the basis is NOT unique (any invertible change of basis,
e.g. Re vs 1/Re, gives the same function class). Attributions computed on the groups (Sobol indices of g) depend on
that choice; with log-features, inverting a group only flips a sign and leaves Sobol indices unchanged, but mixing
groups (pi_1 * pi_2) does change them. State the basis with every attribution.

Homogeneity diagnostic (Euler's theorem for a change of units): a law y = f(x) is dimensionally homogeneous iff, for
every base dimension d,
    r_d(x) = sum_i D_{d i} x_i df/dx_i - D_{d y} f(x) = 0.
``homogeneity_residual`` evaluates r_d on data with autograd (no extrapolation outside the data range) and reports
it relative to the size of the terms. It applies to any differentiable model.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
import torch
import torch.nn as nn

from .model import KAN

BASE = ("M", "L", "T", "Theta", "I", "N", "J")
_SYM = {
    "kg": {"M": 1}, "m": {"L": 1}, "s": {"T": 1}, "K": {"Theta": 1}, "A": {"I": 1}, "mol": {"N": 1},
    "cd": {"J": 1},
    "N": {"M": 1, "L": 1, "T": -2}, "Pa": {"M": 1, "L": -1, "T": -2}, "J": {"M": 1, "L": 2, "T": -2},
    "W": {"M": 1, "L": 2, "T": -3}, "Hz": {"T": -1}, "C": {"I": 1, "T": 1},
    "V": {"M": 1, "L": 2, "T": -3, "I": -1}, "ohm": {"M": 1, "L": 2, "T": -3, "I": -2},
    "1": {},
}
_TOKEN = re.compile(r"^([A-Za-z]+|1)(?:\^?\(?(-?\d+(?:/\d+)?)\)?)?$")


def dimension(unit: str) -> np.ndarray:
    """Exponent vector (object array of Fractions over BASE) of a unit string such as 'kg m^-3', 'm/s^2',
    'Pa s', 'm^(1/2)'. 'J/(mol K)' is not supported (use 'J mol^-1 K^-1'). '1' or '' is dimensionless."""
    v = {b: Fraction(0) for b in BASE}
    unit = unit.strip()
    if unit in ("", "1", "-"):
        return np.array([v[b] for b in BASE], dtype=object)
    parts, depth, cur = [], 0, ""
    for ch in unit:                                 # split on '/' outside parentheses only
        depth += (ch == "(") - (ch == ")")
        if ch == "/" and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    parts.append(cur)
    num, *den = parts
    if len(den) > 1:
        raise ValueError(f"at most one '/' allowed in {unit!r}")
    for part, sign in ((num, 1), (den[0] if den else "", -1)):
        for tok in part.replace("*", " ").replace("·", " ").split():
            mt = _TOKEN.match(tok)
            if not mt or mt.group(1) not in _SYM:
                raise ValueError(f"unknown unit token {tok!r} in {unit!r} (SI symbols without prefixes)")
            e = Fraction(mt.group(2)) if mt.group(2) else Fraction(1)
            for b, x in _SYM[mt.group(1)].items():
                v[b] += sign * e * x
    return np.array([v[b] for b in BASE], dtype=object)


def _as_dim(d):
    if isinstance(d, str):
        return dimension(d)
    a = np.array([Fraction(x) for x in d], dtype=object)
    if a.shape != (len(BASE),):
        raise ValueError(f"dimension vectors have {len(BASE)} entries {BASE}")
    return a


def _rank(Mx):
    """Rank and pivot columns of a Fraction matrix (list of lists) by Gaussian elimination."""
    A = [list(r) for r in Mx]
    rows, cols = len(A), len(A[0]) if A else 0
    piv, r = [], 0
    for c in range(cols):
        p = next((i for i in range(r, rows) if A[i][c] != 0), None)
        if p is None:
            continue
        A[r], A[p] = A[p], A[r]
        for i in range(rows):
            if i != r and A[i][c] != 0:
                f = A[i][c] / A[r][c]
                A[i] = [x - f * y for x, y in zip(A[i], A[r])]
        piv.append(c)
        r += 1
        if r == rows:
            break
    return r, piv


def _solve(Am, b):
    """Least-squares-free exact solve of the consistent system Am a = b (Am: n_base x k, full column rank)."""
    k = len(Am[0])
    aug = [list(r) + [bi] for r, bi in zip(Am, b)]
    rows = len(aug)
    r, where = 0, [-1] * k
    for c in range(k):
        p = next((i for i in range(r, rows) if aug[i][c] != 0), None)
        if p is None:
            continue
        aug[r], aug[p] = aug[p], aug[r]
        piv = aug[r][c]
        aug[r] = [x / piv for x in aug[r]]
        for i in range(rows):
            if i != r and aug[i][c] != 0:
                f = aug[i][c]
                aug[i] = [x - f * y for x, y in zip(aug[i], aug[r])]
        where[c] = r
        r += 1
    for i in range(r, rows):
        if aug[i][k] != 0:
            raise ValueError("dimension not expressible in the repeating variables")
    return [aug[where[c]][k] if where[c] >= 0 else Fraction(0) for c in range(k)]


@dataclass
class PiBasis:
    names: list                 # input variable names
    dims: np.ndarray            # (n_base, n_vars) Fractions
    out_dim: np.ndarray         # (n_base,) Fractions
    repeating: list             # names of repeating variables
    exponents: np.ndarray       # (n_pi, n_vars) Fractions: pi_k = prod_i x_i^exponents[k, i]
    out_exponents: np.ndarray   # (n_vars,) Fractions: y_ref = prod_i x_i^out_exponents[i]

    @property
    def n_pi(self) -> int:
        return self.exponents.shape[0]

    def labels(self, latex: bool = True) -> list:
        return [_monomial(self.names, row, latex) for row in self.exponents]

    def ref_label(self, latex: bool = True) -> str:
        return _monomial(self.names, self.out_exponents, latex)

    def _f(self, M):
        return torch.as_tensor(np.array(M, dtype=float))

    def log_pi(self, X):
        """log of the groups: (N, n_pi). Inputs must be positive."""
        X = torch.as_tensor(X)
        if (X <= 0).any():
            raise ValueError("dimensional inputs must be positive (magnitudes)")
        return torch.log(X) @ self._f(self.exponents).to(X.dtype).T

    def log_ref(self, X):
        X = torch.as_tensor(X)
        return torch.log(X) @ self._f(self.out_exponents).to(X.dtype)

    def summary(self) -> str:
        lines = [f"{len(self.names)} variables, rank {len(self.repeating)}, {self.n_pi} dimensionless groups "
                 f"(repeating: {', '.join(self.repeating)})"]
        lines += [f"  pi_{k + 1} = {s}" for k, s in enumerate(self.labels(latex=False))]
        lines.append(f"  y / ({self.ref_label(latex=False)}) is dimensionless")
        return "\n".join(lines)


def _monomial(names, row, latex):
    num, den = [], []
    for n, e in zip(names, row):
        if e == 0:
            continue
        ae = abs(e)
        p = "" if ae == 1 else (f"^{{{ae}}}" if latex else f"^{ae}")
        (num if e > 0 else den).append(f"{n}{p}")
    sep = r"\," if latex else " "
    s = sep.join(num) if num else "1"
    if den:
        s = (rf"\frac{{{s}}}{{{sep.join(den)}}}" if latex else f"{s} / ({' '.join(den)})")
    return f"${s}$" if latex else s


def pi_groups(variables: dict, output: str | list = "1", repeating: list | None = None) -> PiBasis:
    """Buckingham Pi basis. variables: {name: unit string or exponent vector}; output: unit of y.
    repeating: k names whose dimensions are independent (default: the first independent ones, in order)."""
    names = list(variables)
    D = np.array([_as_dim(variables[n]) for n in names], dtype=object).T          # (n_base, n_vars)
    dy = _as_dim(output)
    k, piv = _rank(D.tolist())
    if repeating is None:
        rep = [names[i] for i in piv]
    else:
        rep = list(repeating)
        sub = D[:, [names.index(r) for r in rep]]
        if len(rep) != k or _rank(sub.tolist())[0] != k:
            raise ValueError(f"repeating variables must be {k} with independent dimensions")
    ri = [names.index(r) for r in rep]
    DR = D[:, ri].tolist()
    rows = []
    for j, n in enumerate(names):
        if j in ri:
            continue
        a = _solve(DR, list(D[:, j]))
        row = [Fraction(0)] * len(names)
        row[j] = Fraction(1)
        for r, ar in zip(ri, a):
            row[r] = -ar
        rows.append(row)
    c = _solve(DR, list(dy))
    out = [Fraction(0)] * len(names)
    for r, cr in zip(ri, c):
        out[r] = cr
    E = np.array(rows, dtype=object).reshape(len(rows), len(names))
    return PiBasis(names, D, dy, rep, E, np.array(out, dtype=object))


class DimensionalKAN(nn.Module):
    """y = y_ref(x) * g(log pi(x))  (or y_ref(x) * exp(g(log pi(x))) with log_output=True, for positive outputs
    spanning orders of magnitude), g a KAN on the log-groups. Dimensionally homogeneous for ANY parameters.
    If the basis has no groups, g is a learnable constant."""

    def __init__(self, basis: PiBasis, hidden=(4,), log_output: bool = False, **kan_kwargs):
        super().__init__()
        self.basis = basis
        self.log_output = log_output
        if basis.n_pi:
            self.g = KAN([basis.n_pi, *hidden, 1], **kan_kwargs)
        else:
            self.g = None
            self.const = nn.Parameter(torch.zeros(1))

    def features(self, X):
        return self.basis.log_pi(X)

    def forward(self, X):
        X = torch.as_tensor(X)
        ref = torch.exp(self.basis.log_ref(X))
        gz = self.g(self.features(X))[:, 0] if self.g is not None else self.const.expand(len(X))
        return (ref * (torch.exp(gz) if self.log_output else gz))[:, None]

    @torch.no_grad()
    def set_domains(self, X, margin: float = 0.05):
        """Layer-0 domain of g from the range of the log-groups on X (call before training)."""
        if self.g is None:
            return
        Z = self.features(X)
        lo, hi = Z.min(0).values, Z.max(0).values
        w = (hi - lo).clamp_min(1e-12)
        self.g.layers[0].set_domain(lo - margin * w, hi + margin * w)


def fit_dimensional(model: DimensionalKAN, X, y, **fit_kwargs):
    """Train g on the dimensionless data (log pi(X), y / y_ref(X)) with kanscope.fit. Returns the loss history."""
    from .model import fit
    X = torch.as_tensor(X)
    y = torch.as_tensor(y).reshape(-1)
    target = y / torch.exp(model.basis.log_ref(X))
    if model.log_output:
        if (target <= 0).any():
            raise ValueError("log_output needs positive targets")
        target = torch.log(target)
    if model.g is None:
        with torch.no_grad():
            model.const.fill_(float(target.mean()))
        return []
    model.set_domains(X)
    return fit(model.g, model.features(X), target, **fit_kwargs)


def homogeneity_residual(f, X, variables: dict, output: str | list = "1", output_index: int = 0):
    """Relative violation of dimensional homogeneity of a differentiable model f on the data X.

    Returns {base: (median, max) of |r_d| / (sum_i |D_di x_i df/dx_i| + |D_dy f|)} for every base dimension that
    occurs, plus 'overall': the max over dimensions of the median. 0 for a homogeneous law (to rounding);
    O(1) for a law that mixes dimensions."""
    names = list(variables)
    D = np.array([[float(x) for x in _as_dim(variables[n])] for n in names]).T     # (n_base, n_vars)
    dy = np.array([float(x) for x in _as_dim(output)])
    X = torch.as_tensor(X).clone().requires_grad_(True)
    with torch.enable_grad():
        out = f(X)
        out = out[:, output_index] if out.ndim == 2 else out
        grad = torch.autograd.grad(out.sum(), X)[0]
    xg = (X * grad).detach().numpy()                                                # (N, n_vars)
    fv = out.detach().numpy()
    res = {}
    for d, b in enumerate(BASE):
        if not (D[d].any() or dy[d]):
            continue
        r = xg @ D[d] - dy[d] * fv
        scale = np.abs(xg * D[d]).sum(1) + abs(dy[d]) * np.abs(fv)
        rel = np.abs(r) / np.maximum(scale, 1e-300)
        res[b] = (float(np.median(rel)), float(rel.max()))
    res["overall"] = max(v[0] for v in res.values()) if res else 0.0
    return res
