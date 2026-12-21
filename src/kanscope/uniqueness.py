"""Global uniqueness and minimal width of two-layer KANs [n, m, 1] (EXPERIMENTAL).

``local_identifiability`` answers a local question: is the parameter vector isolated, up to the gauge, among the
networks of the same architecture near it? This module adds what is known about the global question for
F(x) = sum_q Phi_q(sum_p phi_qp(x_p)), from M. Fronzi and C. Stampfl, "Global identifiability of shallow
Kolmogorov-Arnold networks: a sharp threshold on the number of inputs" (manuscript, not yet published; the
statements below are those of the manuscript and carry its level of checking, not a journal's):

  (H2)  Phi_q''' is not identically zero, for every q           (no outer function is a quadratic polynomial);
  (H2') Phi_q''  is not identically zero, for every q           (no outer function is affine);
  (H3)  for every input p the functions 1, phi_1p, ..., phi_mp are linearly independent.

  Theorem (n >= 2m).  m >= 2, n >= 2m, analytic, (H2), (H3)  =>  every network with at most m hidden nodes and the
      same function is a gauge transform (permutation, affine map of each hidden node, constants) of the given one.
  Sharpness.          For n = 2m-1 there are networks with (H2), (H3) that have a second, inequivalent,
      representation of width m; for m <= n <= 2m-2 there are such networks with a representation of smaller width.
      These are exact counterexamples (exponential outer, logarithmic inner functions); they do not say that every
      network below the threshold is non-unique.
  Width theorem.      Under (H2'): the rank of every block H_AB(x) = (d_a d_b F(x)), A and B disjoint sets of
      inputs, is at most min(|A|, |B|, m). If n >= 2m and (H3) holds the generic rank is m whenever |A|, |B| >= m,
      so m = max rank is a property of the function. For n >= 2m-1 and (H3) no representation has fewer nodes.
  Over-wide networks. A function of width m has many inequivalent representations with more than m nodes, for
      every n. Deleting nodes of a trained wide network therefore has no uniqueness guarantee; the supported route
      is: detect m from the function (``detect_width``), then re-represent it at width m (``distill``).

Limits of this module, to be read with every result:
  - the theorems are for analytic networks on a box: polynomial bases without clamping. B-splines are not covered;
  - the hypotheses say "not identically zero": on a trained network every such quantity is non-zero in floating
    point, so ``check_hypotheses`` reports gauge-invariant distances from each degenerate case and compares them
    with a tolerance that is a numerical choice, not part of any theorem;
  - a hidden node that carries a small share of the signal (about 10 % in the numerical studies behind the
    manuscript) was not detected from trained networks; ``detect_width`` on a trained network is exact for the
    function of that network, and its threshold decides what it says about the data;
  - nothing here covers more than one hidden layer or several outputs.
"""

from __future__ import annotations

import copy
import itertools
import math
from dataclasses import dataclass, field

import numpy as np
import torch

from .model import KAN, fit

__all__ = ["UniquenessRegime", "uniqueness_regime", "HypothesisReport", "check_hypotheses", "mixed_hessian",
           "WidthReport", "detect_width", "DistillReport", "distill"]


# ----------------------------------------------------------------------------------------------- 1. regime

@dataclass(frozen=True)
class UniquenessRegime:
    """What the theorems say for an architecture, before looking at any parameter."""
    widths: tuple
    n: int | None
    m: int | None
    regime: str            # 'unique' | 'one-node' | 'sharp-failure' | 'width-undetermined' | 'not-treated' | 'no-theorem'
    unique: bool           # uniqueness up to gauge is proved under ``hypotheses``
    width_determined: bool  # the number of hidden nodes is a property of the function under ``hypotheses``
    hypotheses: tuple
    statement: str

    def summary(self) -> str:
        h = ", ".join(self.hypotheses) if self.hypotheses else "none"
        return f"widths {list(self.widths)}: {self.regime}. {self.statement} Hypotheses: {h}."


def uniqueness_regime(widths) -> UniquenessRegime:
    """Classify an architecture [n, m, 1] by the known global results (see module docstring). Pure function of
    the widths: it does not look at a model. 'unique' means "unique up to gauge among networks with at most m
    hidden nodes, if the hypotheses hold"; it is not a statement about a trained network until
    ``check_hypotheses`` has been read."""
    w = tuple(int(v) for v in widths)
    if len(w) != 3 or w[-1] != 1:
        return UniquenessRegime(w, None, None, "no-theorem", False, False, (),
                                "No global result is known for this architecture: the theorems cover one hidden "
                                "layer and one output.")
    n, m = w[0], w[1]
    if m == 1:
        ok = n >= 2
        return UniquenessRegime(w, n, m, "one-node" if ok else "not-treated", ok, ok,
                                ("Phi' has no zero", "at least two non-constant inner functions") if ok else (),
                                "One hidden node: unique up to an affine map of the node (classical; C1 is enough)."
                                if ok else "One input and one node: f = Phi(phi(x)) can be factored in many ways.")
    if n >= 2 * m:
        return UniquenessRegime(w, n, m, "unique", True, True, ("analytic", "H2", "H3"),
                                f"n = {n} >= 2m = {2 * m}: the network is unique up to gauge among networks with at "
                                "most m hidden nodes, and m is the minimal width.")
    if n == 2 * m - 1:
        return UniquenessRegime(w, n, m, "sharp-failure", False, True, ("analytic", "H2'", "H3"),
                                f"n = {n} = 2m - 1: the minimal width is m, but there are networks satisfying H2 and "
                                "H3 with a second, inequivalent, representation of width m. Uniqueness is not "
                                "guaranteed; excess 0 in local_identifiability does not see these cases.")
    if n >= m:
        return UniquenessRegime(w, n, m, "width-undetermined", False, False, (),
                                f"m <= n = {n} <= 2m - 2: there are networks satisfying H2 and H3 whose function "
                                "also has a representation with fewer hidden nodes. Neither uniqueness nor the "
                                "width is guaranteed.")
    return UniquenessRegime(w, n, m, "not-treated", False, False, (),
                            f"n = {n} < m = {m}: not treated by the known results.")


# ----------------------------------------------------------------------------------------------- helpers

def _two_layer(model: KAN):
    if not isinstance(model, KAN) or model.depth != 2 or model.widths[-1] != 1:
        raise ValueError("this function needs a KAN with widths [n, m, 1]")
    return model.layers[0], model.layers[1]


def _derivative(fn, x, order: int):
    """Derivatives of an elementwise map fn: (N, d) -> (N, d) with respect to its own argument, orders 1..order."""
    x = x.detach().clone().requires_grad_(True)
    out, y = [], fn(x)
    for _ in range(order):
        (y,) = torch.autograd.grad(y.sum(), x, create_graph=True)
        out.append(y)
    return [o.detach() for o in out]


def _poly_residual(z, v, degree: int) -> float:
    """Relative RMS residual of the least-squares fit of v by a polynomial of the given degree in z (both 1-d).
    Invariant under affine maps of z and under adding a constant to v or rescaling it."""
    sd = float(v.std())
    if sd == 0.0:
        return 0.0
    t = (z - z.mean()) / z.std().clamp_min(1e-300)
    A = torch.stack([t ** k for k in range(degree + 1)], 1)
    res = v - A @ torch.linalg.lstsq(A, v[:, None]).solution[:, 0]
    return float(res.pow(2).mean().sqrt()) / sd


def exponential_distance(d1, d2) -> float:
    """|Phi'' - kappa Phi'| / |Phi''| with the best constant kappa: 0 exactly when Phi = c exp(kappa t) + d on the
    sampled points. Invariant under affine maps of the argument. NaN when Phi'' vanishes."""
    n2 = float((d2 ** 2).sum())
    if n2 == 0.0:
        return float("nan")
    kappa = float((d1 * d2).sum() / (d1 ** 2).sum().clamp_min(1e-300))
    return math.sqrt(float(((d2 - kappa * d1) ** 2).sum()) / n2)


# ----------------------------------------------------------------------------------------------- 2. hypotheses

@dataclass
class HypothesisReport:
    """Numerical reading of the hypotheses of the uniqueness theorems on one network. Every number is invariant
    under the gauge group. ``h2``, ``h2_weak``, ``h3`` compare the distances with ``tol``; they are evidence that a
    hypothesis holds with a margin, never a proof."""
    regime: UniquenessRegime
    analytic: bool                 # polynomial basis and no clamped hidden input on X
    clamped: float                 # largest fraction of hidden inputs outside their domain
    independence: np.ndarray       # (n,) smallest eigenvalue of the correlation matrix of phi_1p..phi_mp; H3 needs > 0
    not_affine: np.ndarray         # (m,) relative distance of Phi_q from affine functions; H2' needs > 0
    not_quadratic: np.ndarray      # (m,) relative distance of Phi_q from quadratic polynomials; H2 needs > 0
    exponential: np.ndarray        # (m,) distance of Phi_q from c exp(kappa t) + d (0 = exponential)
    node_share: np.ndarray         # (m,) Var(Phi_q(z_q)) / Var(F)
    tol: float
    h2: bool
    h2_weak: bool
    h3: bool
    notes: list = field(default_factory=list)

    @property
    def supported(self) -> bool:
        """True when the architecture is in the proved regime and every hypothesis holds with margin ``tol``."""
        return bool(self.regime.unique and self.analytic and self.h2 and self.h3)

    def summary(self) -> str:
        f = lambda a: "[" + ", ".join(f"{v:.3g}" for v in a) + "]"
        lines = [self.regime.summary(),
                 f"analytic setting (polynomial basis, no clamping): {self.analytic} (clamped fraction {self.clamped:.2g})",
                 f"H3  independence per input, min eigenvalue (0 = dependent): {f(self.independence)} -> {self.h3}",
                 f"H2' distance of each outer function from affine: {f(self.not_affine)} -> {self.h2_weak}",
                 f"H2  distance of each outer function from quadratic: {f(self.not_quadratic)} -> {self.h2}",
                 f"distance of each outer function from an exponential: {f(self.exponential)}",
                 f"share of the output variance per hidden node: {f(self.node_share)}",
                 f"tolerance {self.tol:g} (numerical choice). Uniqueness supported by the theorem: {self.supported}"]
        return "\n".join(lines + [f"  ! {n}" for n in self.notes])


@torch.no_grad()
def _independence(layer, X) -> np.ndarray:
    """Per input p: smallest eigenvalue of the correlation matrix, on the data, of the m inner functions
    phi_1p, ..., phi_mp. Centring removes the constant, so the value is 0 exactly when 1, phi_1p, ..., phi_mp are
    linearly dependent on the sample, and 1 when the inner functions are uncorrelated."""
    E = layer.edges(X)                                             # (N, m, n)
    E = E - E.mean(0)
    sd = E.pow(2).mean(0).sqrt()                                   # (m, n)
    out = []
    for p in range(layer.d_in):
        if float(sd[:, p].min()) <= 1e-14 * max(float(sd.max()), 1e-300):
            out.append(0.0)                                        # a constant inner function: dependent on 1
            continue
        Z = E[:, :, p] / sd[:, p]
        out.append(max(float(torch.linalg.eigvalsh(Z.T @ Z / len(Z))[0]), 0.0))
    return np.array(out)


def check_hypotheses(model: KAN, X, *, tol: float = 1e-3) -> HypothesisReport:
    """Read the hypotheses (H2), (H2'), (H3) of the uniqueness and width theorems on a network [n, m, 1].

    All quantities are computed on the sample X and are gauge invariant. ``tol`` is the margin below which a
    hypothesis is reported as not holding; 1e-3 is a convention, not a calibrated value.

    Measured limits (3 seeds per law, width-2 networks trained on values and gradients; evidence, not a validation):
    - a law with one exactly quadratic outer function gave ``not_quadratic`` 1.1e-3 to 1.8e-3 on the trained
      networks, above the default tol, against 0.019 to 0.067 for a law without one: read the numbers, and use a
      larger tol (the two groups were separated between 2e-3 and 1.8e-2 in that study);
    - ``independence`` is a conditioning number: x and x^2 on [1, 2] give 3.7e-3 although (H3) holds, and trained
      networks gave 1e-6 to 4e-4 both when (H3) held and when it failed. ``h3`` did not decide (H3) there;
    - a network of the right width fitted to 0.3 % did not have the node structure of the law when one node was
      weak. The hypotheses are then read on a different representation."""
    L0, L1 = _two_layer(model)
    reg = uniqueness_regime(model.widths)
    notes = []
    with torch.no_grad():
        h = L0(X)
        clamped = float(L1.clamped_fraction(h).max())
        clamped = max(clamped, float(L0.clamped_fraction(X).max()))
        outer = L1.edges(h)[:, 0, :]                               # (N, m): Phi_q(z_q)
        F = outer.sum(1)
        share = (outer.var(0, unbiased=False) / F.var(unbiased=False).clamp_min(1e-300)).numpy()
    analytic = bool(model.polynomial and clamped == 0.0)
    if not model.polynomial:
        notes.append("B-spline basis: the theorems are for analytic networks and do not apply as stated")
    if clamped > 0:
        notes.append(f"{100 * clamped:.2g} % of inputs fall outside an edge domain (constant extrapolation): the "
                     "function is not analytic on the box")
    m = L0.d_out
    indep = _independence(L0, X)
    na = np.array([_poly_residual(h[:, q], outer[:, q], 1) for q in range(m)])
    nq = np.array([_poly_residual(h[:, q], outer[:, q], 2) for q in range(m)])
    d1, d2 = _derivative(lambda z: L1.edges(z)[:, 0, :], h, 2)
    ex = np.array([exponential_distance(d1[:, q], d2[:, q]) for q in range(m)])
    if X.shape[0] < 10 * L0.basis.K:
        notes.append("few rows: independence is judged on the sample, not on the interval")
    if (share < 0.02).any():
        notes.append("a hidden node carries less than 2 % of the output variance: its functions are poorly "
                     "determined and the distances for that node are unreliable")
    if reg.regime == "sharp-failure" or reg.regime == "width-undetermined":
        if np.nanmin(ex) < 0.05:
            notes.append("an outer function is close to an exponential: the known counterexamples below the "
                         "threshold n >= 2m have exponential outer functions")
    if int((nq < tol).sum()) == 1 and m >= 2:
        notes.append("exactly one outer function is quadratic: H2 fails as stated; whether one quadratic outer "
                     "function is harmless is an open question in the reference")
    return HypothesisReport(reg, analytic, clamped, indep, na, nq, ex, share, tol,
                            h2=bool((nq > tol).all()), h2_weak=bool((na > tol).all()), h3=bool((indep > tol).all()),
                            notes=notes)


# ----------------------------------------------------------------------------------------------- 3. width

def mixed_hessian(fn, X) -> torch.Tensor:
    """Hessian of a scalar function at every row of X: (N, n, n). fn maps (N, n) -> (N,) or (N, 1) row by row
    (a KAN or any differentiable torch function). Exact (autograd), n backward passes."""
    x = X.detach().clone().requires_grad_(True)
    y = fn(x)
    y = y[:, 0] if y.ndim == 2 else y
    (g,) = torch.autograd.grad(y.sum(), x, create_graph=True)
    rows = []
    for p in range(x.shape[1]):
        (r,) = torch.autograd.grad(g[:, p].sum(), x, retain_graph=True, allow_unused=True)
        rows.append(torch.zeros_like(x) if r is None else r)
    return torch.stack(rows, 1).detach()


@dataclass
class WidthReport:
    """Result of ``detect_width``. ``singular_values[a, i, :]`` are the singular values of the block H_AB of pair
    a at point i, in decreasing order; ``ranks`` the numerical rank of each block."""
    width: int                     # largest j with fraction[j-1] >= min_fraction
    saturated: bool                # width == block size: only a lower bound on the minimal width
    block: int                     # |A| = |B|
    pairs: list                    # the (A, B) pairs used
    singular_values: np.ndarray    # (n_pairs, n_points, block)
    ranks: np.ndarray              # (n_pairs, n_points)
    fraction: np.ndarray           # (block,) share of (pair, point) samples with rank >= j, j = 1..block
    max_rank: int                  # largest rank seen at any sample (the quantity in the theorem)
    threshold: str
    min_fraction: float
    notes: list = field(default_factory=list)

    def summary(self) -> str:
        rel = self.singular_values / np.maximum(self.singular_values[..., :1], 1e-300)
        med = np.median(rel.reshape(-1, self.block), 0)
        lines = [f"blocks {self.block} x {self.block}, {len(self.pairs)} pairs, {self.ranks.shape[1]} points; "
                 f"threshold: {self.threshold}",
                 "share of samples with rank >= j: " + ", ".join(f"j={j + 1}: {v:.3f}" for j, v in enumerate(self.fraction)),
                 "median sigma_j / sigma_1: " + ", ".join(f"{v:.2e}" for v in med),
                 f"width = {self.width}" + (" (LOWER BOUND: the blocks cannot show more)" if self.saturated else "")
                 + f"; largest rank at any sample = {self.max_rank}"]
        return "\n".join(lines + [f"  ! {n}" for n in self.notes])


def _pairs(n: int, k: int, max_pairs: int, rng) -> list:
    """Unordered pairs of disjoint k-subsets of range(n): all of them, or a random sample of max_pairs."""
    total = math.comb(n, k) * math.comb(n - k, k) // 2
    if total <= max_pairs:
        out = []
        for A in itertools.combinations(range(n), k):
            rest = [p for p in range(n) if p not in A]
            out += [(A, B) for B in itertools.combinations(rest, k) if A < B]
        return out
    seen = set()
    while len(seen) < max_pairs:
        perm = rng.permutation(n)
        A, B = tuple(sorted(perm[:k].tolist())), tuple(sorted(perm[k:2 * k].tolist()))
        seen.add((min(A, B), max(A, B)))
    return sorted(seen)


def detect_width(fn, X, *, block: int | None = None, rtol: float = 1e-8, noise: float | None = None,
                 n_points: int = 40, max_pairs: int = 60, min_fraction: float = 0.5, seed: int = 0) -> WidthReport:
    """Number of hidden nodes needed to write fn as a two-layer KAN, from the rank of mixed second derivatives.

    For F = sum_q Phi_q(sum_p phi_qp(x_p)) and disjoint sets of inputs A, B the block H_AB = (d_a d_b F) equals
    U_A^T diag(Phi_q''(z_q)) U_B, of rank at most m (width theorem, module docstring). The function is evaluated
    on blocks with |A| = |B| = ``block`` (default n // 2) at ``n_points`` rows of X.

    fn: a KAN or any differentiable torch function (N, n) -> (N,). Derivatives are exact for that function.
    Threshold on the singular values of each block:
      noise=None  : sigma_j > rtol * sigma_1 (relative; for functions known exactly);
      noise=e     : sigma_j > 2 e, e = error of one entry of the Hessian in the units of F / x^2 (the rule used with
                    ensembles of trained networks in the reference studies; e must come from the user).
    width = largest j reached by at least ``min_fraction`` of the (pair, point) samples. The theorem speaks of the
    largest rank at any point (``max_rank``); the fraction is the numerical safeguard, and both are reported.

    Reading the result:
      - width == block ("saturated"): the function needs at least that many nodes; take more inputs per block if
        n allows, otherwise the width is not decided;
      - on a trained network the derivatives are those of the network. A wide network trained on a function of
        width m has blocks of full numerical rank at rtol = 1e-8; what it says about m depends on ``noise``;
      - nodes with a small share of the signal give small singular values and are missed first.

    Measured limits on ensembles of 3 wide networks, noise = standard error of the mean Hessian entry (evidence):
    with values only no second node was found in 4 of 4 two-node laws (Hessian errors of 30 % to 340 %); with
    gradient data it was found when sigma_2 / sigma_1 of the exact law was above about 1e-2 (2 of 4). No node was
    added in error. At rtol = 1e-8 all 30 trained wide networks were saturated."""
    n = X.shape[1]
    k = n // 2 if block is None else int(block)
    if k < 1 or 2 * k > n:
        raise ValueError(f"block must satisfy 1 <= block <= n // 2 = {n // 2}")
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(X), size=min(n_points, len(X)), replace=False))
    H = mixed_hessian(fn, X[torch.as_tensor(idx)])
    pairs = _pairs(n, k, max_pairs, rng)
    S = torch.stack([torch.linalg.svdvals(H[:, list(A)][:, :, list(B)]) for A, B in pairs]).numpy()   # (pairs, pts, k)
    if noise is None:
        ranks = (S > rtol * np.maximum(S[..., :1], 1e-300)).sum(-1) * (S[..., 0] > 0)
        thr = f"sigma_j > {rtol:g} sigma_1"
    else:
        ranks = (S > 2.0 * noise).sum(-1)
        thr = f"sigma_j > 2 x {noise:g}"
    frac = np.array([(ranks >= j).mean() for j in range(1, k + 1)])
    ok = np.nonzero(frac >= min_fraction)[0]
    width = int(ok[-1] + 1) if len(ok) else 0
    notes = []
    if width == k:
        notes.append(f"saturated: blocks of size {k} cannot show a rank above {k}" +
                     ("" if 2 * (k + 1) <= n else f"; with n = {n} inputs no larger block exists"))
    if int(ranks.max()) > width:
        notes.append(f"rank {int(ranks.max())} is reached on fewer than {100 * min_fraction:.0f} % of the samples: "
                     "possible weak node, or numerical noise at this threshold")
    if isinstance(fn, KAN) and fn.depth == 2:
        with torch.no_grad():
            if float(fn.layers[1].clamped_fraction(fn.layers[0](X)).max()) > 0:
                notes.append("some hidden inputs are clamped: second derivatives vanish there")
    return WidthReport(width, width == k, k, pairs, S, ranks, frac, int(ranks.max()), thr, min_fraction, notes)


# ----------------------------------------------------------------------------------------------- 4. distillation

@dataclass
class DistillReport:
    """Result of ``distill``: one entry per restart, all reported; ``best`` is chosen on the validation rows."""
    m: int
    seeds: list
    value_error: list              # per restart: RMSE of values on the validation rows / std of the teacher
    gradient_error: list           # per restart: RMSE of gradients / RMS of the teacher gradient
    best: int                      # index of the returned student
    regime: UniquenessRegime
    notes: list = field(default_factory=list)
    students: list = field(default_factory=list, repr=False)   # every restart, in the order of ``seeds``

    def summary(self) -> str:
        rows = [f"  seed {s}: value error {v:.3e}, gradient error {g:.3e}" + ("   <- returned" if i == self.best else "")
                for i, (s, v, g) in enumerate(zip(self.seeds, self.value_error, self.gradient_error))]
        return "\n".join([f"distilled to width {self.m} ({self.regime.regime})"] + rows + [f"  ! {n}" for n in self.notes])


def _gradient(fn, X):
    x = X.detach().clone().requires_grad_(True)
    y = fn(x)
    y = y[:, 0] if y.ndim == 2 else y
    (g,) = torch.autograd.grad(y.sum(), x)
    return y.detach(), g.detach()


def distill(teacher, m: int, X, *, seeds=(0, 1, 2), steps: int = 3000, lr: float = 1e-2, sobolev="auto",
            val_fraction: float = 0.2, basis: str = "legendre", K: int = 8, domain=None, support=None,
            **fit_kwargs):
    """Re-represent the function of ``teacher`` as a KAN [n, m, 1] trained on its values and its gradients.

    This is the pruning route supported by the theory: the width m comes from ``detect_width`` and, for n >= 2m
    under (H2), (H3), the width-m representation is unique up to gauge, so restarts that fit equally well must
    agree after ``canonicalize`` (compare them with ``basins``). Nodes of the teacher are not reused.

    teacher: a KAN or a differentiable torch function (N, n) -> (N,). Its values and exact gradients on X are the
    targets (Sobolev loss, see ``fit``). The last ``val_fraction`` of the rows is held out to choose the restart.
    domain: input box (lo, hi) of the students; default: the range of X. Returns (student, DistillReport).
    The targets are standardised for training and the output layer is rescaled afterwards (exact).

    The errors measure how well the student reproduces the teacher on X, not how well either describes the data
    the teacher was trained on. A small error at width m does not prove that the function has width m."""
    n = X.shape[1]
    y, dy = _gradient(teacher, X)
    n_val = max(1, int(round(val_fraction * len(X))))
    tr, va = slice(0, len(X) - n_val), slice(len(X) - n_val, len(X))
    if domain is None:                                          # the data range, widened by 1e-6 of its width so that
        lo, hi = X.min(0).values, X.max(0).values               # round-off at the extreme rows is not counted as clamping
        pad = 1e-6 * (hi - lo).clamp_min(1e-300)
        domain = (lo - pad, hi + pad)
    sd, gr = float(y[va].std()), float(dy[va].pow(2).mean().sqrt())
    mu, sc = float(y[tr].mean()), max(float(y[tr].std()), 1e-300)        # students are trained on (y - mu) / sc
    students, ev, eg = [], [], []
    for s in seeds:
        st = KAN([n, m, 1], basis=basis, K=K, seed=int(s), domain=domain)
        fit(st, X[tr], (y[tr] - mu) / sc, steps=steps, lr=lr, dy=dy[tr] / sc, sobolev=sobolev,
            val=(X[va], (y[va] - mu) / sc), support=support, **fit_kwargs)
        with torch.no_grad():                                            # undo the standardisation exactly
            st.layers[-1].coef.mul_(sc)
            st.layers[-1].bias.mul_(sc).add_(mu)
        yv, gv = _gradient(st, X[va])
        ev.append(float((yv - y[va]).pow(2).mean().sqrt()) / max(sd, 1e-300))
        eg.append(float((gv - dy[va]).pow(2).mean().sqrt()) / max(gr, 1e-300))
        students.append(st)
    best = int(np.argmin(ev))
    reg = uniqueness_regime([n, m, 1])
    notes = []
    if not reg.unique:
        notes.append("the width-m representation is not guaranteed unique for this (n, m): " + reg.regime)
    if len(ev) > 1 and max(ev) > 10 * min(ev):
        notes.append("restarts differ by more than a factor 10 in error: some did not converge")
    return copy.deepcopy(students[best]), DistillReport(m, [int(s) for s in seeds], ev, eg, best, reg, notes, students)
