"""Alignment of several trained KANs (depth 1 or 2) and an explanation report across refits.

``canonicalize`` fixes one gauge per model. For [d, Q, 1] models it equals a short normalisation (centre the edges, unit-variance
nodes, sign, sort nodes) and its node ORDER is unstable between refits. Comparisons between models should use
``consensus_align``, which solves the residual sign/permutation freedom by linear assignment against a common template."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from .gauge import affine_node, canonicalize, permute_nodes
from .regularise import hidden_clamped_fraction


@torch.no_grad()
def _edges(m, X):
    E0 = m.layers[0].edges(X).permute(1, 2, 0).cpu().numpy()                        # (Q, d, n)
    if m.depth == 1:
        return E0
    H = m.layers[0](X)
    return E0, m.layers[1].edges(H).permute(2, 1, 0).cpu().numpy()                  # psi: (Q, n_out, n)


def _dist2(A, B, sign):
    """Pairwise squared distance between nodes of A and sign-flipped nodes of B, averaged over edges and rows."""
    return ((A[0][:, None] - sign * B[0][None]) ** 2).mean((2, 3)) + ((A[1][:, None] - B[1][None]) ** 2).mean((2, 3))


def _match(T, E):
    cp, cm = _dist2(T, E, 1.0), _dist2(T, E, -1.0)
    r, c = linear_sum_assignment(np.minimum(cp, cm))
    c = c[np.argsort(r)]
    return c, np.where(cp[np.arange(len(c)), c] <= cm[np.arange(len(c)), c], 1.0, -1.0)


def _apply(E, p, s):
    return s[:, None, None] * E[0][p], E[1][p]


def edge_distance(A, B):
    """Root mean squared difference of two edge sets (same node order)."""
    if not isinstance(A, tuple):
        return float(np.sqrt(((A - B) ** 2).mean()))
    return float(np.sqrt(((A[0] - B[0]) ** 2).mean() + ((A[1] - B[1]) ** 2).mean()))


@torch.no_grad()
def consensus_align(models, X, max_iter: int = 20):
    """Aligned canonical copies of ``models``. Returns (models, edge sets, iterations, converged). The functions are unchanged."""
    canon = [canonicalize(m, X)[0] for m in models]
    Es = [_edges(m, X) for m in canon]
    if canon[0].depth == 1:
        return canon, Es, 0, True
    if canon[0].depth != 2:
        raise NotImplementedError("depth 1 and 2 only")
    n = len(Es)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i):
            p, s = _match(Es[i], Es[j])
            D[i, j] = D[j, i] = edge_distance(Es[i], _apply(Es[j], p, s))
    T, prev, ok = Es[int(D.sum(1).argmin())], None, False
    for it in range(1, max_iter + 1):
        g = [_match(T, E) for E in Es]
        key = [(tuple(p), tuple(s)) for p, s in g]
        al = [_apply(E, p, s) for E, (p, s) in zip(Es, g)]
        if key == prev:
            ok = True
            break
        T, prev = tuple(np.mean([a[k] for a in al], 0) for k in (0, 1)), key
    for m, (p, s) in zip(canon, g):
        permute_nodes(m, 0, torch.as_tensor(np.asarray(p)))
        for j, v in enumerate(s):
            if v < 0:
                affine_node(m, 0, j, -1.0, 0.0)
    return canon, al, it, ok


@dataclass
class ExplanationReport:
    """How far an edge plot can be trusted, from refits of the same architecture (different data resamples and/or seeds)."""
    n_models: int
    excess: int | None               # generic non-gauge fibre dimension; None = not covered by the certificate
    d_raw: float                     # median pairwise distance of raw (centred) edges
    d_canonical: float
    d_aligned: float
    delta_f: float                   # median pairwise r.m.s. difference of the functions
    edge_mean: np.ndarray = field(repr=False)   # (Q, d, n): aligned first-layer edges, mean over models
    edge_lo: np.ndarray = field(repr=False)     # 5 % and 95 % over models; pointwise and optimistic
    edge_hi: np.ndarray = field(repr=False)
    edge_snr: np.ndarray             # (Q, d): variance of the mean edge over rows / mean variance over models.
                                     # REPETITION across the given refits, NOT evidence that an edge is real
    clamped: float                   # largest fraction of hidden inputs outside their domain
    converged: bool

    def warnings(self):
        w = []
        if self.excess:
            w.append(f"excess {self.excess}: one function has a continuum of edge plots that are NOT related by gauge; do not read single edges")
        if self.excess is None:
            w.append("no identifiability certificate for this architecture or basis")
        if self.clamped > 0.01:
            w.append(f"{100 * self.clamped:.1f} % of hidden inputs are clamped (constant extrapolation); refit with refresh_until=0.85")
        if not self.converged:
            w.append("consensus alignment did not converge")
        k = int((self.edge_snr < 1).sum())
        if k:
            w.append(f"{k} of {self.edge_snr.size} first-layer edges vary more between refits than along the input (edge_snr < 1)")
        w.append("edge_snr measures repetition across these refits, not relevance: an edge of an absent input can repeat "
                 "(shared rows, shared initialisation). Use refit_study for a reference against shuffled inputs")
        return w

    def summary(self):
        gauge = 1 - self.d_aligned / self.d_raw if self.d_raw > 0 else float("nan")
        head = (f"{self.n_models} refits: edge distance raw {self.d_raw:.3g}, canonical {self.d_canonical:.3g}, aligned "
                f"{self.d_aligned:.3g} ({100 * gauge:.0f} % of the raw distance is removed by gauge and alignment); function distance {self.delta_f:.3g}")
        return "\n".join([head] + ["! " + x for x in self.warnings()])


@torch.no_grad()
def explanation_report(models, X, certificate=None) -> ExplanationReport:
    """certificate: result of ``architecture_certificate`` for these widths, or None. Pairwise medians over all pairs."""
    raw = []
    for m in models:
        E = _edges(m, X)
        raw.append(tuple(e - e.mean(-1, keepdims=True) for e in E) if isinstance(E, tuple) else E - E.mean(-1, keepdims=True))
    can = [_edges(canonicalize(m, X)[0], X) for m in models]
    _, al, _, ok = consensus_align(models, X)
    F = [m(X).cpu().numpy() for m in models]
    iu = [(i, j) for i in range(len(models)) for j in range(i)]
    med = lambda S: float(np.median([edge_distance(S[i], S[j]) for i, j in iu]))
    A = np.stack([a[0] if isinstance(a, tuple) else a for a in al])
    snr = A.mean(0).var(-1) / np.maximum(A.var(0, ddof=1).mean(-1), 1e-300)
    return ExplanationReport(
        n_models=len(models), excess=None if certificate is None else int(certificate.excess),
        d_raw=med(raw), d_canonical=med(can), d_aligned=med(al),
        delta_f=float(np.median([np.sqrt(((F[i] - F[j]) ** 2).mean()) for i, j in iu])),
        edge_mean=A.mean(0), edge_lo=np.percentile(A, 5, axis=0), edge_hi=np.percentile(A, 95, axis=0), edge_snr=snr,
        clamped=max(hidden_clamped_fraction(m, X) for m in models), converged=ok)


@dataclass
class RefitStudy:
    """Input relevance against a null made of shuffled copies of the inputs ("shadow" inputs, as in Boruta).

    Every refit uses a new initialisation, newly shuffled shadows and a new (block) bootstrap resample of the rows of
    [inputs, shadows, target] together, so that a duplicated row carries its shadow with it and an absent input stays
    exchangeable with the shadows. The score of an input is the function-level ``input_scores``. The method is
    model-agnostic (it does not use the gauge structure). ``above_null[i]`` is the fraction of refits in which input i scores above EVERY shadow.
    For an input unrelated to the target and to the other inputs this fraction is about 1 / (d + 1).
    Limits: a shadow is independent of the other inputs, a real absent input may be correlated with relevant ones and
    can then score above the shadows; the 0.9 and 0.5 cut-offs of ``labels`` are conventions; relevance of an input,
    not of a single edge.
    With ``conditional=True`` each input is compared with ITS OWN shadow only (the shadow of an input correlated with a
    relevant one is itself informative, so the maximum over all shadows is the wrong reference); the chance level of
    ``above_null`` is then 1/2 per refit, and only "above null" (>= 0.9) is a meaningful label."""
    score: np.ndarray                # (refits, d)
    shadow_max: np.ndarray           # (refits,)
    above_null: np.ndarray           # (d,)
    models: list = field(repr=False)
    shadow: np.ndarray = field(default=None, repr=False)   # (refits, d): score of the shadow of each input
    conditional: bool = False

    def labels(self, hi: float = 0.9, lo: float = 0.5):
        return ["above null" if a >= hi else "at null" if a < lo else "unclear" for a in self.above_null]

    def summary(self):
        return "\n".join(f"input {i}: above shuffled inputs in {100 * a:.0f} % of {len(self.score)} refits -> {l}"
                         for i, (a, l) in enumerate(zip(self.above_null, self.labels())))


@torch.no_grad()
def input_scores(model, X, seed: int = 0):
    """Function-level size of the contribution of every input: sqrt(E[(f(x) - f(x with x_i shuffled))^2] / 2), summed
    over outputs. It depends only on f (any depth, any basis), so it cannot be inflated by edges that cancel between
    hidden nodes, which an edge-level score can be (found in the branch trial: shuffled inputs got the largest scores)."""
    rng = np.random.default_rng(seed)
    F, out = model(X), []
    for i in range(X.shape[1]):
        Z = X.clone()
        Z[:, i] = X[torch.as_tensor(rng.permutation(len(X))), i]
        out.append(float((((model(Z) - F) ** 2).sum(1).mean() / 2).sqrt()))
    return np.array(out)


def _shadow(X, k, rng, conditional):
    p = torch.as_tensor(rng.permutation(len(X)))
    if not conditional:
        return X[p, k]
    A = torch.cat([torch.ones(len(X), 1, dtype=X.dtype), X[:, [i for i in range(X.shape[1]) if i != k]]], 1)
    fit_k = (A @ torch.linalg.lstsq(A, X[:, k:k + 1]).solution)[:, 0]
    return fit_k + (X[:, k] - fit_k)[p]


def refit_study(widths, X, y, *, n_refits: int = 10, block: int | None = None, K: int = 6, seed: int = 0,
                conditional: bool = False, **fit_kwargs) -> RefitStudy:
    """Refit ``n_refits`` models of widths [d, ...] on [inputs, shuffled inputs] and compare each input with the shadows.
    block: block length in rows for the block bootstrap of time-ordered data (None: ordinary bootstrap).
    conditional: for correlated inputs. The shadow of input k is its least-squares prediction from the other inputs
    plus its shuffled residual, so the shadow keeps the LINEAR dependence on the other inputs (not higher-order)."""
    from .model import KAN, fit
    from .resample import block_bootstrap, block_ids
    X = torch.as_tensor(X)
    y = torch.as_tensor(y)
    n, d = X.shape
    rng = np.random.default_rng(seed)
    fit_kwargs.setdefault("refresh_until", 0.85)
    sc, sh, ms = [], [], []
    for r in range(n_refits):
        S = torch.stack([_shadow(X, k, rng, conditional) for k in range(d)], 1)
        i = torch.as_tensor(block_bootstrap(block_ids(n, block), rng) if block else rng.integers(0, n, n))
        Z = torch.cat([X, S], 1)[i]
        lo, hi = Z.min(0).values, Z.max(0).values
        m = KAN([2 * d] + list(widths[1:]), K=K, seed=seed + r, domain=(lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo)))
        fit(m, Z, y[i], **fit_kwargs)
        s = input_scores(m, Z, seed + r)
        sc.append(s[:d]); sh.append(s[d:]); ms.append(m)
    sc, sh = np.array(sc), np.array(sh)
    above = (sc > sh).mean(0) if conditional else (sc > sh.max(1)[:, None]).mean(0)
    return RefitStudy(sc, sh.max(1), above, ms, sh, conditional)
