"""Exact architecture certificate: generic Jacobian excess of a polynomial KAN, computed mod p.

Proposition 3 of docs/theory/gauge-identifiability.md: at an integer parameter point and
integer sample points, the rank r_p of the Jacobian over F_p is a lower bound on the generic real
rank r_gen (a minor that is non-zero mod p is a non-zero integer). With r_gen <= P - dim G_0
(Proposition 1) this gives a rigorous upper bound on the generic excess,

    e_gen <= P - dim G_0 - r_p,

with equality certified whenever the bound is matched by a proved lower bound. Lower bounds used:
  - Theorem 5 (K = 3): every hidden layer of width n feeding a width-1 layer adds n(n-1)/2;
  - K = 2: the network is affine, rank <= (n_0 + 1) n_L;
  - counting: rank <= n_L * C(n_0 + D, D), D = (K-1)^L (polynomial degree bound; usually loose).
The monomial basis is used instead of Legendre/Chebyshev and domain maps are dropped: both are
invertible linear changes of the edge coefficients, which leave the rank unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from math import comb

import numpy as np

PRIME = 2**31 - 1          # p^2 < 2^62: products of two residues fit in int64


@dataclass(frozen=True)
class ArchitectureCertificate:
    widths: tuple
    K: int
    P: int
    gauge_dim: int
    rank_modp: int
    excess_upper: int       # rigorous: e_gen <= excess_upper
    excess_lower: int       # rigorous: e_gen >= excess_lower
    notes: tuple = field(default_factory=tuple)

    @property
    def exact(self) -> bool:
        return self.excess_upper == self.excess_lower

    @property
    def excess(self) -> int:
        """Generic excess. Exact when ``exact``; otherwise the mod-p value (upper bound, equal to
        e_gen unless the random point is exceptional, probability ~ (#minors) / p)."""
        return self.excess_upper

    def summary(self) -> str:
        tag = "certified" if self.exact else f"in [{self.excess_lower}, {self.excess_upper}]"
        s = f"widths={list(self.widths)} K={self.K}: P={self.P}, dim G0={self.gauge_dim}, " \
            f"rank mod p={self.rank_modp}, generic excess={self.excess_upper} ({tag})"
        return s + "".join(f"\n  - {n}" for n in self.notes)


def _gauge_dim(widths) -> int:
    E = sum(a * b for a, b in zip(widths[:-1], widths[1:]))
    return E + 2 * sum(widths[1:-1])


def _n_params(widths, K) -> int:
    return sum(b * a * K + b for a, b in zip(widths[:-1], widths[1:]))


def _modp_jacobian(widths, K, p, rng, n_samples):
    """Jacobian of all outputs at n_samples points w.r.t. all (coef, bias), entries in [0, p)."""
    L = len(widths) - 1
    coef = [rng.integers(1, p, size=(b, a, K), dtype=np.int64) for a, b in zip(widths[:-1], widths[1:])]
    bias = [rng.integers(1, p, size=b, dtype=np.int64) for b in widths[1:]]
    x = rng.integers(1, p, size=(n_samples, widths[0]), dtype=np.int64)
    pows = []                                              # pows[l]: (N, d_in, K), x^k mod p
    for l in range(L):
        pw = np.ones(x.shape + (K,), dtype=np.int64)
        for k in range(1, K):
            pw[..., k] = (pw[..., k - 1] * x) % p
        pows.append(pw)
        out = np.broadcast_to(bias[l], (n_samples, len(bias[l]))).copy()
        for i in range(x.shape[1]):
            for k in range(K):
                out = (out + (pw[:, i, k][:, None] * coef[l][None, :, i, k]) % p) % p
        x = out
    rows = []
    for o in range(widths[-1]):
        g = np.zeros((n_samples, widths[-1]), dtype=np.int64)
        g[:, o] = 1
        blocks = [None] * L
        for l in reversed(range(L)):
            pw = pows[l]
            d_out, d_in = coef[l].shape[:2]
            dc = (g[:, :, None, None] * pw[:, None, :, :]) % p                # (N, d_out, d_in, K)
            blocks[l] = np.concatenate([dc.reshape(n_samples, -1), g], 1)
            if l == 0:
                break
            gn = np.zeros((n_samples, d_in), dtype=np.int64)
            for i in range(d_in):
                dpsi = np.zeros((n_samples, d_out), dtype=np.int64)          # psi'_ji(x_i)
                for k in range(1, K):
                    term = (pw[:, i, k - 1][:, None] * ((k * coef[l][None, :, i, k]) % p)) % p
                    dpsi = (dpsi + term) % p
                for j in range(d_out):
                    gn[:, i] = (gn[:, i] + (g[:, j] * dpsi[:, j]) % p) % p
            g = gn
        rows.append(np.concatenate(blocks, 1))
    return np.concatenate(rows, 0)


def rank_mod_p(A: np.ndarray, p: int = PRIME) -> int:
    """Rank of an integer matrix over F_p (Gaussian elimination, int64, p < 2^31)."""
    A = np.array(A, dtype=np.int64) % p
    m, n = A.shape
    r = 0
    for c in range(n):
        nz = np.nonzero(A[r:, c])[0]
        if nz.size == 0:
            continue
        i = r + int(nz[0])
        if i != r:
            A[[r, i]] = A[[i, r]]
        A[r] = (A[r] * pow(int(A[r, c]), p - 2, p)) % p
        f = A[:, c].copy()
        f[r] = 0
        A = (A - (f[:, None] * A[r][None, :]) % p) % p
        r += 1
        if r == m:
            break
    return r


def _lower_bounds(widths, K, P, G):
    notes, lows = [], [0]
    if K == 3:
        t5 = sum(widths[m] * (widths[m] - 1) // 2 for m in range(1, len(widths) - 1) if widths[m + 1] == 1)
        if t5:
            lows.append(t5)
            notes.append(f"Theorem 5 (K=3, hidden layer into a width-1 layer): O(p,q) mixing, excess >= {t5}")
    if K == 2:
        lows.append(P - G - (widths[0] + 1) * widths[-1])
        notes.append("K=2: affine network, rank <= (n_0 + 1) n_L")
    D = (K - 1) ** (len(widths) - 1)
    cnt = P - G - widths[-1] * comb(widths[0] + D, D)
    if cnt > 0:
        lows.append(cnt)
        notes.append(f"counting bound: P - dim G0 exceeds the polynomial-degree bound by {cnt}")
    return max(lows), notes


@lru_cache(maxsize=256)
def _certificate(widths: tuple, K: int, p: int, seed: int, trials: int) -> ArchitectureCertificate:
    P, G = _n_params(widths, K), _gauge_dim(widths)
    r = 0
    for t in range(trials):
        rng = np.random.default_rng(seed + t)
        r = max(r, rank_mod_p(_modp_jacobian(widths, K, p, rng, n_samples=P + 40), p))
        if r == P - G:
            break
    if r > P - G:
        raise RuntimeError(f"rank mod p {r} > P - dim G0 = {P - G}: gauge count or Jacobian is wrong")
    low, notes = _lower_bounds(widths, K, P, G)
    up = P - G - r
    if low > up:
        raise RuntimeError(f"lower bound {low} > upper bound {up}: inconsistent certificate")
    if up > low:
        notes.append("excess_upper is the mod-p value: exact with probability ~1, not certified")
    return ArchitectureCertificate(tuple(widths), K, P, G, r, up, low, tuple(notes))


def architecture_certificate(widths, K: int, *, p: int = PRIME, seed: int = 0, trials: int = 2):
    """Generic Jacobian excess of a polynomial KAN with these widths and K basis functions per edge.

    Assumes the kan-lib parametrisation: a bias on every node and the constant in every edge span.
    Exact over F_p; seconds for P ~ 10^2. Returns an ``ArchitectureCertificate``.
    """
    widths = tuple(int(w) for w in widths)
    if len(widths) < 2 or K < 2:
        raise ValueError("need at least one layer and K >= 2")
    return _certificate(widths, int(K), int(p), int(seed), int(trials))
