"""Exact gauge transformations of a KAN and the canonical gauge.

G_0 acts on a KAN without changing the function it computes (exact for every basis,
everywhere, including the clamped region, because node maps are absorbed into the
downstream domain maps):
  (i)   constant redistribution   phi_ji -> phi_ji + c_ji,  b_j -> b_j - sum_i c_ji
  (ii)  hidden-node affine maps   x_j -> alpha x_j + beta
  (iii) permutations of hidden nodes.
Whether G_0 is the full symmetry group, and when, is studied in docs/theory/.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import torch

from .model import KAN


@torch.no_grad()
def shift_constants(model: KAN, l: int, c: torch.Tensor):
    """phi_ji^(l) += c_ji and b_j^(l) -= sum_i c_ji (c of shape (d_out, d_in))."""
    L = model.layers[l]
    u = L.basis.constant_coeffs(L.coef.dtype, L.coef.device)
    c = c * L.mask.to(c.dtype)                                 # edges removed by prune stay exactly zero
    L.coef += c[..., None] * u
    L.bias -= c.sum(-1)


@torch.no_grad()
def affine_node(model: KAN, l: int, j: int, alpha: float, beta: float):
    """x_j^(l+1) -> alpha x_j + beta for a hidden node (output j of layer l, l < depth-1)."""
    if l >= model.depth - 1:
        raise ValueError("output nodes are not gauge degrees of freedom")
    if alpha == 0:
        raise ValueError("alpha must be non-zero")
    L, N = model.layers[l], model.layers[l + 1]
    L.coef[j] *= alpha
    L.bias[j] = alpha * L.bias[j] + beta
    a, b = N.a[j].clone(), N.b[j].clone()
    N.a[j] = a / alpha
    N.b[j] = b - a * beta / alpha


@torch.no_grad()
def permute_nodes(model: KAN, l: int, perm):
    """Reorder the hidden nodes produced by layer l: new node k = old node perm[k]."""
    if l >= model.depth - 1:
        raise ValueError("output nodes are not gauge degrees of freedom")
    perm = torch.as_tensor(perm, dtype=torch.long)
    L, N = model.layers[l], model.layers[l + 1]
    L.coef.copy_(L.coef[perm])
    L.bias.copy_(L.bias[perm])
    N.coef.copy_(N.coef[:, perm])
    L.mask.copy_(L.mask[perm])
    N.mask.copy_(N.mask[:, perm])
    N.a.copy_(N.a[perm])
    N.b.copy_(N.b[perm])


@torch.no_grad()
def random_gauge(model: KAN, generator: torch.Generator | None = None) -> KAN:
    """Return a copy transformed by a random element of G_0 (for tests)."""
    m = copy.deepcopy(model)
    g = generator
    dt = m.layers[0].coef.dtype
    for l, L in enumerate(m.layers):
        shift_constants(m, l, torch.randn(L.d_out, L.d_in, generator=g, dtype=dt))
        if l < m.depth - 1:
            for j in range(L.d_out):
                s = 1.0 if torch.rand(1, generator=g) < 0.5 else -1.0
                alpha = s * float(torch.exp(torch.empty(1, dtype=dt).uniform_(-0.7, 0.7, generator=g)))
                affine_node(m, l, j, alpha, float(torch.randn(1, generator=g, dtype=dt)))
            permute_nodes(m, l, torch.randperm(L.d_out, generator=g))
    return m


@dataclass
class CanonicalReport:
    """Diagnostics of ``canonicalize``. Flags list (layer, node) with layer = index of the layer
    that produces the hidden node. ``node_margins`` holds the gauge-invariant margins per hidden
    node; ``margins`` their minima. Small margins mean the canonical representative is close to a
    discontinuity (sign flip or reordering), which breaks seed-to-seed comparison."""
    dead_nodes: list = field(default_factory=list)        # Var(x_j) ~ 0: not rescaled
    sign_fallback: list = field(default_factory=list)     # |Corr(x_j, f)| < tol: later criterion used
    sign_undetermined: list = field(default_factory=list)  # every criterion ~ 0
    order_ties: list = field(default_factory=list)        # (layer, node_a, node_b): importance tie
    node_margins: list = field(default_factory=list)      # dicts, one per hidden node
    margins: dict = field(default_factory=dict)

    @property
    def clean(self):
        return not (self.dead_nodes or self.sign_fallback or self.sign_undetermined or self.order_ties)

    def summary(self) -> str:
        m = self.margins
        if not m:
            return "no hidden nodes"
        return (f"min |Corr(x_j,f)|={m['min_abs_corr']:.3g}  min sign statistic={m['min_sign_stat']:.3g}  "
                f"min order gap={m['min_order_gap']:.3g}  min importance={m['min_importance']:.3g}  "
                f"min Var ratio={m['min_var_ratio']:.3g}  clean={self.clean}")


_SIGN_CRITERIA = ("corr", "skew", "upstream", "coef", "none")


@torch.no_grad()
def canonicalize(model: KAN, X, *, corr_tol: float = 1e-3, var_tol: float = 1e-12,
                 tie_rtol: float = 1e-3, output: int | None = None):
    """Return (canonical copy, report). Canonical gauge on the data X (Theorem 10 of the note):
    - every edge has zero mean on the data, constants sit in node biases;
    - every hidden node has zero mean and unit variance;
    - sign of each hidden node, first criterion with |statistic| >= corr_tol:
        1. Corr(x_j, f), f = ``output`` or, if None, the output with largest |Corr| (lowest index on ties);
        2. third central moment of x_j;
        3. Corr(x_j, x_i*) with i* the (already canonical) upstream node of largest |share s_ji|;
        4. sign of the first non-negligible incoming coefficient (after centring);
    - hidden nodes ordered by decreasing importance sigma_j = sum_k Var(phi_kj(x_j)) / Var(x_k).
    Every criterion is G_0-invariant up to the node's own sign, so the result is a section of the
    gauge action (it fixes the gauge, not the fibre: see local_identifiability). The function is
    unchanged up to rounding. Margins (gauge-invariant) are returned in the report.
    """
    m = copy.deepcopy(model)
    rep = CanonicalReport()
    F = m(X)
    Fc = F - F.mean(0)
    Fsd = Fc.std(0, unbiased=False).clamp_min(1e-300)
    for l in range(m.depth):
        h = m.activations(X)[l]
        L = m.layers[l]
        shift_constants(m, l, -L.edges(h).mean(0))
        if l == m.depth - 1:
            break
        Ein = L.edges(h)                                         # centred edges (n, d_out, d_in)
        x = Ein.sum(-1) + L.bias
        mu, sd = x.mean(0), x.std(0, unbiased=False)
        vin = Ein.var(0, unbiased=False).sum(-1).clamp_min(1e-300)
        hc = h - h.mean(0)
        hsd = hc.std(0, unbiased=False).clamp_min(1e-300)
        margins_l = []
        for j in range(L.d_out):
            nm = {"layer": l, "node": j, "var_ratio": float(sd[j] ** 2 / vin[j])}
            if sd[j] ** 2 < var_tol:
                rep.dead_nodes.append((l, j))
                nm.update(abs_corr=0.0, criterion="dead", sign_stat=0.0)
                margins_l.append(nm)
                continue
            z = (x[:, j] - mu[j]) / sd[j]
            corrs = (z[:, None] * Fc).mean(0) / Fsd
            o = int(torch.argmax(corrs.abs())) if output is None else output
            stats = [float(corrs[o]), float((z ** 3).mean())]
            xc = Ein[:, j, :] - Ein[:, j, :].mean(0)
            share = (xc * (z * sd[j])[:, None]).mean(0) / sd[j] ** 2
            istar = int(torch.argmax(share.abs()))
            stats.append(float((z * hc[:, istar]).mean() / hsd[istar]))
            c = L.coef[j].reshape(-1)
            big = torch.nonzero(c.abs() > 1e-8 * c.abs().max().clamp_min(1e-300))
            stats.append(float(c[big[0, 0]]) if big.numel() else 0.0)
            k = next((q for q, v in enumerate(stats) if abs(v) >= corr_tol), 4)
            if k >= 1:
                rep.sign_fallback.append((l, j))
            if k == 4:
                rep.sign_undetermined.append((l, j))
            sign = 1.0 if (k == 4 or stats[k] > 0) else -1.0
            nm.update(abs_corr=abs(stats[0]), criterion=_SIGN_CRITERIA[k],
                      sign_stat=abs(stats[k]) if k < 4 else 0.0, output=o)
            margins_l.append(nm)
            affine_node(m, l, j, sign / float(sd[j]), -sign * float(mu[j]) / float(sd[j]))
        x = L(h)
        N = m.layers[l + 1]
        E = N.edges(x)
        y = E.sum(-1)
        imp = (E.var(0, unbiased=False) / y.var(0, unbiased=False).clamp_min(1e-300)[:, None]).sum(0)
        perm = torch.argsort(imp, descending=True)
        s = imp[perm]
        for nm in margins_l:
            nm["importance"] = float(imp[nm["node"]])
            nm["order_gap"] = float("inf")
        for k in range(len(s) - 1):
            gap = abs(float(s[k] - s[k + 1])) / max(float(s[k]), 1e-300)
            for q in (int(perm[k]), int(perm[k + 1])):
                margins_l[q]["order_gap"] = min(margins_l[q]["order_gap"], gap)
            if gap <= tie_rtol:
                rep.order_ties.append((l, int(perm[k]), int(perm[k + 1])))
        # report nodes under their canonical position
        for pos, q in enumerate(perm.tolist()):
            margins_l[q]["node"] = pos
        rep.node_margins += sorted(margins_l, key=lambda d: d["node"])
        permute_nodes(m, l, perm)
    if rep.node_margins:
        nms = rep.node_margins
        rep.margins = {"min_abs_corr": min(d["abs_corr"] for d in nms),
                       "min_sign_stat": min(d["sign_stat"] for d in nms),
                       "min_order_gap": min(d["order_gap"] for d in nms),
                       "min_importance": min(d.get("importance", 0.0) for d in nms),
                       "min_var_ratio": min(d["var_ratio"] for d in nms)}
    return m, rep
