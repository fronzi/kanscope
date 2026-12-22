"""Numerical local-identifiability diagnostic (rank of the parametrisation map on data).

For polynomial bases the gauge group G_0 acts on the coefficients (c, b) with fixed domain
maps as long as the data stay inside the domains, with dimension
    dim G_0 = sum_l n_{l+1} n_l  (constant redistribution incl. bias)  +  2 * #hidden nodes.
Excess nullity of the Jacobian over dim G_0 signals non-identifiability beyond gauge.
For B-splines with fixed knots the affine gauge is not an exact symmetry in coefficient space.
Two data-dependent effects add null directions (observed numerically, 2026-11-29; theory pending):
  - inactive basis functions (no data in their support) -> trivial null coefficients;
  - a hidden node whose data range contains 0 interior knots keeps the full affine symmetry
    (+2: the downstream splines are single cubics on the data), 1 interior knot keeps scaling
    about that knot (+1), >= 2 knots keep nothing. Interpretation (docs/theory/gauge-identifiability.md, sec. 3 and 7):
  - excess == 0  -> PROVED: the fibre near theta is the G_0-orbit (local identifiability up to gauge).
                    It does NOT imply global identifiability (e.g. T2∘T3 = T3∘T2 gives distinct
                    solutions, both with excess 0). Use explain.stability across seeds for that.
  - excess > 0   -> necessary, not sufficient, for local non-identifiability (critical points). It
                    if it persists on a neighbourhood of constant rank, the fibre has extra dimensions: continuous
                    local non-identifiability beyond the gauge (not necessarily a further symmetry group).
  - excess < 0   -> clamping (data outside a domain) has broken the affine gauge; see max_clamped_fraction.
Known generic defects: K = 3 with a hidden layer feeding a width-1 layer has an extra O(p,q)
mixing of dimension n(n-1)/2 (Theorem 5 of the note); over-parametrised widths have counting
defects. Smooth B-spline fits give near-null singular values that shrink with the grid, so a
fixed rtol can misclassify them as null.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch.func import functional_call, jacfwd, jacrev, jvp

from .certificate import ArchitectureCertificate, architecture_certificate
from .model import KAN


def gauge_dimension(model: KAN) -> int:
    const = sum(L.d_in * L.d_out for L in model.layers)
    hidden = sum(L.d_out for L in model.layers[:-1])
    return const + (2 * hidden if model.polynomial else 0)


def local_rank(model: KAN, X, rtol: float = 1e-9, max_samples: int = 2000):
    """Return dict with P, rank, nullity, expected gauge dimension, excess, singular values,
    the spectral gap at the rank cut, and the clamped fraction of hidden inputs.
    Raw-rank diagnostic kept for compatibility; prefer ``local_identifiability`` (gauge-projected
    spectrum, margin, attribution of the excess, architecture certificate)."""
    X = X[:max_samples]
    params = {k: v.detach() for k, v in model.named_parameters()}
    names = list(params)

    def fn(p):
        return functional_call(model, p, (X,)).reshape(-1)

    J = jacrev(fn)(params)
    J = torch.cat([J[k].reshape(J[k].shape[0], -1) for k in names], 1)
    s = torch.linalg.svdvals(J)
    rank = int((s > rtol * s[0]).sum())
    P = J.shape[1]
    with torch.no_grad():
        acts = model.activations(X)
        clamped = max([float(L.clamped_fraction(h).max()) for L, h in zip(model.layers, acts[:-1])])
    exp = gauge_dimension(model)
    inactive, local_affine = _bspline_data_effects(model, acts) if not model.polynomial else (0, 0)
    gap = float(s[rank - 1] / s[rank]) if rank < len(s) and s[rank] > 0 else float("inf")
    excess = P - rank - exp
    warnings = []
    if model.polynomial and model.layers[0].basis.K == 3:
        m3 = sum(L.d_out * (L.d_out - 1) // 2 for L, N in zip(model.layers[:-1], model.layers[1:]) if N.d_out == 1)
        if m3:
            warnings.append(f"K=3 with width-1 downstream layer: generic O(p,q) mixing, expected excess >= {m3}")
    if clamped > 0:
        warnings.append("data in clamped region: the affine gauge at fixed domain maps is broken, excess may be negative")
    if excess == 0:
        warnings.append("excess 0 proves local identifiability up to gauge only; check seed stability for uniqueness")
    return {"P": P, "rank": rank, "nullity": P - rank, "gauge_dim": exp, "excess": excess,
            "inactive_coeffs": inactive, "local_affine_dims": local_affine,
            "unexplained": excess - inactive - local_affine, "warnings": warnings,
            "singular_values": s.cpu().numpy(), "gap": gap, "max_clamped_fraction": clamped}


@torch.no_grad()
def _bspline_data_effects(model, acts):
    inactive, local = 0, 0
    for l, (L, h) in enumerate(zip(model.layers, acts[:-1])):
        active = L.basis(L.t(h)).abs().amax(0) > 0                  # (d_in, K)
        inactive += int((~active).sum()) * L.d_out
        if l > 0:
            t, kn = L.t(h), L.basis.knots.to(h.dtype)
            for i in range(L.d_in):
                n_in = int(((kn > t[:, i].min()) & (kn < t[:, i].max())).sum())
                local += 2 if n_in == 0 else (1 if n_in == 1 else 0)
    return inactive, local


# ---------------------------------------------------------------------------------------------
# Analytic gauge basis, gauge-projected spectrum and attribution of the excess
# (docs/theory/gauge-identifiability.md, Proposition 1 and sections 7.2, 8)
# ---------------------------------------------------------------------------------------------

def _layout(model: KAN):
    """name -> (offset, shape) in the flat parameter vector (order of named_parameters)."""
    out, off = {}, 0
    for name, p in model.named_parameters():
        out[name] = (off, tuple(p.shape))
        off += p.numel()
    return out, off


def _jacobian_analytic(model: KAN, X):
    """Chain rule through the additive layers: d f_o / d c^(l)_jik = (d f_o / d x^(l+1)_j) B_k(t_i), with the node
    gradients propagated backwards. No graph over rows or parameters: memory is about the size of the result."""
    with torch.no_grad():
        N, n_out = X.shape[0], model.layers[-1].d_out
        hs, h = [], X
        for L in model.layers:
            hs.append(h)
            h = L(h)
        G = torch.eye(n_out, dtype=h.dtype).expand(N, n_out, n_out)           # d f / d x^(L)
        blocks = []
        for l in range(len(model.layers) - 1, -1, -1):
            L = model.layers[l]
            B = L.basis(L.t(hs[l]))                                            # (N, d_in, K)
            JC = torch.einsum("noj,nik->nojik", G, B).reshape(N * n_out, -1)
            blocks.append(torch.cat([JC, G.reshape(N * n_out, -1)], 1))        # order: coef, bias
            if l:
                # phi_ji depends on x_i only: one forward-mode product gives every dphi_ji / dx_i
                dphi = jvp(L.edges, (hs[l],), (torch.ones_like(hs[l]),))[1]    # (N, d_out, d_in)
                G = torch.einsum("noj,nji->noi", G, dphi)
        return torch.cat(blocks[::-1], 1)


def _jacobian(model: KAN, X, mode: str = "analytic"):
    """Jacobian of the stacked outputs (N * n_out rows) with respect to all parameters (P columns).

    "analytic" (default) uses the layered structure; "fwd" and "rev" are the generic automatic-differentiation
    versions, kept as independent references for the tests."""
    if mode == "analytic":
        return _jacobian_analytic(model, X)
    if mode not in ("fwd", "rev"):
        raise ValueError(f"mode must be 'analytic', 'fwd' or 'rev', not {mode!r}")
    params = {k: v.detach() for k, v in model.named_parameters()}

    def fn(p):
        return functional_call(model, p, (X,)).reshape(-1)

    J = (jacfwd if mode == "fwd" else jacrev)(fn)(params)
    return torch.cat([J[k].reshape(J[k].shape[0], -1) for k in params], 1)


def _basis_with_derivative(basis, t):
    """B_k(t) and B_k'(t) for 1-D t: two (M, K) tensors."""
    t = t.detach().clone().requires_grad_(True)
    with torch.enable_grad():
        B = basis(t)
        dB = torch.stack([torch.autograd.grad(B[:, k].sum(), t, retain_graph=True)[0]
                          for k in range(basis.K)], -1)
    return B.detach(), dB


def _affine_tangent_coeffs(N, j, t_fit, ridge=0.0):
    """Coefficient tangents (K, d_out) of the downstream edges psi_kj under x_j -> (1+eps) x_j and
    x_j -> x_j + delta with fixed domain maps:  dpsi = -(t - b_j) psi'(t)  and  -a_j psi'(t).
    Exact (interpolation) for polynomial bases; least squares on t_fit otherwise."""
    B, dB = _basis_with_derivative(N.basis, t_fit)
    C = N.coef[:, j, :].detach().T                                       # (K, d_out)
    dpsi = dB @ C                                                        # (M, d_out)
    tgt = torch.cat([-(t_fit - N.b[j])[:, None] * dpsi, -N.a[j] * dpsi], 1)
    if ridge:
        G = B.T @ B + ridge * B.shape[0] * torch.eye(B.shape[1], dtype=B.dtype)
        sol = torch.linalg.solve(G, B.T @ tgt)
    else:
        sol = torch.linalg.lstsq(B, tgt).solution
    res = torch.linalg.norm(B @ sol - tgt, dim=0) / torch.linalg.norm(tgt, dim=0).clamp_min(1e-300)
    d = C.shape[1]
    return sol[:, :d], sol[:, d:], res


@torch.no_grad()
def gauge_basis(model: KAN, X=None, approximate: bool = False):
    """Analytic tangent vectors of the G_0-orbit in coefficient space (fixed domain maps).

    Returns (V, labels): V is (P, G) in the flat order of ``model.named_parameters()``; labels[c]
    names column c: ('const', l, j, i), ('scale', l, j), ('shift', l, j) for hidden node j produced
    by layer l. Polynomial bases: exact, G = E + 2H, and J V = 0 whenever no data are clamped.
    B-splines: only the exact constant part (G = E). With ``approximate=True`` and data X, the
    affine directions are added as least-squares projections on the data ('scale~', 'shift~');
    they are NOT exact symmetries (Theorem 11 of the note), use them to measure near-gauge.
    """
    lay, P = _layout(model)
    dt = model.layers[0].coef.dtype
    cols, labels = [], []
    acts = model.activations(X) if (approximate and X is not None) else None
    for l, L in enumerate(model.layers):
        oc, _ = lay[f"layers.{l}.coef"]
        ob, _ = lay[f"layers.{l}.bias"]
        u = L.basis.constant_coeffs(dt)
        K = L.basis.K
        for j in range(L.d_out):
            for i in range(L.d_in):
                v = torch.zeros(P, dtype=dt)
                s = oc + (j * L.d_in + i) * K
                v[s:s + K] = u
                v[ob + j] = -1.0
                cols.append(v)
                labels.append(("const", l, j, i))
        if l == model.depth - 1:
            continue
        N = model.layers[l + 1]
        on, _ = lay[f"layers.{l + 1}.coef"]
        exact = bool(N.basis.polynomial)
        if not exact and acts is None:
            continue
        for j in range(L.d_out):
            if exact:
                M = 2 * K
                t_fit = torch.cos(math.pi * (torch.arange(M, dtype=dt) + 0.5) / M)
                sc, sh, _ = _affine_tangent_coeffs(N, j, t_fit)
            else:
                t_fit = N.t(acts[l + 1])[:, j]
                sc, sh, _ = _affine_tangent_coeffs(N, j, t_fit, ridge=1e-10)
            tag = "" if exact else "~"
            for kind, D in (("scale", sc), ("shift", sh)):
                v = torch.zeros(P, dtype=dt)
                if kind == "scale":
                    v[oc + j * L.d_in * K: oc + (j + 1) * L.d_in * K] = L.coef[j].reshape(-1)
                    v[ob + j] = L.bias[j]
                else:
                    v[ob + j] = 1.0
                for k in range(N.d_out):
                    s = on + (k * N.d_in + j) * K
                    v[s:s + K] = D[:, k]
                cols.append(v)
                labels.append((kind + tag, l, j))
    return torch.stack(cols, 1), labels


def _rel_resid(y, B):
    """Relative residual variance of y (M,) after least squares on columns B (M, q)."""
    yc = y - y.mean()
    v = float((yc ** 2).mean())
    if v == 0:
        return 0.0
    r = y - B @ torch.linalg.lstsq(B, y[:, None]).solution[:, 0]
    return float(((r - r.mean()) ** 2).mean()) / v


def _n_distinct(t, digits=12):
    return int(torch.unique(torch.round(t * 10 ** digits)).numel())


@dataclass
class IdentifiabilityReport:
    """Result of ``local_identifiability``. All counts are dimensions of parameter space."""
    P: int
    n_rows: int
    rank: int
    gauge_dim: int               # dim G_0 assumed (E + 2H polynomial, E B-spline)
    gauge_rank: int              # numerical rank of the analytic gauge basis
    gauge_residual: float        # max_c |J v_c| / (sigma_1 |v_c|); ~1e-15 when the gauge is exact
    gauge_broken: bool
    excess: int                  # P - rank - gauge_dim (negative: an assumption of the count fails, e.g. clamping,
                                 # dependent generators, or a wrong numerical rank)
    excess_perp: int             # null dimensions of J orthogonal to the gauge directions
    margin: float                # smallest retained singular value of J_perp / sigma_1(J)
    gap: float                   # smallest retained / largest discarded singular value
    attribution: dict            # {'architecture': n, 'data': n, 'strata': n, 'unexplained': n}
    items: list                  # (source, description, expected dims or None)
    near_strata: dict            # continuous, gauge-invariant distances to degenerate strata
    certificate: ArchitectureCertificate | None
    excess_vectors: np.ndarray   # (P, excess_perp) orthonormal, orthogonal to the gauge
    excess_loadings: list        # per excess vector: top (group, weight) pairs
    approx_gauge: list           # B-splines: (label, relative |J v|) of projected affine directions
    warnings: list
    singular_values: np.ndarray
    singular_values_perp: np.ndarray

    @property
    def unexplained(self) -> int:
        return self.attribution["unexplained"]

    def summary(self) -> str:
        a = self.attribution
        lines = [f"P={self.P}  rows={self.n_rows}  rank={self.rank}  dim G0={self.gauge_dim}  "
                 f"excess={self.excess}",
                 f"gauge residual={self.gauge_residual:.1e}" + ("  (BROKEN)" if self.gauge_broken else ""),
                 f"identifiability margin={self.margin:.3e}  gap={self.gap:.2e}",
                 f"attribution: architecture={a['architecture']} data={a['data']} strata={a['strata']} "
                 f"unexplained={a['unexplained']}"]
        lines += [f"  [{s}] {d}" + ("" if e is None else f"  -> {e}") for s, d, e in self.items]
        lines += [f"  ! {w}" for w in self.warnings]
        return "\n".join(lines)


def _group(name_off, idx, model):
    """Human-readable parameter group of flat index idx: 'L{l}.coef[j,i]' or 'L{l}.bias[j]'."""
    for name, (off, shape) in name_off.items():
        n = int(np.prod(shape))
        if off <= idx < off + n:
            l = name.split(".")[1]
            r = idx - off
            if name.endswith("coef"):
                j, rest = divmod(r, shape[1] * shape[2])
                return f"L{l}.coef[{j},{rest // shape[2]}]"
            return f"L{l}.bias[{r}]"
    return "?"


@torch.no_grad()
def _strata_and_data(model, acts, n_rows, P, G, e_arch, stratum_tol):
    """Attribution items (source, text, expected or None) and near-strata scores."""
    items, near = [], {}
    poly = model.polynomial
    d_data = 0
    if poly:
        for l, (L, h) in enumerate(zip(model.layers, acts[:-1])):
            K = L.basis.K
            t = L.t(h)
            for i in range(L.d_in):
                nd = _n_distinct(t[:, i])
                if nd < K:
                    e = L.d_out * (K - nd)
                    d_data += e
                    what = "input" if l == 0 else "hidden node"
                    items.append(("data", f"{what} {i} of layer {l} takes {nd} distinct values "
                                          f"(< K={K}) on the data: {L.d_out} edges x (K - {nd})", e))
    else:
        inactive, local = _bspline_data_effects(model, acts)
        if inactive:
            d_data += inactive
            items.append(("data", "B-spline basis functions with no data in their support", inactive))
        if local:
            d_data += local
            items.append(("data", "hidden ranges containing 0 or 1 interior knots keep (part of) the "
                                  "affine gauge (Theorem 11)", local))

    d_strata = 0
    min_var_ratio, min_imp, max_corr, min_nl, min_cubic = math.inf, math.inf, 0.0, math.inf, math.inf
    for l in range(model.depth - 1):
        L, N = model.layers[l], model.layers[l + 1]
        h, x = acts[l], acts[l + 1]
        Ein = L.edges(h)                                                  # (n, d_out, d_in)
        vin = Ein.var(0, unbiased=False).sum(-1)
        vx = x.var(0, unbiased=False)
        En = N.edges(x)                                                   # (n, d_next, d_out)
        vy = En.sum(-1).var(0, unbiased=False).clamp_min(1e-300)
        imp = (En.var(0, unbiased=False) / vy[:, None]).sum(0)           # sigma_j
        t = N.t(x)
        for j in range(L.d_out):
            const = vx[j] <= stratum_tol * vin[j].clamp_min(1e-300)
            min_var_ratio = min(min_var_ratio, float(vx[j] / vin[j].clamp_min(1e-300)))
            if const:
                continue                                                  # counted as data above
            min_imp = min(min_imp, float(imp[j]))
            if poly and float(imp[j]) <= stratum_tol:
                e = L.d_in * (L.basis.K - 1) - 1
                d_strata += e
                items.append(("strata", f"dead hidden node {j} of layer {l + 1}: downstream edges "
                                        "constant on the data (note 4.4 b2)", e))
        # pairwise near-proportional hidden nodes
        if L.d_out > 1:
            C = torch.nan_to_num(torch.corrcoef(x.T).abs(), nan=0.0)
            C.fill_diagonal_(0)
            max_corr = max(max_corr, float(C.max()))
            for j in range(L.d_out):
                for k in range(j + 1, L.d_out):
                    if float(C[j, k]) >= 1 - stratum_tol:
                        e = (L.basis.K - 1) if (poly and N.d_out == 1) else None
                        d_strata += e or 0
                        items.append(("strata", f"hidden nodes {j}, {k} of layer {l + 1} are affinely "
                                                "dependent (note 4.4 c1)", e))
        # shape of downstream edges: affine / quadratic, in the downstream variable t
        if poly:
            K = N.basis.K
            n_aff, n_quad = [], []
            for j in range(L.d_out):
                tj = t[:, j]
                V1 = torch.stack([torch.ones_like(tj), tj], 1)
                V2 = torch.stack([torch.ones_like(tj), tj, tj ** 2], 1)
                r1 = [_rel_resid(En[:, k, j], V1) for k in range(N.d_out)]
                r2 = [_rel_resid(En[:, k, j], V2) for k in range(N.d_out)]
                if float(vx[j]) > stratum_tol * float(vin[j].clamp_min(1e-300)) and float(imp[j]) > stratum_tol:
                    min_nl = min(min_nl, max(r1))
                    if K >= 4:
                        min_cubic = min(min_cubic, max(r2))
                    if max(r1) <= stratum_tol:
                        n_aff.append(j)
                    elif K >= 4 and max(r2) <= stratum_tol:
                        n_quad.append(j)
            if n_aff:
                e = (L.d_out - 1) if (N.d_out == 1 and len(n_aff) == 1 and L.d_out > 1) else None
                d_strata += e or 0
                items.append(("strata", f"hidden nodes {n_aff} of layer {l + 1} have affine downstream "
                                        "edges (note 4.4 a1-a4; linear transfer)", e))
            if N.d_out == 1 and len(n_quad) >= 2:
                e = len(n_quad) * (len(n_quad) - 1) // 2
                d_strata += e
                items.append(("strata", f"hidden nodes {n_quad} of layer {l + 1} have exactly quadratic "
                                        "edges into a single node: O(p,q) mixing (Theorem 5)", e))

    # data-limited: rank <= number of rows
    lim = (P - G) - n_rows - (e_arch + d_data + d_strata)
    if lim > 0:
        d_data += lim
        items.append(("data", f"too few rows: rank <= N n_L = {n_rows} < P - dim G0 = {P - G}", lim))

    near = {"min_var_ratio": min_var_ratio,        # Var(x_j) / sum_i Var(phi_ji): constant node -> 0
            "min_node_importance": min_imp,         # sigma_j: dead node -> 0
            "max_hidden_corr": max_corr,            # |Corr(x_j, x_k)|: duplicated nodes -> 1
            "min_nonlinearity": min_nl,             # 1 - R^2 of affine fit of downstream edges
            "min_beyond_quadratic": min_cubic}      # 1 - R^2 of quadratic fit (K >= 4)
    return items, d_data, d_strata, near


@torch.no_grad()
def local_identifiability(model: KAN, X, *, rtol: float = 1e-9, max_samples: int = 2000,
                          gauge_tol: float = 1e-10, stratum_tol: float = 1e-8,
                          certificate: bool = True, top_loadings: int = 3) -> IdentifiabilityReport:
    """Gauge-projected Jacobian spectrum with an attribution of the excess (note section 7.2).

    J = d f(X) / d theta (float64). The analytic gauge basis V_G (``gauge_basis``) is projected out:
    J_perp = J (I - Q Q^T). Excess = null dimensions beyond dim G_0. Interpretation (proved):
      excess == 0: the fibre near theta is the gauge orbit (local identifiability up to gauge);
                   NOT global uniqueness: compare seeds with ``kanscope.stability``.
      excess > 0 : necessary, not sufficient, for local non-identifiability;
      gauge residual large: clamping (or a non-polynomial basis) breaks the affine gauge.
    margin = sigma_min(J_perp restricted to the retained space) / sigma_1(J): a quantitative
    distance from non-identifiability. It depends on the parametrisation (rank does not).
    The excess is attributed to (a) the architecture (exact mod-p certificate), (b) the data
    (distinct values, inactive splines, too few rows) and (c) degenerate strata of theta with known
    exact counts (note 4.4, Theorem 5). The additive attribution can double count when several
    mechanisms act on the same node; 'unexplained' dimensions come with their null vectors.
    """
    X = X[:max_samples]
    J = _jacobian(model, X)
    n_rows, P = J.shape
    s = torch.linalg.svdvals(J)
    s1 = float(s[0])
    tau = rtol * s1
    rank = int((s > tau).sum())
    G = gauge_dimension(model)

    V, labels = gauge_basis(model)
    U, sv, _ = torch.linalg.svd(V, full_matrices=False)
    gauge_rank = int((sv > 1e-12 * sv[0]).sum())
    Q = U[:, :gauge_rank]
    res = float((torch.linalg.norm(J @ V, dim=0) / (s1 * torch.linalg.norm(V, dim=0))).max())
    broken = res > gauge_tol

    Jp = J - (J @ Q) @ Q.T
    full = n_rows < P
    _, sp, Vh = torch.linalg.svd(Jp, full_matrices=full)
    sp = torch.cat([sp, torch.zeros(P - sp.numel(), dtype=sp.dtype)])
    null_perp = int((sp <= tau).sum())
    keep = P - null_perp
    excess_perp = null_perp - gauge_rank
    margin = float(sp[keep - 1]) / s1 if keep > 0 else 0.0
    gap = float(sp[keep - 1] / sp[keep]) if 0 < keep < P and sp[keep] > 0 else math.inf

    # null vectors orthogonal to the gauge
    Nn = Vh[keep:].T
    Nn = Nn - Q @ (Q.T @ Nn)
    vecs = np.zeros((P, 0))
    loads = []
    if excess_perp > 0:
        Uq, sq, _ = torch.linalg.svd(Nn, full_matrices=False)
        vecs = Uq[:, :excess_perp].cpu().numpy()
        lay, _ = _layout(model)
        for c in range(vecs.shape[1]):
            w = {}
            for idx in np.nonzero(np.abs(vecs[:, c]) > 1e-8)[0]:
                g = _group(lay, int(idx), model)
                w[g] = w.get(g, 0.0) + float(vecs[idx, c] ** 2)
            loads.append(sorted(w.items(), key=lambda kv: -kv[1])[:top_loadings])

    excess = P - rank - G
    cert = None
    e_arch = 0
    items = []
    warnings = []
    if model.polynomial and certificate:
        cert = architecture_certificate(model.widths, model.layers[0].basis.K)
        e_arch = cert.excess
        if e_arch:
            items.append(("architecture", "generic excess of this architecture"
                          + (" (certified)" if cert.exact else " (mod p, not certified)")
                          + "; " + "; ".join(n for n in cert.notes if not n.startswith("excess_upper")), e_arch))
    acts = model.activations(X)
    it2, d_data, d_strata, near = _strata_and_data(model, acts, n_rows, P, G, e_arch, stratum_tol)
    items += it2
    unexplained = excess - e_arch - d_data - d_strata

    approx = []
    if not model.polynomial:
        Va, la = gauge_basis(model, X, approximate=True)
        for c, lab in enumerate(la):
            if lab[0].endswith("~"):
                approx.append((lab, float(torch.linalg.norm(J @ Va[:, c]) / (s1 * torch.linalg.norm(Va[:, c])))))
        if approx:
            warnings.append("B-splines: affine node maps are only approximate symmetries; see approx_gauge "
                            "(small residuals give near-null singular values that shrink with the grid)")

    clamped = max(float(L.clamped_fraction(h).max()) for L, h in zip(model.layers, acts[:-1]))
    if broken:
        warnings.append(f"gauge broken (residual {res:.1e}): data in clamped region "
                        f"(max clamped fraction {clamped:.3g}); excess may be negative, attribution unreliable")
    if gap < 1e3:
        warnings.append(f"spectral gap only {gap:.1e}: the rank, hence the excess, is ambiguous at rtol={rtol:g}")
    if unexplained:
        warnings.append(f"{unexplained} unexplained dimensions: inspect excess_vectors / excess_loadings")
    if excess == 0 and not broken:
        warnings.append("excess 0 proves local identifiability up to gauge only; check seed stability "
                        "for uniqueness (distinct isolated solutions are possible)")
        from .uniqueness import uniqueness_regime
        reg = uniqueness_regime(model.widths)
        if reg.regime == "unique":
            warnings.append(f"global: n >= 2m, so the network is unique up to gauge among networks with at most "
                            f"{reg.m} hidden nodes IF hypotheses H2, H3 hold (see check_hypotheses)")
        elif reg.regime in ("sharp-failure", "width-undetermined"):
            warnings.append(f"global: n = {reg.n} < 2m = {2 * reg.m}. Below this threshold there are networks with "
                            "inequivalent representations of the same function that this local count does not "
                            "see (see uniqueness_regime)")
    if excess > 0 or (cert is not None and cert.excess > 0):
        warnings.append("attributions (variance shares etc.) are gauge-invariant but NOT determined by f "
                        "along the excess directions")
    attribution = {"architecture": e_arch, "data": d_data, "strata": d_strata, "unexplained": unexplained}
    return IdentifiabilityReport(P, n_rows, rank, G, gauge_rank, res, broken, excess, excess_perp, margin, gap,
                                 attribution, items, near, cert, vecs, loads, approx, warnings,
                                 s.cpu().numpy(), sp.cpu().numpy())
