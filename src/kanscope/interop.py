"""Import of pykan (MultKAN, pykan >= 0.2) models into kanscope.

pykan edge (layer l, input i -> node j):
    phi_ji(x) = mask_ij * ( scale_base_ij * b(x) + scale_sp_ij * sum_m coef_ijm B_m(x; grid_i) ),
followed by node affine maps:  x_j = node_scale_j * (subnode_scale_j * sum_i phi_ji + subnode_bias_j) + node_bias_j.
kanscope edge: phi_ji(x) = sum_m c_jim B_m(a_i x + b_i), node x_j = sum_i phi_ji + b_j.

Import rule: each layer gets the domain of the pykan grid (un-extended range [g_k, g_{-k-1}] per input), the
node scales are absorbed into the edges and the biases into b_j, and every edge is projected by least squares
onto the kanscope basis on a dense set of points of that domain. The projection is EXACT (to rounding) when
the target basis contains the pykan spline space, i.e. basis="bspline" with the same order, a uniform pykan
grid and a kanscope grid size that is a multiple of pykan's (nested knots), and the residual function b(x) is switched off (scale_base = 0). Otherwise it is
an approximation and the error is reported per edge. Behaviour outside the grid differs: pykan splines
decay to zero over the extended knots, kanscope clamps (constant extrapolation).
Not supported (ValueError): multiplication nodes, active symbolic edges.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch

from .model import KAN


@dataclass
class ImportReport:
    exact_basis: bool          # target span contains every pykan spline (uniform grid, same size/order)
    base_active: bool          # some residual b(x) term is non-zero (never exactly representable)
    edge_rel_err: list         # per layer (d_out, d_in): max |phi_pykan - phi_kanscope| / std(phi_pykan) on the domain
    max_rel_err: float
    data_max_abs_err: float | None   # max |f_pykan - f_kanscope| on X (if X given)
    data_clamped_fraction: float | None
    notes: list

    def summary(self) -> str:
        s = [f"exact basis: {self.exact_basis}   residual b(x) active: {self.base_active}",
             f"max edge relative error on the grid domain: {self.max_rel_err:.2e}"]
        if self.data_max_abs_err is not None:
            s.append(f"max |f_pykan - f_kanscope| on X: {self.data_max_abs_err:.2e} "
                     f"(fraction of X outside a grid: {self.data_clamped_fraction:.3g})")
        return "\n".join(s + [f"  - {n}" for n in self.notes])


def _widths(pk):
    w = []
    for item in pk.width:
        if isinstance(item, (list, tuple)):
            if len(item) > 1 and item[1] != 0:
                raise ValueError("pykan multiplication nodes are not supported by the importer")
            w.append(int(item[0]))
        else:
            w.append(int(item))
    return w


_CACHES = ("cache_data", "acts", "acts_premult", "spline_preacts", "spline_postsplines", "spline_postacts",
           "acts_scale", "acts_scale_spline", "subnode_actscale", "edge_actscale")


def _copy_double(pk):
    """float64 copy of a pykan model without its activation caches (they hold autograd graphs)."""
    saved = {n: pk.__dict__.pop(n) for n in _CACHES if n in pk.__dict__}
    try:
        out = copy.deepcopy(pk)
    finally:
        pk.__dict__.update(saved)
    return out.double()


@torch.no_grad()
def from_pykan(pk, X=None, *, basis: str = "bspline", grid: int | None = None, order: int | None = None,
               K: int = 12, n_fit: int = 2001, ridge: float = 0.0):
    """Return (kanscope KAN, ImportReport) reproducing the pykan model ``pk`` on its grid domains.

    basis: 'bspline' (default; grid/order default to pykan's, giving an exact import of the spline part on
    uniform grids), 'legendre' or 'chebyshev' (K functions per edge, always a projection).
    X: optional data, used only to report the end-to-end error and the fraction outside the grids.
    """
    pk = _copy_double(pk)
    widths = _widths(pk)
    if getattr(pk, "symbolic_enabled", False):
        for l, sf in enumerate(pk.symbolic_fun):
            if float(sf.mask.abs().sum()) > 0:
                raise ValueError(f"layer {l} has active symbolic edges; set them back to numeric first")
    k0, G0 = pk.act_fun[0].k, pk.act_fun[0].num
    grid = G0 if grid is None else grid
    order = k0 if order is None else order
    m = KAN(widths, basis=basis, K=K, grid=grid, order=order)
    m.double()
    notes, errs = [], []
    exact_basis = basis.lower() in ("bspline", "b-spline", "spline")
    base_active = False
    for l, (A, L) in enumerate(zip(pk.act_fun, m.layers)):
        k, G = A.k, A.num
        g = A.grid                                                   # (d_in, G + 2k + 1)
        lo, hi = g[:, k], g[:, -k - 1]
        uniform = bool((torch.diff(g, dim=1).std(1) <= 1e-12 * (hi - lo)).all())
        if not (uniform and grid % G == 0 and k == order):        # nested uniform knots
            exact_basis = False
        L.set_domain(lo, hi)
        if float((A.mask * A.scale_base).abs().max()) > 0:
            base_active = True
        u = torch.linspace(0.0, 1.0, n_fit, dtype=torch.float64)[:, None]
        Z = lo + u * (hi - lo)                                       # (n_fit, d_in), every input on its own domain
        _, _, post, _ = A(Z)                                         # (n_fit, d_out, d_in)
        s = pk.node_scale[l] * pk.subnode_scale[l]                   # (d_out,)
        T = post * s[None, :, None]
        B = L.basis(L.t(Z))                                          # (n_fit, d_in, K)
        Kb = B.shape[-1]
        E = torch.zeros(L.d_out, L.d_in)
        floor = max(1e-12 * float(T.std(0).max()), 1e-300)
        for i in range(L.d_in):
            Bi = B[:, i, :]
            if ridge:
                Gm = Bi.T @ Bi + ridge * n_fit * torch.eye(Kb, dtype=Bi.dtype)
                C = torch.linalg.solve(Gm, Bi.T @ T[:, :, i])
            else:
                C = torch.linalg.lstsq(Bi, T[:, :, i]).solution     # (K, d_out)
            L.coef[:, i, :] = C.T
            R = Bi @ C - T[:, :, i]
            E[:, i] = R.abs().amax(0) / T[:, :, i].std(0).clamp_min(floor)
        L.bias.copy_(pk.node_scale[l] * pk.subnode_bias[l] + pk.node_bias[l])
        errs.append(E)
    if base_active:
        notes.append("the residual function b(x) (SiLU by default) is not in the kanscope span: it is projected")
    if not exact_basis:
        notes.append("target basis does not contain the pykan splines (non-uniform grid, different size/order "
                     "or polynomial basis): projection, see edge_rel_err")
    notes.append("outside the grid domains pykan decays to zero and kanscope extrapolates constants")
    data_err = clamped = None
    if X is not None:
        X = torch.as_tensor(X, dtype=torch.float64)
        data_err = float((pk(X) - m(X)).abs().max())
        acts = pk.acts if hasattr(pk, "acts") else m.activations(X)
        clamped = float(max(float(L.clamped_fraction(h).max()) for L, h in zip(m.layers, acts[:-1])))
    max_err = float(max(float(e.max()) for e in errs))
    return m, ImportReport(exact_basis, base_active, [e.numpy() for e in errs], max_err, data_err, clamped, notes)
