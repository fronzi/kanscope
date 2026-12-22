"""Adapter: KAN model + data -> LayerEdges for the plotting functions."""

from __future__ import annotations

import torch

from .plots import LayerEdges


def _names(model, in_names, out_names):
    n = model.widths
    names = [in_names or [f"$x_{{{i+1}}}$" for i in range(n[0])]]
    for l in range(1, model.depth):
        sup = "" if model.depth == 2 else f"^{{({l})}}"
        names.append([f"$h{sup}_{{{j+1}}}$" for j in range(n[l])])
    names.append(out_names or ([r"$f$"] if n[-1] == 1 else [f"$f_{{{k+1}}}$" for k in range(n[-1])]))
    return names


@torch.no_grad()
def layer_edges(model, X, in_names=None, out_names=None, G: int = 300, pad: float = 0.15):
    from ..explain import variance_shares
    names = _names(model, in_names, out_names)
    shares = variance_shares(model, X)
    acts = model.activations(X)
    specs = []
    for l, L in enumerate(model.layers):
        h = acts[l]
        lo, hi = h.min(0).values, h.max(0).values
        w = (hi - lo).clamp_min(1e-12)
        dom = L.domain()
        g0 = torch.maximum(lo - pad * w, dom[:, 0])
        g1 = torch.minimum(hi + pad * w, dom[:, 1])
        t = torch.linspace(0, 1, G, dtype=h.dtype)[:, None]
        grid = g0 + t * (g1 - g0)
        src = "inputs" if l == 0 else "hidden nodes"
        dst = "output" if l == model.depth - 1 else "hidden nodes"
        specs.append(LayerEdges(names[l], names[l + 1], grid.cpu().numpy(), L.edges(grid).cpu().numpy(),
                                h.cpu().numpy(), shares[l].cpu().numpy(),
                                f"Layer {l+1}: {src} $\\rightarrow$ {dst}",
                                present=None if bool(L.mask.all()) else L.mask.bool().cpu().numpy()))
    return specs
