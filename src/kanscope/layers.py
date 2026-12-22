"""KAN layer: x_j^{out} = sum_i phi_ji(x_i) + b_j,  phi_ji(x) = sum_k c_jik B_k(clamp(a_i x + b_i)).

The per-input affine domain map t = a_i x + b_i (buffers, not parameters) sends the
input range onto [-1, 1]; outside it t is clamped, i.e. phi is extrapolated as a constant.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from .basis import Basis


class KANLayer(nn.Module):
    def __init__(self, d_in: int, d_out: int, basis: Basis, domain=(-1.0, 1.0), init_scale: float = 0.1):
        super().__init__()
        self.d_in, self.d_out, self.basis = d_in, d_out, basis
        self.coef = nn.Parameter(init_scale * torch.randn(d_out, d_in, basis.K) / math.sqrt(d_in))
        self.bias = nn.Parameter(torch.zeros(d_out))
        self.register_buffer("a", torch.ones(d_in))
        self.register_buffer("b", torch.zeros(d_in))
        # 1 = edge present, 0 = edge removed by pruning. A removed edge has all coefficients equal to zero; the mask
        # only records it, so that training (fit, refresh_domain) keeps it at zero. forward does not use the mask.
        self.register_buffer("mask", torch.ones(d_out, d_in))
        self.set_domain(*domain)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        if prefix + "mask" not in state_dict:                 # checkpoints written before the mask existed
            state_dict[prefix + "mask"] = torch.ones_like(self.mask)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    @torch.no_grad()
    def apply_mask(self):
        """Set the coefficients of removed edges to zero (no-op when no edge is removed)."""
        if not bool(self.mask.all()):
            self.coef.mul_(self.mask[..., None])

    @torch.no_grad()
    def set_domain(self, lo, hi):
        """Set the domain map so that [lo_i, hi_i] -> [-1, 1] (scalars or tensors of shape (d_in,))."""
        lo = torch.as_tensor(lo, dtype=self.a.dtype).expand(self.d_in)
        hi = torch.as_tensor(hi, dtype=self.a.dtype).expand(self.d_in)
        self.a.copy_(2.0 / (hi - lo))
        self.b.copy_(-(hi + lo) / (hi - lo))

    def domain(self):
        """Current [lo, hi] per input, shape (d_in, 2) (lo > hi if a < 0)."""
        lo, hi = (-1 - self.b) / self.a, (1 - self.b) / self.a
        return torch.stack([torch.minimum(lo, hi), torch.maximum(lo, hi)], -1)

    def t(self, x):
        return (self.a * x + self.b).clamp(-1.0, 1.0)

    def clamped_fraction(self, x):
        """Fraction of samples, per input, that fall outside the domain (constant extrapolation)."""
        u = self.a * x + self.b
        return ((u < -1) | (u > 1)).to(x.dtype).mean(0)

    def edges(self, x):
        """phi_ji(x_i) for all edges: (N, d_out, d_in)."""
        return torch.einsum("nik,jik->nji", self.basis(self.t(x)), self.coef)

    def forward(self, x):
        return self.edges(x).sum(-1) + self.bias

    @torch.no_grad()
    def refresh_domain(self, x, margin: float = 0.1, ridge: float = 1e-10, lo=None, hi=None):
        """Move the domain to the current input range (+margin) and refit each edge by least
        squares on the samples x. APPROXIMATE (like pykan's grid update); f changes slightly.
        lo, hi: override the range (e.g. the range over the whole input box, see KAN.support_ranges)."""
        old = self.edges(x)                                   # (N, d_out, d_in)
        lo = x.min(0).values if lo is None else torch.minimum(torch.as_tensor(lo, dtype=x.dtype), x.min(0).values)
        hi = x.max(0).values if hi is None else torch.maximum(torch.as_tensor(hi, dtype=x.dtype), x.max(0).values)
        w = (hi - lo).clamp_min(1e-12)
        self.set_domain(lo - margin * w, hi + margin * w)
        B = self.basis(self.t(x))                             # (N, d_in, K)
        K = self.basis.K
        eye = torch.eye(K, dtype=x.dtype, device=x.device)
        for i in range(self.d_in):
            A = B[:, i, :]
            G = A.T @ A + ridge * A.shape[0] * eye
            self.coef[:, i, :] = torch.linalg.solve(G, A.T @ old[:, :, i]).T
        self.apply_mask()

    def extra_repr(self):
        return f"d_in={self.d_in}, d_out={self.d_out}"
