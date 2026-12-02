"""Gauge-invariant attributions and seed stability.

Variance share of edge (j, i) in layer l, on the data distribution:
    s_ji = Cov(phi_ji(x_i), x_j) / Var(x_j),    sum_i s_ji = 1.
s is invariant under constant redistribution and hidden-node affine maps, and
equivariant under permutations (see tests/test_gauge.py; proof in docs/theory/).
s_ji < 0 means the edge partly cancels the others into the same node.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from .gauge import canonicalize
from .model import KAN


@torch.no_grad()
def variance_shares(model: KAN, X):
    """List over layers of (d_out, d_in) tensors s_ji."""
    out, h = [], X
    for L in model.layers:
        E = L.edges(h)
        y = E.sum(-1)
        Ec, yc = E - E.mean(0), y - y.mean(0)
        out.append((Ec * yc[..., None]).mean(0) / yc.var(0, unbiased=False).clamp_min(1e-300)[:, None])
        h = y + L.bias
    return out


@torch.no_grad()
def input_importance(model: KAN, X):
    """Path-product importance (n_L, n_0): sum over paths of prod |s| along the path.
    HEURISTIC but gauge-invariant; not a variance decomposition (exact Sobol indices: v0.2).
    Diagnostic only: on real data it was less reproducible across seeds than Sobol indices, and edges that cancel
    between hidden nodes inflate it. For relevance use sobol / sobol_dependent or alignment.input_scores."""
    S = [s.abs() for s in variance_shares(model, X)]
    P = S[0]
    for s in S[1:]:
        P = s @ P
    return P


@dataclass
class StabilityReport:
    n_seeds: int
    importance_mean: np.ndarray      # (n_L, n_0)
    importance_std: np.ndarray
    importance_cosine: float         # mean pairwise cosine similarity of flattened importances
    node_match_corr: list            # per hidden layer: (n_seeds-1, width) |corr| of matched nodes vs seed 0
    share_mean: list                 # per layer: aligned shares, mean over seeds
    share_std: list                  # per layer: aligned shares, std over seeds
    reports: list                    # CanonicalReport per seed

    def summary(self) -> str:
        lines = [f"seeds: {self.n_seeds}",
                 f"input-importance cosine similarity (mean pairwise): {self.importance_cosine:.4f}"]
        for o in range(self.importance_mean.shape[0]):
            m, s = self.importance_mean[o], self.importance_std[o]
            lines.append(f"output {o} importance: " + ", ".join(f"x{i+1}: {a:.3f}±{b:.3f}" for i, (a, b) in enumerate(zip(m, s))))
        for l, c in enumerate(self.node_match_corr):
            lines.append(f"hidden layer {l+1}: matched-node |corr| min {c.min():.3f}, median {np.median(c):.3f}")
        for l, s in enumerate(self.share_std):
            lines.append(f"layer {l+1}: max std of aligned shares {s.max():.3f}")
        bad = sum(not r.clean for r in self.reports)
        lines.append(f"canonicalisation warnings in {bad}/{self.n_seeds} seeds")
        return "\n".join(lines)


@torch.no_grad()
def stability(models, X) -> StabilityReport:
    """Compare independently trained models (e.g. different seeds) in canonical gauge.
    Hidden nodes of every model are matched to seed 0 by maximum |corr| of activations on X
    (Hungarian algorithm), layer by layer, before comparing shares."""
    canon = [canonicalize(m, X) for m in models]
    ms, reps = [c[0] for c in canon], [c[1] for c in canon]
    imps = np.stack([input_importance(m, X).cpu().numpy() for m in ms])
    flat = imps.reshape(len(ms), -1)
    nrm = flat / np.linalg.norm(flat, axis=1, keepdims=True).clip(1e-300)
    cos = nrm @ nrm.T
    iu = np.triu_indices(len(ms), 1)
    ref_acts = [a.cpu().numpy() for a in ms[0].activations(X)]
    depth = ms[0].depth
    perms = [[None] * (depth + 1) for _ in ms]
    match_corr = [[] for _ in range(depth - 1)]
    for s, m in enumerate(ms):
        acts = [a.cpu().numpy() for a in m.activations(X)]
        for l in range(depth + 1):
            n = acts[l].shape[1]
            if l == 0 or l == depth:
                perms[s][l] = np.arange(n)
                continue
            A, B = ref_acts[l], acts[l]
            C = np.abs(np.corrcoef(A.T, B.T)[:n, n:])
            r, c = linear_sum_assignment(-C)
            perms[s][l] = c[np.argsort(r)]
            if s > 0:
                match_corr[l - 1].append(C[r, c][np.argsort(r)])
    shares = [[v.cpu().numpy() for v in variance_shares(m, X)] for m in ms]
    aligned = [[shares[s][l][np.ix_(perms[s][l + 1], perms[s][l])] for s in range(len(ms))] for l in range(depth)]
    return StabilityReport(
        n_seeds=len(ms), importance_mean=imps.mean(0), importance_std=imps.std(0),
        importance_cosine=float(cos[iu].mean()) if len(ms) > 1 else 1.0,
        node_match_corr=[np.array(c) for c in match_corr],
        share_mean=[np.mean(a, 0) for a in aligned], share_std=[np.std(a, 0) for a in aligned],
        reports=reps)
