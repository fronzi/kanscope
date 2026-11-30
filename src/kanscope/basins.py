"""Solution basins of independently trained KANs (seed ensembles).

Several runs of the same architecture on the same data can land in a few discrete solutions ("basins"),
each reproducible on its own (docs/validation.md, basin study). A single stability number hides this:
it penalises members of a minority basin and mixes "two clean alternatives" with "no structure at all".
``basins`` reports the structure instead.

Distance between two models a, b (gauge-invariant, permutation-invariant):
    d_ab = mean over hidden layers l of [ 1 - mean_j |Corr(x^(l)_j(a), x^(l)_pi(j)(b))| ],
with canonical hidden activations on X and pi the Hungarian matching that maximises sum |Corr|.
d = 0 for gauge copies; d is NOT a metric (no triangle inequality guaranteed).
Basins: average-linkage clustering of d, cut at ``cut``. The report gives the interval of cut values for which
the partition is the same (``cut_range``): a wide interval means a clear-cut basin structure.
Per basin: members, medoid, spread, aligned variance shares and input importances (mean, std), test error.
Two basins can compute almost the same function and still give different explanations (Ritt-type
non-uniqueness, note section 4.5): compare their test errors and their explanations, do not pick one silently.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from scipy.cluster.hierarchy import fcluster, leaves_list, linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import squareform

from .explain import input_importance, variance_shares
from .gauge import canonicalize


def _abs_corr(A, B):
    n = A.shape[1]
    with np.errstate(invalid="ignore", divide="ignore"):
        C = np.abs(np.corrcoef(A.T, B.T)[:n, n:])
    return np.nan_to_num(C, nan=0.0)


def _match(A, B):
    """Hungarian matching of the columns of B to those of A; returns (mean |corr|, perm) with B[:, perm] ~ A."""
    C = _abs_corr(A, B)
    r, c = linear_sum_assignment(-C)
    return float(C[r, c].mean()), c[np.argsort(r)]


@dataclass
class Basin:
    members: list                 # model indices
    medoid: int                   # model index minimising the summed distance to the other members
    within_max_d: float
    within_mean_d: float
    shares_mean: list             # per layer (d_out, d_in), aligned to the medoid's canonical node order
    shares_std: list
    importance_mean: np.ndarray   # (n_L, n_0), path-product importance (heuristic, gauge-invariant)
    importance_std: np.ndarray
    errors: list | None = None    # per member test RMSE

    @property
    def size(self) -> int:
        return len(self.members)


@dataclass
class BasinReport:
    names: list
    distance: np.ndarray          # (n, n)
    labels: np.ndarray            # basin index per model (0 = largest basin)
    order: np.ndarray             # model order for plots: basins in order, dendrogram order inside
    basins: list = field(default_factory=list)
    cut: float = 0.02
    cut_range: tuple = (0.0, np.inf)
    errors: np.ndarray | None = None

    @property
    def n_basins(self) -> int:
        return len(self.basins)

    def summary(self, input_names=None) -> str:
        n = len(self.names)
        lo, hi = self.cut_range
        lines = [f"{n} models, {self.n_basins} basins at cut d={self.cut:g} "
                 f"(same partition for cut in [{lo:.3g}, {hi:.3g}))"]
        for k, b in enumerate(self.basins):
            imp = b.importance_mean[0]
            names = input_names or [f"x{i + 1}" for i in range(len(imp))]
            s = (f"  {chr(65 + k)}: {b.size}/{n} models {[self.names[i] for i in b.members]}, "
                 f"within d max {b.within_max_d:.1e}")
            if b.errors is not None:
                s += f", test RMSE {np.median(b.errors):.4g} (median)"
            s += "; importance " + ", ".join(f"{nm} {m:.3f}±{sd:.3f}" for nm, m, sd in
                                             zip(names, imp, b.importance_std[0]))
            lines.append(s)
        singles = sum(b.size == 1 for b in self.basins)
        if singles:
            lines.append(f"  {singles} basin(s) with a single model: not reproduced by any other seed")
        return "\n".join(lines)


@torch.no_grad()
def basins(models, X, *, X_test=None, y_test=None, cut: float = 0.02, names=None) -> BasinReport:
    """Group independently trained models of one architecture into solution basins (see module docstring)."""
    n = len(models)
    names = list(names) if names is not None else list(range(n))
    canon = [canonicalize(m, X)[0] for m in models]
    acts = [[a.cpu().numpy() for a in c.activations(X)] for c in canon]
    depth = canon[0].depth
    hidden = range(1, depth)
    D = np.zeros((n, n))
    for a in range(n):
        for b in range(a + 1, n):
            ds = [1 - _match(acts[a][l], acts[b][l])[0] for l in hidden]
            D[a, b] = D[b, a] = float(np.mean(ds)) if ds else 0.0
    errors = None
    if X_test is not None and y_test is not None:
        yt = y_test if y_test.ndim == 2 else y_test[:, None]
        errors = np.array([float(((m(X_test) - yt) ** 2).mean().sqrt()) for m in models])

    if n == 1:
        raw, heights, leaves = np.array([1]), np.array([]), np.array([0])
    else:
        Z = linkage(squareform(D, checks=False), "average", optimal_ordering=True)
        raw, heights, leaves = fcluster(Z, cut, "distance"), Z[:, 2], leaves_list(Z)
    lo = float(heights[heights <= cut].max()) if np.any(heights <= cut) else 0.0
    hi = float(heights[heights > cut].min()) if np.any(heights > cut) else np.inf

    groups = {}
    for i, c in enumerate(raw):
        groups.setdefault(int(c), []).append(i)
    key = lambda g: (-len(g), float(np.median(errors[g])) if errors is not None else 0.0, min(g))
    ordered = sorted(groups.values(), key=key)
    labels = np.empty(n, dtype=int)
    for k, g in enumerate(ordered):
        labels[g] = k
    pos = {int(i): p for p, i in enumerate(leaves)}
    order = np.array([i for g in ordered for i in sorted(g, key=lambda i: pos[i])])

    shares = [[s.cpu().numpy() for s in variance_shares(c, X)] for c in canon]
    imps = [input_importance(c, X).cpu().numpy() for c in canon]
    out = []
    for g in ordered:
        sub = D[np.ix_(g, g)]
        med = g[int(np.argmin(sub.sum(1)))]
        iu = np.triu_indices(len(g), 1)
        aligned = [[] for _ in range(depth)]
        for i in g:
            perm = [np.arange(acts[i][0].shape[1])]
            for l in hidden:
                perm.append(_match(acts[med][l], acts[i][l])[1])
            perm.append(np.arange(acts[i][depth].shape[1]))
            for l in range(depth):
                aligned[l].append(shares[i][l][np.ix_(perm[l + 1], perm[l])])
        out.append(Basin(
            members=[int(i) for i in g], medoid=int(med),
            within_max_d=float(sub[iu].max()) if len(g) > 1 else 0.0,
            within_mean_d=float(sub[iu].mean()) if len(g) > 1 else 0.0,
            shares_mean=[np.mean(a, 0) for a in aligned], shares_std=[np.std(a, 0) for a in aligned],
            importance_mean=np.mean([imps[i] for i in g], 0), importance_std=np.std([imps[i] for i in g], 0),
            errors=[float(errors[i]) for i in g] if errors is not None else None))
    return BasinReport(names, D, labels, order, out, cut, (lo, hi), errors)
