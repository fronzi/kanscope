"""Attribution-faithfulness benchmark: tasks with known Sobol indices.

Every task has independent uniform inputs on a box and a known decomposition, so its Sobol indices can be computed to
high accuracy without fitting anything:
  - "groups": f = sum_g f_g(x_g) with disjoint groups of at most 2 inputs. Then Var(E[f|x_u]) =
    sum_g Var(E[f_g | x_{u cap g}]) (independence), and each term is a converged tensor Gauss-Legendre quadrature
    (the convergence check m vs 2m is stored in Truth.quad_error).
  - "product": f = prod_i g_i(x_i) with E g_i = 1 (Sobol' G function): S_u = prod_{i in u} V_i / (prod_i (1+V_i) - 1).

The truth is a property of the task, not of any model: comparing a model's attributions with it is a validation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
import torch


@dataclass
class Truth:
    first: np.ndarray       # (d,)
    total: np.ndarray       # (d,)
    second: np.ndarray      # (d, d) interaction indices S_ij
    variance: float
    quad_error: float       # max change of any index between m and 2m nodes (0 for closed forms)


@dataclass
class Task:
    name: str
    d: int
    lo: np.ndarray
    hi: np.ndarray
    fn: callable                     # torch (N, d) -> (N,)
    description: str
    groups: list = field(default_factory=list)       # list of (tuple of input indices, numpy fn on those inputs)
    product_var: list | None = None  # for product tasks: Var g_i
    noise: float = 0.0               # std of additive Gaussian noise on y (training data only)

    def sample(self, n, seed):
        g = torch.Generator().manual_seed(seed)
        u = torch.rand(n, self.d, generator=g)
        X = torch.as_tensor(self.lo) + u * torch.as_tensor(self.hi - self.lo)
        y = self.fn(X)
        if self.noise:
            y = y + self.noise * torch.randn(n, generator=g)
        return X, y

    @property
    def relevant(self):
        if self.product_var is not None:
            return np.array([v > 0 for v in self.product_var])
        r = np.zeros(self.d, dtype=bool)
        for idx, _ in self.groups:
            r[list(idx)] = True
        return r

    def truth(self, m: int = 120) -> Truth:
        if self.product_var is not None:
            V = np.array(self.product_var, dtype=float)
            tot = np.prod(1 + V) - 1
            first = V / tot
            total = V * np.prod(1 + V) / (1 + V) / tot
            second = np.outer(V, V) / tot
            np.fill_diagonal(second, 0.0)
            return Truth(first, total, second, float(tot), 0.0)
        a = self._groups_truth(m)
        b = self._groups_truth(2 * m)
        err = max(np.abs(a.first - b.first).max(), np.abs(a.total - b.total).max(), np.abs(a.second - b.second).max())
        b.quad_error = float(err)
        return b

    def _closed_var(self, u, m):
        g, w = np.polynomial.legendre.leggauss(m)
        w = w / 2
        V = 0.0
        for idx, f in self.groups:
            nodes = [self.lo[i] + (g + 1) / 2 * (self.hi[i] - self.lo[i]) for i in idx]
            if len(idx) == 1:
                F = f(nodes[0])
                keep = [idx[0] in u]
                W = [w]
            else:
                A, B = np.meshgrid(nodes[0], nodes[1], indexing="ij")
                F = f(A, B)
                keep = [idx[0] in u, idx[1] in u]
                W = [w, w]
            mean = F
            for ww in W:
                mean = np.tensordot(mean, ww, axes=([0], [0]))
            G = F
            for ax in reversed(range(len(idx))):          # integrate out the coordinates not in u
                if not keep[ax]:
                    G = np.tensordot(G, W[ax], axes=([ax], [0]))
            D = (G - mean) ** 2
            for ax, k in enumerate(keep):
                if k:
                    D = np.tensordot(D, w, axes=([0], [0]))
            V += float(D)
        return V

    def _groups_truth(self, m) -> Truth:
        d = self.d
        allv = self._closed_var(set(range(d)), m)
        first = np.array([self._closed_var({i}, m) for i in range(d)]) / allv
        total = 1 - np.array([self._closed_var(set(range(d)) - {i}, m) for i in range(d)]) / allv
        second = np.zeros((d, d))
        for i, j in combinations(range(d), 2):
            second[i, j] = second[j, i] = self._closed_var({i, j}, m) / allv - first[i] - first[j]
        return Truth(first, total, second, allv, 0.0)


def _box(d, lo, hi):
    return np.full(d, float(lo)), np.full(d, float(hi))


def _tasks():
    T = []
    lo, hi = _box(5, -1, 1)
    T.append(Task("additive", 5, lo, hi,
                  lambda X: torch.sin(np.pi * X[:, 0]) + X[:, 1] ** 2 + 0.5 * X[:, 2],
                  "sin(pi x1) + x2^2 + 0.5 x3; x4, x5 irrelevant",
                  groups=[((0,), lambda a: np.sin(np.pi * a)), ((1,), lambda a: a ** 2), ((2,), lambda a: 0.5 * a)]))
    lo, hi = _box(3, -1, 1)
    T.append(Task("interaction", 3, lo, hi, lambda X: X[:, 0] * X[:, 1] + X[:, 2],
                  "x1 x2 + x3 (pure x1-x2 interaction)",
                  groups=[((0, 1), lambda a, b: a * b), ((2,), lambda a: a)]))
    T.append(Task("composition", 3, lo, hi, lambda X: torch.exp(torch.sin(np.pi * X[:, 0]) + X[:, 1] ** 2),
                  "exp(sin(pi x1) + x2^2); x3 irrelevant",
                  groups=[((0, 1), lambda a, b: np.exp(np.sin(np.pi * a) + b ** 2))]))
    lo, hi = _box(3, -np.pi, np.pi)
    T.append(Task("ishigami", 3, lo, hi,
                  lambda X: torch.sin(X[:, 0]) + 7 * torch.sin(X[:, 1]) ** 2 + 0.1 * X[:, 2] ** 4 * torch.sin(X[:, 0]),
                  "Ishigami, a = 7, b = 0.1, on [-pi, pi]^3",
                  groups=[((0, 2), lambda a, c: np.sin(a) + 0.1 * c ** 4 * np.sin(a)),
                          ((1,), lambda b: 7 * np.sin(b) ** 2)]))
    a = np.array([0.0, 1.0, 4.5, 9.0, 99.0, 99.0])
    lo, hi = _box(6, 0, 1)
    at = torch.as_tensor(a)
    T.append(Task("sobol_g", 6, lo, hi,
                  lambda X: torch.prod((torch.abs(4 * X - 2) + at) / (1 + at), 1),
                  "Sobol' G, a = (0, 1, 4.5, 9, 99, 99); Var g_i = 1 / (3 (1 + a_i)^2)",
                  product_var=list(1 / (3 * (1 + a) ** 2))))
    lo, hi = _box(10, 0, 1)
    fried = lambda X: (10 * torch.sin(np.pi * X[:, 0] * X[:, 1]) + 20 * (X[:, 2] - 0.5) ** 2
                       + 10 * X[:, 3] + 5 * X[:, 4])
    groups = [((0, 1), lambda a, b: 10 * np.sin(np.pi * a * b)), ((2,), lambda c: 20 * (c - 0.5) ** 2),
              ((3,), lambda c: 10 * c), ((4,), lambda c: 5 * c)]
    T.append(Task("friedman1", 10, lo, hi, fried, "Friedman #1, x6..x10 irrelevant", groups=groups))
    T.append(Task("friedman1_noisy", 10, lo, hi, fried, "Friedman #1 with noise sd 1 on training y",
                  groups=groups, noise=1.0))
    return {t.name: t for t in T}


TASKS = _tasks()
