"""convergence() and polish(): known answers and invariants."""
import numpy as np
import torch

import kanscope as kl
from kanscope.benchmarks import TASKS
from kanscope.identifiability import _jacobian


def _linear_problem(seed=0, n=400):
    g = torch.Generator().manual_seed(seed)
    X = torch.rand(n, 2, generator=g) * 2 - 1
    y = torch.sin(3 * X[:, 0]) + X[:, 1] ** 2 + 0.05 * torch.randn(n, generator=g)
    return X, y


def test_polish_of_a_one_layer_model_is_linear_least_squares():
    # known answer: a one-layer KAN is linear in its parameters; the optimum is the least-squares projection
    X, y = _linear_problem()
    m = kl.KAN([2, 1], K=6, seed=0)
    A = _jacobian(m, X)                                   # design matrix, independent of the parameters
    best = A @ torch.linalg.lstsq(A, y[:, None]).solution[:, 0]
    kl.fit(m, X, y, steps=50)
    before = kl.convergence(m, X, y)
    assert not before.converged and 0.0 <= before.tangent_fraction <= 1.0
    rep = kl.polish(m, X, y)
    with torch.no_grad():
        assert float((m(X)[:, 0] - best).abs().max()) < 1e-8
    assert rep.after.converged and rep.after.tangent_fraction < 1e-10
    assert rep.loss_after <= rep.loss_before


def test_all_seeds_reach_the_same_function_on_a_linear_problem():
    X, y = _linear_problem(1)
    preds = []
    for seed in range(3):
        m = kl.KAN([2, 1], K=6, seed=seed)
        kl.fit(m, X, y, steps=30)
        kl.polish(m, X, y)
        with torch.no_grad():
            preds.append(m(X)[:, 0])
    assert float((torch.stack(preds).max(0).values - torch.stack(preds).min(0).values).max()) < 1e-8


def _depth2(steps=300, seed=0):
    task = TASKS["composition"]
    X, y = task.sample(600, 3)
    box = (torch.as_tensor(task.lo), torch.as_tensor(task.hi))
    m = kl.KAN([3, 1, 1], K=6, seed=seed, domain=box)
    kl.fit(m, X, y, steps=steps, support=box, refresh_every=50)
    return m, X, y, box


def test_polish_never_increases_the_objective_and_keeps_exact_sobol():
    m, X, y, box = _depth2()
    assert kl.sobol(m).method == "moments"
    rep = kl.polish(m, X, y, steps=10, support=box)
    assert rep.loss_after <= rep.loss_before and not rep.warnings
    with torch.no_grad():
        assert abs(float(((m(X)[:, 0] - y) ** 2).mean()) - rep.loss_after) < 1e-12
    assert kl.sobol(m).method == "moments"


def test_tangent_fraction_is_the_same_for_a_gauge_copy():
    m, X, y, _ = _depth2()
    copy = kl.random_gauge(m, torch.Generator().manual_seed(5))
    a, b = kl.convergence(m, X, y), kl.convergence(copy, X, y)
    assert abs(a.tangent_fraction - b.tangent_fraction) < 1e-6
    assert abs(a.rmse - b.rmse) < 1e-10


def test_polish_with_validation_never_returns_a_worse_validation_error():
    m, X, y, box = _depth2(steps=200)
    g = torch.Generator().manual_seed(0)
    y = y + 0.3 * y.std() * torch.randn(len(y), generator=g)
    tr, va = slice(0, 450), slice(450, 600)
    with torch.no_grad():
        v0 = float(((m(X[va])[:, 0] - y[va]) ** 2).mean())
    rep = kl.polish(m, X[tr], y[tr], steps=15, val=(X[va], y[va]))
    with torch.no_grad():
        v1 = float(((m(X[va])[:, 0] - y[va]) ** 2).mean())
    assert v1 <= v0 + 1e-15 and abs(rep.best_val - v1) < 1e-12


def test_smooth_penalty_of_polish_equals_the_one_of_fit():
    from kanscope.convergence import _flat, _penalty_rows
    from kanscope.model import curvature_matrix
    m = kl.KAN([3, 2, 1], K=7, seed=0, init_scale=0.5)
    ref = 0.3 * sum(torch.einsum("jik,kl,jil->ji", L.coef, curvature_matrix(L.basis), L.coef).mean()
                    for L in m.layers)
    mine = (_penalty_rows(m, 0.3) @ _flat(m)).square().sum()
    assert abs(float(ref) - float(mine)) < 1e-10 * float(ref)
