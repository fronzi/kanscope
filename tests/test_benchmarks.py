import numpy as np
import pytest
import torch

import kanscope as kl
from kanscope.benchmarks import TASKS


def test_interaction_truth_is_analytic():
    """x1 x2 + x3 on U(-1,1)^3: Var = 1/9 + 1/3; S_3 = 3/4, S_1 = S_2 = 0, S_T1 = S_T2 = 1/4, S_12 = 1/4."""
    t = TASKS["interaction"].truth()
    assert abs(t.variance - 4 / 9) < 1e-13
    assert np.allclose(t.first, [0, 0, 0.75], atol=1e-13) and np.allclose(t.total, [0.25, 0.25, 0.75], atol=1e-13)
    assert abs(t.second[0, 1] - 0.25) < 1e-13


def test_additive_truth_has_no_interactions():
    t = TASKS["additive"].truth()
    assert np.allclose(t.first, t.total) and abs(t.first.sum() - 1) < 1e-12
    assert np.allclose(t.total[3:], 0)


def test_sobol_g_closed_form_sums_to_one():
    t = TASKS["sobol_g"].truth()
    d = 6
    from itertools import combinations
    V = np.array(TASKS["sobol_g"].product_var)
    tot = np.prod(1 + V) - 1
    s = sum(np.prod(V[list(u)]) / tot for k in range(1, d + 1) for u in combinations(range(d), k))
    assert abs(s - 1) < 1e-12
    assert np.all(t.total >= t.first)


@pytest.mark.parametrize("name", list(TASKS))
def test_truth_converged_and_matches_mc_on_the_true_function(name):
    task = TASKS[name]
    t = task.truth()
    assert t.quad_error < 1e-10
    r = kl.sobol_mc(lambda Z: task.fn(torch.as_tensor(Z)).numpy(), task.lo, task.hi, n=2 ** 14, seed=0)
    assert np.abs(r.total[0] - t.total).max() < 0.03
    assert np.abs(r.first[0] - t.first).max() < 0.03


def test_sample_noise_only_on_noisy_task():
    X, y = TASKS["friedman1"].sample(200, 0)
    Xn, yn = TASKS["friedman1_noisy"].sample(200, 0)
    assert torch.equal(X, Xn)
    assert torch.allclose(y, TASKS["friedman1"].fn(X)) and not torch.allclose(yn, y)
