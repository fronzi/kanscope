"""Exact Sobol indices: analytic cases, cross-method agreement, invariance, measures, fallbacks."""

import itertools

import numpy as np
import pytest
import torch

import kanscope as kl


def U(n, d, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(n, d, generator=g) * 2 - 1


def _square_of_sum(units):
    """[2, len(units), 1] Legendre K=4 model with hidden u_q = a_q.x and output sum_q w_q u_q^2 (exact)."""
    H = len(units)
    m = kl.KAN([2, H, 1], K=4, hidden_domain=(-2, 2))
    with torch.no_grad():
        for L in m.layers:
            L.coef.zero_()
            L.bias.zero_()
        for q, (a, w) in enumerate(units):
            m.layers[0].coef[q, :, 1] = torch.tensor(a, dtype=torch.float64)    # P1(x) = x
            # w * u^2 with t = u / 2: 4 w t^2 = w (8/3 P2(t) + 4/3)
            m.layers[1].coef[0, q, 2] = 8 * w / 3
            m.layers[1].coef[0, q, 0] = 4 * w / 3
    return m


def test_analytic_square_of_sum():
    """f = (x1 + x2)^2, x ~ U(-1,1)^2: S_i = 1/7, S_Ti = 6/7, S_12 = 5/7, Var f = 28/45."""
    m = _square_of_sum([((1.0, 1.0), 1.0)])
    X = U(50, 2)
    assert float((m(X)[:, 0] - X.sum(1) ** 2).abs().max()) < 1e-13
    r = kl.sobol(m)
    assert r.method == "moments" and r.exact
    assert np.allclose(r.first, 1 / 7, atol=1e-13) and np.allclose(r.total, 6 / 7, atol=1e-13)
    assert abs(r.second[0, 0, 1] - 5 / 7) < 1e-13 and abs(r.variance[0] - 28 / 45) < 1e-13


def test_same_function_different_units_same_indices():
    """Waring: (x1+x2)^2 + (x1-x2)^2 = 2 x1^2 + 2 x2^2. Different hidden units, same f, same Sobol indices,
    different variance shares (shares are parametrisation-level, Sobol indices are function-level)."""
    a = _square_of_sum([((1.0, 1.0), 1.0), ((1.0, -1.0), 1.0)])
    b = _square_of_sum([((1.0, 0.0), 2.0), ((0.0, 1.0), 2.0)])
    X = U(400, 2)
    assert float((a(X) - b(X)).abs().max()) < 1e-13
    ra, rb = kl.sobol(a), kl.sobol(b)
    assert np.allclose(ra.first, rb.first, atol=1e-13) and np.allclose(ra.total, rb.total, atol=1e-13)
    assert np.allclose(ra.first, 0.5, atol=1e-13) and np.allclose(ra.second, 0, atol=1e-13)
    sa, sb = kl.variance_shares(a, X)[0], kl.variance_shares(b, X)[0]
    assert float((sa - sb).abs().max()) > 0.1


@pytest.mark.parametrize("widths,K", [([3, 3, 1], 8), ([2, 4, 2], 5), ([4, 3, 1], 6)])
def test_closed_form_matches_tensor_quadrature(widths, K):
    m = kl.KAN(widths, K=K, init_scale=0.5, seed=1, hidden_domain=(-4, 4))
    a, b = kl.sobol(m), kl.sobol(m, method="quadrature")
    assert a.method == "moments" and b.method == "quadrature" and a.exact and b.exact
    for x, y in ((a.first, b.first), (a.total, b.total), (a.second, b.second), (a.variance, b.variance),
                 (a.mean, b.mean)):
        assert np.allclose(x, y, rtol=1e-10, atol=1e-12)


def test_empirical_measure_matches_brute_force_product_grid():
    m = kl.KAN([3, 3, 1], K=6, init_scale=0.5, seed=2, hidden_domain=(-4, 4))
    X = U(12, 3) ** 3
    r = kl.sobol(m, X, measure="empirical")
    grid = torch.tensor(list(itertools.product(*[X[:, i].tolist() for i in range(3)])))
    F = m(grid).detach().numpy()[:, 0].reshape(12, 12, 12)
    V = F.var()
    S1 = [np.var(F.mean(axis=tuple(k for k in range(3) if k != i))) / V for i in range(3)]
    ST = [1 - np.var(F.mean(axis=i)) / V for i in range(3)]
    assert np.allclose(r.first[0], S1, atol=1e-12) and np.allclose(r.total[0], ST, atol=1e-12)


def test_gauge_invariance():
    m = kl.KAN([3, 3, 2], K=6, init_scale=0.5, seed=4, hidden_domain=(-5, 5))
    X = U(500, 3)
    r0 = kl.sobol(m)
    r1 = kl.sobol(kl.random_gauge(m, torch.Generator().manual_seed(0)))
    r2 = kl.sobol(kl.canonicalize(m, X)[0])
    for r in (r1, r2):
        assert r.exact
        assert np.allclose(r.first, r0.first, atol=1e-10) and np.allclose(r.total, r0.total, atol=1e-10)


def test_depth_one_is_additive():
    m = kl.KAN([4, 2], K=6, init_scale=0.5, seed=0)
    r = kl.sobol(m)
    assert r.method == "additive" and r.exact
    assert np.allclose(r.first.sum(1), 1) and np.allclose(r.first, r.total)


def test_clamping_falls_back_to_estimate():
    m = kl.KAN([2, 2, 1], K=5, init_scale=0.7, seed=3, hidden_domain=(-0.2, 0.2))
    r = kl.sobol(m)
    assert r.method == "mc" and not r.exact and r.ci is not None
    assert any("clamping" in w for w in r.warnings)


def test_depth_three_quadrature_agrees_with_mc():
    m = kl.KAN([2, 2, 2, 1], K=4, init_scale=0.5, seed=3, hidden_domain=(-4, 4))
    q = kl.sobol(m)
    c = kl.sobol(m, method="mc", n_mc=2 ** 14)
    assert q.method == "quadrature" and q.exact
    lo, hi = c.ci["total"]
    assert np.all(q.total >= lo - 0.01) and np.all(q.total <= hi + 0.01)


def test_closed_index_of_all_inputs_is_one():
    m = kl.KAN([3, 2, 1], K=5, init_scale=0.5, seed=0, hidden_domain=(-4, 4))
    assert np.allclose(kl.closed_index(m, [0, 1, 2]), 1.0)
    r = kl.sobol(m)
    assert np.allclose(kl.closed_index(m, [1]), r.first[:, 1])


def test_plot_sobol_both_themes_pass_qa():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from kanscope import viz
    m = kl.KAN([3, 3, 1], K=6, init_scale=0.5, seed=1, hidden_domain=(-4, 4))
    for rep in (kl.sobol(m), kl.sobol(m, method="mc", n_mc=2 ** 12)):
        for th in ("editorial", "modern"):
            with viz.theme(th):
                fig = viz.plot_sobol(rep, reference={"first": rep.first[0], "total": rep.total[0]})
                assert viz.check_figure(fig) == []
                plt.close(fig)


def test_support_ranges_bound_the_box_and_fit_with_support_gives_exact_indices():
    from kanscope.benchmarks import TASKS
    t = TASKS["additive"]
    box = (torch.as_tensor(t.lo), torch.as_tensor(t.hi))
    m = kl.KAN([t.d, 3, 1], K=6, seed=0, domain=box, init_scale=0.5)
    lo1, hi1 = m.support_ranges(*box)[1]
    Z = box[0] + torch.rand(20000, t.d) * (box[1] - box[0])
    h = m.activations(Z)[1]
    assert bool((h >= lo1 - 1e-9).all() and (h <= hi1 + 1e-9).all())
    X, y = t.sample(800, 0)
    kl.fit(m, X, (y - y.mean()) / y.std(), steps=400, support=box)
    r = kl.sobol(m, second_order=False)
    assert r.method == "moments" and r.exact


def test_dependent_indices_match_gaussian_linear_truth():
    """x ~ N(0, S), f = beta.x: Var(E[f|x_i]) = (S beta)_i^2 / S_ii, E[Var(f|x_-i)] = beta_i^2 / (S^-1)_ii."""
    rng = np.random.default_rng(0)
    S = np.array([[1, .6, .3], [.6, 1, .5], [.3, .5, 1.]])
    beta = np.array([1., 0.5, -1.])
    X = rng.multivariate_normal(np.zeros(3), S, 4000)
    V = beta @ S @ beta
    r = kl.sobol_dependent(lambda Z: Z @ beta, X, k=30)
    assert np.abs(r.first_full - (S @ beta) ** 2 / np.diag(S) / V).max() < 0.03
    assert np.abs(r.total_ind - beta ** 2 / np.diag(np.linalg.inv(S)) / V).max() < 0.03


def test_dependent_indices_reduce_to_sobol_for_independent_inputs():
    from kanscope.benchmarks import TASKS
    t = TASKS["ishigami"]
    tr = t.truth()
    X, _ = t.sample(4000, 0)
    r = kl.sobol_dependent(lambda Z: t.fn(torch.as_tensor(Z)).numpy(), X.numpy(), k=30)
    assert np.abs(r.first_full - tr.first).max() < 0.02 and np.abs(r.total_ind - tr.total).max() < 0.02
