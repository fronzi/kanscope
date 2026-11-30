import matplotlib
matplotlib.use("Agg")
import numpy as np
import torch

import kanscope as kl
from kanscope import viz


def U(n, d, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(n, d, generator=g) * 2 - 1


def _copies(m, k, seed):
    g = torch.Generator().manual_seed(seed)
    return [kl.random_gauge(m, g) for _ in range(k)]


def test_gauge_copies_form_one_basin():
    m = kl.KAN([3, 3, 1], K=5, init_scale=0.5, seed=0)
    X = U(600, 3)
    rep = kl.basins([m] + _copies(m, 4, 1), X)
    assert rep.n_basins == 1 and rep.basins[0].size == 5
    assert rep.distance.max() < 1e-8
    assert rep.cut_range[1] == np.inf
    assert all(np.allclose(s, 0, atol=1e-8) for s in rep.basins[0].shares_std)


def test_two_distinct_models_give_two_basins_with_their_own_explanations():
    a = kl.KAN([3, 3, 1], K=5, init_scale=0.5, seed=0)
    b = kl.KAN([3, 3, 1], K=5, init_scale=0.5, seed=7)
    X = U(600, 3)
    ms = [a] + _copies(a, 2, 1) + [b] + _copies(b, 1, 2)
    rep = kl.basins(ms, X, names=list("aaabb"))
    assert rep.n_basins == 2
    assert [bs.size for bs in rep.basins] == [3, 2]
    assert rep.basins[0].members == [0, 1, 2] and rep.basins[1].members == [3, 4]
    lo, hi = rep.cut_range
    assert lo < 1e-8 and hi > 0.05
    for bs, ref in zip(rep.basins, (a, b)):
        assert np.allclose(bs.importance_mean, kl.input_importance(ref, X).numpy(), atol=1e-8)
        assert bs.within_max_d < 1e-8
    assert "2 basins" in rep.summary()


def _ritt(inner, outer):
    m = kl.KAN([1, 1, 1], basis="chebyshev", K=4, hidden_domain=(-1, 1))
    with torch.no_grad():
        for L, deg in ((m.layers[0], inner), (m.layers[1], outer)):
            L.coef.zero_()
            L.bias.zero_()
            L.coef[0, 0, deg] = 1.0
    return m


def test_same_function_different_explanations_are_separate_basins():
    X = U(800, 1) * 0.999
    a, b = _ritt(2, 3), _ritt(3, 2)                       # T3(T2) = T2(T3) = T6
    ms = [a] + _copies(a, 1, 3) + [b] + _copies(b, 1, 4)
    rep = kl.basins(ms, X, X_test=X, y_test=a(X))
    assert rep.n_basins == 2 and sorted(bs.size for bs in rep.basins) == [2, 2]
    assert max(max(bs.errors) for bs in rep.basins) < 1e-12   # identical function, different explanation


def test_plot_basins_both_themes_pass_qa():
    a = kl.KAN([3, 3, 1], K=5, init_scale=0.5, seed=0)
    b = kl.KAN([3, 3, 1], K=5, init_scale=0.5, seed=7)
    X = U(600, 3)
    rep = kl.basins([a] + _copies(a, 2, 1) + [b], X, X_test=X, y_test=a(X))
    for th in ("editorial", "modern"):
        with viz.theme(th):
            fig = viz.plot_basins(rep)
            assert viz.check_figure(fig) == []
            matplotlib.pyplot.close(fig)
