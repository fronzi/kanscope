"""Known-answer tests of the nested edge tests (kanscope.curvature)."""
import numpy as np
import torch

import kanscope as ks
from kanscope.experimental.curvature import edge_test, shape_tests
from kanscope.gauge import random_gauge

torch.set_default_dtype(torch.float64)


def _ls_model(n=400, K=6, seed=0):
    """Depth-1 model set exactly at its least-squares solution (no optimiser involved)."""
    g = torch.Generator().manual_seed(seed)
    X = torch.rand(n, 3, generator=g) * 1.9 - 0.95
    y = 0.8 * X[:, 0] + X[:, 1] ** 2 + 0.3 * torch.randn(n, generator=g)
    m = ks.KAN([3, 1], K=K, seed=0)
    L = m.layers[0]
    with torch.no_grad():
        B = L.basis(L.t(X))                                             # (n, 3, K)
        D = torch.cat([B.reshape(n, -1), torch.ones(n, 1)], 1).numpy()
        sol = np.linalg.lstsq(D, y.numpy(), rcond=None)[0]
        L.coef.copy_(torch.tensor(sol[:-1]).reshape(1, 3, K))
        L.bias.copy_(torch.tensor(sol[-1:]))
    return m, X, y, B.numpy()


def _rss(D, y):
    r = y - D @ np.linalg.lstsq(D, y, rcond=None)[0]
    return float(r @ r)


def test_depth_one_equals_classical_nested_f():
    m, X, y, B = _ls_model()
    n, _, K = B.shape
    one, yn, Xn = np.ones((n, 1)), y.numpy(), X.numpy()
    full = np.column_stack([B[:, 0], B[:, 1], B[:, 2], one])
    p = np.linalg.matrix_rank(full)
    assert p == 1 + 3 * (K - 1)
    rss1 = _rss(full, yn)
    lp, T = shape_tests(m, X, y)
    assert abs(lp.p_eff - p) < 1e-3
    for i in range(3):
        others = [B[:, k] for k in range(3) if k != i]
        f_lin = ((_rss(np.column_stack(others + [Xn[:, i:i + 1], one]), yn) - rss1) / (K - 2)) / (rss1 / (n - p))
        f_zero = ((_rss(np.column_stack(others + [one]), yn) - rss1) / (K - 1)) / (rss1 / (n - p))
        t = T[(0, 0, i)]
        assert t.df_linear == K - 2 and t.df_zero == K - 1 and t.linear_fit_residual < 1e-10
        assert abs(t.f_linear - f_lin) < 1e-3 * max(1.0, f_lin), (i, t.f_linear, f_lin)
        assert abs(t.f_zero - f_zero) < 1e-3 * max(1.0, f_zero), (i, t.f_zero, f_zero)
    assert [T[(0, 0, i)].label for i in range(3)] == ["linear", "nonlinear", "absent"]


def test_size_is_exact_for_depth_one():
    """Under H0 the p-values of an exact F test are uniform: 200 least-squares models, level 0.05."""
    rej_lin = rej_zero = 0
    for s in range(200):
        m, X, y, _ = _ls_model(n=150, K=5, seed=100 + s)
        _, T = shape_tests(m, X, y, edges=[(0, 0, 0), (0, 0, 2)])
        rej_lin += T[(0, 0, 0)].p_linear < 0.05          # input 0 is truly linear
        rej_zero += T[(0, 0, 2)].p_zero < 0.05           # input 2 is truly absent
    # binomial(200, 0.05): mean 10, sd 3.1; accept 2..19 (about 3 sd)
    assert 2 <= rej_lin <= 19 and 2 <= rej_zero <= 19, (rej_lin, rej_zero)


def test_gauge_invariance_of_the_tests():
    g = torch.Generator().manual_seed(3)
    X = torch.rand(300, 3, generator=g) * 2 - 1
    y = torch.tanh(X[:, 0] + X[:, 1] ** 2) + 0.2 * torch.randn(300, generator=g)
    m = ks.KAN([3, 1, 1], K=5, seed=1)
    ks.fit(m, X, y, steps=300, lr=1e-2)
    _, T = shape_tests(m, X, y)
    gen = torch.Generator().manual_seed(0)
    for _ in range(5):
        mg = random_gauge(m, gen)
        assert float((mg(X) - m(X)).abs().max()) < 1e-9
        _, Tg = shape_tests(mg, X, y)
        for e in T:
            for k in ("f_zero", "f_linear"):
                a, b = getattr(T[e], k), getattr(Tg[e], k)
                assert abs(a - b) < 1e-5 * max(1.0, abs(a)), (e, k, a, b)


def test_edge_test_matches_shape_tests():
    m, X, y, _ = _ls_model()
    lp, T = shape_tests(m, X, y, alpha=0.01)
    t = edge_test(lp, 0, 0, 1, alpha=0.01)
    assert t.f_linear == T[(0, 0, 1)].f_linear and t.alpha == 0.01
