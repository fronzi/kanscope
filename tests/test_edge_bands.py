"""Known-answer tests of the canonical-gauge bands, LaplacePosterior.edge(gauge="canonical")."""
import copy

import numpy as np
import pytest
import torch

import kanscope as ks
from kanscope.identifiability import gauge_basis

torch.set_default_dtype(torch.float64)
U = np.linspace(-1.2, 1.2, 25)


def fitted(widths=(4, 1, 1), n=600, K=6, seed=0, steps=400):
    g = torch.Generator().manual_seed(seed)
    X = torch.rand(n, widths[0], generator=g) * 2 - 1
    y = torch.tanh(1.5 * (X[:, 0] ** 2 + 0.7 * X[:, 1] + 0.5 * torch.sin(2 * X[:, 2])) - 0.5) + 0.2 * torch.randn(n, generator=g)
    m = ks.KAN(list(widths), K=K, seed=1, domain=(-1.05, 1.05))
    ks.fit(m, X, y, steps=steps, lr=1e-2, refresh_until=0.85)
    return m, X, y


def test_default_is_unchanged_and_mean_agrees():
    m, X, y = fitted()
    lp = ks.laplace_posterior(m, X, y)
    x = np.linspace(-0.9, 0.9, 30)
    for e in [(0, 0, 0), (0, 0, 3), (1, 0, 0)]:
        a, b, c = lp.edge(*e, x), lp.edge(*e, x, gauge="complement"), lp.edge(*e, x, gauge="canonical")
        c0, C0 = lp.edge_coef(*e)
        L = lp.model.layers[e[0]]
        B = L.basis(L.t(torch.tensor(x)[:, None].expand(-1, L.d_in)))[:, e[2], :].detach().numpy()
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and np.array_equal(a[0], B @ c0)
        assert np.array_equal(a[1], np.sqrt(np.maximum(np.einsum("nk,kl,nl->n", B, C0, B), 0.0)))      # formula of 0.1.1
        assert np.abs(a[0] - c[0]).max() < 1e-9
    with pytest.raises(ValueError):
        lp.edge(0, 0, 0, x, gauge="other")


def test_depth_one_equals_least_squares_band():
    g = torch.Generator().manual_seed(0)
    n, K = 500, 6
    X = torch.rand(n, 4, generator=g) * 1.9 - 0.95
    y = X[:, 0] + X[:, 1] ** 2 + 0.3 * torch.randn(n, generator=g)
    m = ks.KAN([4, 1], K=K, seed=0)
    L = m.layers[0]
    with torch.no_grad():
        B = L.basis(L.t(X)).numpy()
        D = np.c_[B.reshape(n, -1), np.ones(n)]
        s = np.linalg.lstsq(D, y.numpy(), rcond=None)[0]
        L.coef.copy_(torch.tensor(s[:-1]).reshape(1, 4, K))
        L.bias.copy_(torch.tensor(s[-1:]))
    lp = ks.laplace_posterior(m, X, y)
    s2 = float(((y.numpy() - D @ s) ** 2).sum() / (n - 4 * (K - 1) - 1))
    Ci = s2 * np.linalg.pinv(D.T @ D, rcond=1e-10)
    x = np.linspace(-0.9, 0.9, 40)
    with torch.no_grad():
        Bx = L.basis(L.t(torch.tensor(x)[:, None].expand(-1, 4))).numpy()
    for i in range(4):
        A = np.zeros((40, 4 * K + 1))
        A[:, i * K:(i + 1) * K] = Bx[:, i] - B[:, i].mean(0)
        assert np.allclose(lp.edge(0, 0, i, x, gauge="canonical")[1], np.sqrt(np.einsum("nk,kl,nl->n", A, Ci, A)), rtol=2e-3)


@pytest.mark.parametrize("widths", [(4, 1, 1), (4, 2, 1), (4, 2, 2, 1)])
def test_sd_does_not_depend_on_the_complement(widths):
    """Adding any covariance along the gauge directions must not change the band of the canonical edge."""
    m, X, y = fitted(widths, steps=150)
    lp = ks.laplace_posterior(m, X, y)
    V, _ = gauge_basis(lp.model)
    V = V.cpu().numpy()
    V = V / np.linalg.norm(V, axis=0)
    r = np.random.default_rng(0).normal(size=(V.shape[1], V.shape[1]))
    q = copy.copy(lp)
    q.cov = lp.cov + 10 * np.trace(lp.cov) / len(lp.cov) * V @ r @ r.T @ V.T
    changed = 0
    for l, L in enumerate(lp.model.layers):
        for j in range(L.d_out):
            a, b = lp.edge(l, j, 0, U * 0.7, gauge="canonical")[1], q.edge(l, j, 0, U * 0.7, gauge="canonical")[1]
            assert np.allclose(a, b, rtol=1e-4, atol=1e-9), (l, j)
            changed += not np.allclose(lp.edge(l, j, 0, U * 0.7)[1], q.edge(l, j, 0, U * 0.7)[1], rtol=1e-2)
    assert changed > 0                                                       # the released band does depend on it


def test_monte_carlo_through_the_library_canonicalisation():
    """Independent check: draw parameters, canonicalise each draw with ks.canonicalize, compare the spread of the edges."""
    m, X, y = fitted()
    lp = ks.laplace_posterior(m, X, y)
    scale, rng = 1e-3, np.random.default_rng(0)                              # small draws: the delta method is local
    w, Q = np.linalg.eigh(lp.cov)
    A = Q * np.sqrt(np.maximum(w, 0)) * scale
    th0 = torch.cat([p.detach().reshape(-1) for p in lp.model.parameters()])
    u = np.linspace(-0.8, 0.8, 9)
    draws = {e: [] for e in [(0, 0, 0), (0, 0, 1), (0, 0, 2), (1, 0, 0)]}
    for _ in range(600):
        q = copy.deepcopy(lp.model)
        torch.nn.utils.vector_to_parameters(th0 + torch.tensor(A @ rng.normal(size=len(w))), q.parameters())
        c, _ = ks.canonicalize(q, X)
        with torch.no_grad():
            for (l, j, i) in draws:
                L = c.layers[l]
                draws[l, j, i].append((L.basis(L.t(torch.tensor(u)[:, None].expand(-1, L.d_in)))[:, i] @ L.coef[j, i]).numpy())
    for e, d in draws.items():
        mc, sd = np.std(d, axis=0) / scale, lp.edge(*e, u, gauge="canonical")[1]
        assert np.allclose(mc, sd, rtol=0.12), (e, mc / sd)                  # 600 draws: relative error of an sd about 3 %


def test_canonical_coefficient_covariance_matches_the_canonical_band():
    # the band from the canonical coefficient covariance must equal the band of edge(gauge="canonical")
    import numpy as np
    import torch
    import kanscope as ks
    torch.manual_seed(0)
    X = torch.rand(600, 3, dtype=torch.float64) * 2 - 1
    f = torch.exp(torch.sin(np.pi * X[:, 0]) + X[:, 1] ** 2)
    y = f + 0.2 * f.std() * torch.randn(600, dtype=torch.float64)
    box = (-torch.ones(3, dtype=torch.float64), torch.ones(3, dtype=torch.float64))
    m = ks.KAN([3, 1, 1], K=6, seed=0, domain=box)
    ks.fit(m, X, y, steps=800, support=box)
    lp = ks.laplace_posterior(m, X, y)
    for l, i in ((0, 0), (0, 1), (1, 0)):
        L = lp.model.layers[l]
        h = lp.edge_inputs(l)[:, i]
        grid = torch.linspace(float(h.min()) * 0.95, float(h.max()) * 0.95, 9, dtype=torch.float64)
        _, sd = lp.edge(l, 0, i, grid, gauge="canonical")
        _, C = lp.edge_coef(l, 0, i, gauge="canonical")
        with torch.no_grad():
            B = L.basis(L.t(grid[:, None].expand(-1, L.d_in)))[:, i, :].numpy()
        sd_c = np.sqrt(np.maximum(np.einsum("nk,kl,nl->n", B, C, B), 0))
        assert np.allclose(sd_c, sd, rtol=1e-5, atol=1e-9 * sd.max())
    _, C0 = lp.edge_coef(0, 0, 0)                                    # default is unchanged: the plain block
    assert C0.shape == C.shape and not np.allclose(C0, lp.edge_coef(0, 0, 0, gauge="canonical")[1])
    with pytest.raises(ValueError):
        lp.edge_coef(0, 0, 0, gauge="other")


def test_laplace_posterior_reports_a_model_that_is_not_stationary():
    import numpy as np
    import torch
    import kanscope as ks
    torch.manual_seed(1)
    X = torch.rand(400, 2, dtype=torch.float64) * 2 - 1
    y = torch.sin(3 * X[:, 0]) + X[:, 1] ** 2 + 0.05 * torch.randn(400, dtype=torch.float64)
    m = ks.KAN([2, 1], K=6, seed=0)
    ks.fit(m, X, y, steps=40)
    early = ks.laplace_posterior(m, X, y)
    assert early.tangent_fraction > 0.5 and early.centre_shift > 1 and early.warnings
    ks.polish(m, X, y)
    done = ks.laplace_posterior(m, X, y)
    assert done.tangent_fraction < 1e-8 and done.centre_shift < 1e-3 and not done.warnings
