"""Known-answer tests of the function-level penalty, consensus alignment and the explanation report."""
import numpy as np
import pytest
import torch

import kanscope as ks
from kanscope.alignment import _edges, edge_distance
from kanscope.gauge import affine_node, permute_nodes, random_gauge
from kanscope.regularise import FunctionPenalty, hidden_clamped_fraction

torch.set_default_dtype(torch.float64)


def make(widths=(4, 3, 1), seed=0, n=300, K=6):
    X = torch.rand(n, widths[0], generator=torch.Generator().manual_seed(1)) * 2 - 1
    m = ks.KAN(list(widths), K=K, seed=seed)
    m.refresh_domains(X, 0.25)
    return m, X


@pytest.mark.parametrize("w", [(4, 1, 1), (4, 3, 1), (4, 2, 2)])
def test_penalty_is_gauge_invariant(w):
    m, X = make(w)
    ref, pen = FunctionPenalty(m).terms(m, X), FunctionPenalty(m)
    old = lambda q: sum(float(torch.einsum("jik,kl,jil->ji", L.coef, ks.curvature_matrix(L.basis), L.coef).mean()) for L in q.layers)
    gen, moved = torch.Generator().manual_seed(0), 0.0
    for _ in range(20):
        g = random_gauge(m, gen)
        assert float((g(X) - m(X)).abs().max()) < 1e-10
        for a, b in zip(pen.terms(g, X), ref):
            assert abs(float(a / b) - 1) < 1e-10
        moved = max(moved, abs(old(g) / old(m) - 1))
    assert moved > 0.1                                        # the coefficient penalty is not invariant (the control)


@pytest.mark.parametrize("w", [(4, 1), (4, 3, 1)])
def test_slope_matches_autograd(w):
    m, X = make(w)
    Z = X.clone().requires_grad_(True)
    g, = torch.autograd.grad(m(Z).sum(), Z)
    assert abs(float(FunctionPenalty(m).terms(m, X)[0]) / float((g ** 2).mean(0).sum()) - 1) < 1e-10


def test_curvature_known_answer():
    """f = 3 * P_2(x): phi'' = 9, integral of 81 over [-1, 1] = 162; slope E[(9x)^2] = 81 E[x^2]."""
    m = ks.KAN([1, 1], K=3, seed=0)
    with torch.no_grad():
        m.layers[0].coef.zero_(); m.layers[0].coef[0, 0, :] = torch.tensor([0.0, 0.0, 3.0])
    X = torch.linspace(-1, 1, 101)[:, None]
    s, c = FunctionPenalty(m).terms(m, X)
    B = m.layers[0].basis(torch.tensor([0.5]))[0]
    scale = float(B[2]) / (1.5 * 0.25 - 0.5)                  # basis normalisation relative to P_2
    assert abs(float(c) / (162 * scale ** 2) - 1) < 1e-10
    assert abs(float(s) / (81 * scale ** 2 * float((X ** 2).mean())) - 1) < 1e-10


def test_outer_curvature_matches_autograd():
    m, X = make((4, 3, 1))
    L, N = m.layers
    H = L(X).detach().requires_grad_(True)
    E = N.edges(H)[:, 0]
    g, = torch.autograd.grad(E.sum(), H, create_graph=True)
    g2, = torch.autograd.grad(g.sum(), H)
    s2 = H.var(0, unbiased=False)
    first = torch.einsum("jik,kl,jil->j", L.coef, ks.curvature_matrix(L.basis), L.coef)
    want = (E.var(0, unbiased=False) * first / s2).sum() + (s2 ** 2 * (g2 ** 2).mean(0)).sum()
    assert abs(float(FunctionPenalty(m).terms(m, X)[1] / want) - 1) < 1e-9


def test_large_curvature_gives_linear_depth1():
    X = torch.rand(400, 3, generator=torch.Generator().manual_seed(2)) * 2 - 1
    y = X @ torch.tensor([1.0, -0.5, 0.2]) + 0.8 * X[:, 0] ** 2
    m = ks.KAN([3, 1], K=5, seed=0)
    ks.fit(m, X, y, steps=3000, lr=1e-2, curvature=1e3)
    A = torch.cat([torch.ones(400, 1), X], 1)
    lin = A @ torch.linalg.lstsq(A, y[:, None]).solution
    assert float((m(X) - lin).abs().max()) < 0.02


def test_bspline_is_refused():
    with pytest.raises(NotImplementedError):
        FunctionPenalty(ks.KAN([2, 1], basis="bspline", grid=3, order=3))


@pytest.mark.parametrize("w", [(4, 1, 1), (4, 3, 1), (4, 1)])
def test_consensus_recovers_planted_gauge(w):
    m, X = make(w)
    gen = torch.Generator().manual_seed(3)
    ms = [random_gauge(m, gen) for _ in range(6)]
    if len(w) == 3 and w[1] > 1:
        for q, p in zip(ms, ([1, 2, 0], [2, 0, 1], [0, 2, 1], [1, 0, 2], [2, 1, 0], [0, 1, 2])):
            permute_nodes(q, 0, torch.tensor(p))
    out, Es, it, ok = ks.consensus_align(ms, X)
    assert ok
    for q, a, E in zip(ms, out, Es):
        assert float((q(X) - a(X)).abs().max()) < 1e-9        # functions unchanged
        assert edge_distance(_edges(a, X), E) < 1e-9          # returned models carry the returned edges
        assert edge_distance(E, Es[0]) < 1e-8


def test_consensus_undoes_order_disagreement():
    """Near-tied nodes: canonical order may differ between models; consensus must not be worse than canonical."""
    base, X = make((4, 3, 1), seed=5)
    ms = []
    for s in range(8):
        q = ks.KAN([4, 3, 1], K=6, seed=5); q.load_state_dict(base.state_dict())
        with torch.no_grad():
            q.layers[1].coef *= 1 + 0.4 * torch.randn(q.layers[1].coef.shape, generator=torch.Generator().manual_seed(s))
        ms.append(q)
    rep = ks.explanation_report(ms, X)
    assert rep.d_aligned <= rep.d_canonical + 1e-9


def test_report_flags():
    m, X = make((4, 3, 1), K=3)
    cert = ks.architecture_certificate([4, 3, 1], 3)
    rep = ks.explanation_report([m, random_gauge(m, torch.Generator().manual_seed(0))], X, cert)
    assert rep.excess == 3 and any("excess 3" in w for w in rep.warnings())
    assert rep.d_aligned < 1e-8 < rep.d_raw and rep.delta_f < 1e-9
    m.layers[1].set_domain(-1e-3, 1e-3)
    assert hidden_clamped_fraction(m, X) > 0.5
    assert any("clamped" in w for w in ks.explanation_report([m, m], X, cert).warnings())


def _toy(n=800, seed=7, null=False):
    g = torch.Generator().manual_seed(seed)
    X = torch.rand(n, 5, generator=g) * 2 - 1
    f = X[:, 0] - 0.5 * X[:, 1] + 0.8 * X[:, 2] ** 2 + 0.5 * torch.sin(2 * X[:, 3])           # x5 absent
    return X, (0 * f if null else f) + 0.3 * torch.randn(n, generator=g)


def test_input_scores_are_gauge_invariant():
    m, X = make((4, 3, 1))
    ref = ks.input_scores(m, X)
    for k in range(5):
        assert np.allclose(ks.input_scores(random_gauge(m, torch.Generator().manual_seed(k)), X), ref, rtol=1e-9)


@pytest.mark.parametrize("w", [(5, 1), (5, 3, 1)])
def test_refit_study_separates_present_from_absent_inputs(w):
    X, y = _toy()
    st = ks.refit_study(list(w), X, y, n_refits=8, block=7, steps=600, smooth=1e-3)
    assert (st.above_null[:4] >= 0.9).all() and st.above_null[4] <= 0.5
    assert st.labels()[:4] == ["above null"] * 4 and st.shadow.shape == (8, 5)


def test_refit_study_on_pure_noise_is_at_chance():
    X, y = _toy(null=True)
    st = ks.refit_study([5, 1], X, y, n_refits=12, steps=400, smooth=1e-3)
    assert st.above_null.mean() < 0.45                           # expectation 1/6 per input
    assert "above null" not in st.labels()


def test_report_says_repetition_is_not_relevance():
    m, X = make((4, 3, 1))
    assert any("not relevance" in w for w in ks.explanation_report([m, m], X).warnings())


def test_conditional_shadows_for_correlated_inputs():
    """x5 is absent from the truth but correlated 0.8 with the relevant x1."""
    g = torch.Generator().manual_seed(8)
    X = torch.randn(800, 5, generator=g)
    X[:, 4] = 0.8 * X[:, 0] + 0.6 * X[:, 4]
    y = X[:, 0] - 0.5 * X[:, 1] + 0.4 * X[:, 2] ** 2 + 0.5 * torch.sin(2 * X[:, 3]) + 0.3 * torch.randn(800, generator=g)
    st = ks.refit_study([5, 3, 1], X, y, n_refits=10, block=7, conditional=True, steps=600, smooth=1e-3)
    assert (st.above_null[:4] >= 0.9).all()                      # each input against its own shadow; chance level 1/2
    assert st.labels()[4] != "above null"
