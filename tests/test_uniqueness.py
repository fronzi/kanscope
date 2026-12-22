"""Tests of kanscope.uniqueness against cases with a known answer (validations: nothing is fitted, except the
two training tests at the end, which are regression tests with loose bounds)."""
import numpy as np
import pytest
import torch

import kanscope as ks
from kanscope.uniqueness import exponential_distance

BOX6 = (torch.ones(6), 2 * torch.ones(6))


def sample(n, N=400, seed=0, lo=1.0, hi=2.0):
    return lo + (hi - lo) * torch.rand(N, n, generator=torch.Generator().manual_seed(seed))


# ---- analytic functions of known width ----------------------------------------------------------------------
A6 = torch.tensor([1.0, 0.7, 1.3, 0.5, 0.9, 1.1])
B6 = torch.tensor([0.6, 1.2, 0.8, 1.4, 0.5, 1.0])
C6 = torch.tensor([0.3, 0.2, 0.5, 0.4, 0.6, 0.1])


def f_m1(x):
    return torch.sin(x @ A6[: x.shape[1]])


def f_m2(x):                                    # inner functions x and x^2: (H3) holds; outer exp and cube: (H2)
    n = x.shape[1]
    return torch.exp(0.3 * (x @ A6[:n])) + ((x ** 2) @ B6[:n]) ** 3 / 50


def f_m3(x):
    return f_m2(x) + torch.sin((x ** 3) @ C6[: x.shape[1]])


def f_additive(x):
    return torch.sin(x).sum(1)


# ---- 1. regime ----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("widths, regime, unique, width_ok", [
    ([4, 2, 1], "unique", True, True), ([5, 2, 1], "unique", True, True), ([6, 3, 1], "unique", True, True),
    ([3, 2, 1], "sharp-failure", False, True), ([5, 3, 1], "sharp-failure", False, True),
    ([2, 2, 1], "width-undetermined", False, False), ([4, 3, 1], "width-undetermined", False, False),
    ([2, 3, 1], "not-treated", False, False), ([3, 1, 1], "one-node", True, True), ([1, 1, 1], "not-treated", False, False),
    ([4, 2, 2], "no-theorem", False, False), ([4, 2, 2, 1], "no-theorem", False, False)])
def test_regime_table(widths, regime, unique, width_ok):
    r = ks.uniqueness_regime(widths)
    assert (r.regime, r.unique, r.width_determined) == (regime, unique, width_ok)
    assert str(widths) in r.summary()


def test_regime_threshold_is_2m():
    for m in range(2, 8):
        assert ks.uniqueness_regime([2 * m, m, 1]).unique and not ks.uniqueness_regime([2 * m - 1, m, 1]).unique


# ---- 2. Hessian and width -----------------------------------------------------------------------------------
def test_mixed_hessian_matches_closed_form():
    X = sample(4, 50)
    a = A6[:4]
    H = ks.mixed_hessian(f_m1, X)
    exact = -torch.sin(X @ a)[:, None, None] * torch.outer(a, a)
    assert torch.allclose(H, exact, rtol=1e-12, atol=1e-13)


@pytest.mark.parametrize("fn, n, width", [(f_additive, 4, 0), (f_m1, 4, 1), (f_m2, 4, 2), (f_m1, 6, 1), (f_m2, 6, 2),
                                          (f_m3, 6, 3)])
def test_detect_width_exact_functions(fn, n, width):
    rep = ks.detect_width(fn, sample(n))
    assert rep.width == width == rep.max_rank
    assert rep.saturated == (width == n // 2)
    if width < n // 2:                          # the first discarded singular value is at round-off level
        rel = rep.singular_values[..., width] / rep.singular_values[..., 0].clip(1e-300)
        assert rel.max() < 1e-10 or width == 0
    assert "width" in rep.summary()


def test_detect_width_small_blocks_give_a_lower_bound():
    rep = ks.detect_width(f_m3, sample(6), block=2)
    assert rep.width == 2 and rep.saturated          # true width 3: blocks of size 2 cannot show it


def test_two_node_formula_of_width_one():
    """x1 x2 + (1 + x1)(1 + x2) = (1 + 2 x1)(1 + 2 x2) / 2 + 1/2: two nodes written, one needed."""
    two = lambda x: torch.exp(torch.log(x[:, 0]) + torch.log(x[:, 1])) + torch.exp(torch.log1p(x[:, 0]) + torch.log1p(x[:, 1]))
    one = lambda x: 0.5 * torch.exp(torch.log1p(2 * x[:, 0]) + torch.log1p(2 * x[:, 1])) + 0.5
    X = sample(2)
    assert torch.allclose(two(X), one(X), rtol=1e-13)
    assert ks.detect_width(two, X).width == 1


def test_detect_width_noise_rule():
    X = sample(6)
    rep = ks.detect_width(f_m2, X)
    s2, s3 = np.median(rep.singular_values[..., 1]), rep.singular_values[..., 2].max()
    assert ks.detect_width(f_m2, X, noise=10 * s3 + 1e-12).width == 2
    assert ks.detect_width(f_m2, X, noise=s2 * 10).width < 2          # a noise level above the second node hides it


def random_kan(widths, seed=0):
    m = ks.KAN(widths, K=6, seed=seed, domain=(1.0, 2.0), init_scale=1.0)
    X = sample(widths[0], 600, seed=seed + 10)
    lo, hi = torch.ones(widths[0]), 2 * torch.ones(widths[0])
    m.refresh_domains(X, 0.25, support=(lo, hi))
    return m, X


def test_detect_width_of_a_kan_is_its_number_of_nodes():
    m, X = random_kan([6, 2, 1])
    assert ks.detect_width(m, X).width == 2
    m, X = random_kan([6, 3, 1], seed=1)
    rep = ks.detect_width(m, X)
    assert rep.width == 3 and rep.saturated


# ---- 3. hypotheses ------------------------------------------------------------------------------------------
def test_hypotheses_hold_for_a_generic_network_and_are_gauge_invariant():
    m, X = random_kan([4, 2, 1])
    r = ks.check_hypotheses(m, X)
    assert r.analytic and r.h2 and r.h2_weak and r.h3 and r.supported
    g = ks.random_gauge(m, torch.Generator().manual_seed(3))
    assert torch.allclose(g(X), m(X), atol=1e-9)
    r2 = ks.check_hypotheses(g, X)
    perm = np.argsort(r.node_share), np.argsort(r2.node_share)
    for a in ("not_affine", "not_quadratic", "exponential", "node_share"):
        assert np.allclose(getattr(r, a)[perm[0]], getattr(r2, a)[perm[1]], rtol=1e-6, atol=1e-9), a
    assert np.allclose(r.independence, r2.independence, rtol=1e-6, atol=1e-9)


def test_h3_fails_for_proportional_inner_functions():
    m, X = random_kan([4, 2, 1])
    with torch.no_grad():
        m.layers[0].coef[1, 2, :] = 3.0 * m.layers[0].coef[0, 2, :]
        m.layers[0].coef[1, 2, 0] += 0.7                       # a constant does not restore independence
    r = ks.check_hypotheses(m, X)
    assert r.independence[2] < 1e-12 and not r.h3 and not r.supported
    assert (np.delete(r.independence, 2) > 1e-3).all()


def test_h2_fails_for_quadratic_and_affine_outer_functions():
    m, X = random_kan([4, 2, 1])
    with torch.no_grad():
        m.layers[1].coef[0, 0, 3:] = 0.0                       # Legendre: degree <= 2
    r = ks.check_hypotheses(m, X)
    assert r.not_quadratic[0] < 1e-10 and r.not_affine[0] > 1e-3 and not r.h2 and r.h2_weak
    assert any("exactly one outer function is quadratic" in n for n in r.notes)
    with torch.no_grad():
        m.layers[1].coef[0, 0, 2:] = 0.0
    r = ks.check_hypotheses(m, X)
    assert r.not_affine[0] < 1e-10 and not r.h2_weak


def test_exponential_distance():
    t = torch.linspace(-1, 2, 200)
    assert exponential_distance(1.7 * 0.8 * torch.exp(0.8 * t), 1.7 * 0.64 * torch.exp(0.8 * t)) < 1e-12
    assert exponential_distance(3 * t ** 2, 6 * t) > 0.1
    assert np.isnan(exponential_distance(torch.ones(5), torch.zeros(5)))


def test_hypotheses_need_two_layers_one_output():
    with pytest.raises(ValueError):
        ks.check_hypotheses(ks.KAN([3, 2, 2, 1], seed=0), sample(3))


def test_local_identifiability_names_the_global_regime():
    for widths, word in (([4, 2, 1], "unique up to gauge"), ([3, 2, 1], "inequivalent")):
        m, X = random_kan(widths)
        r = ks.local_identifiability(m, X)
        if r.excess == 0 and not r.gauge_broken:
            assert any(w.startswith("global") and word in w for w in r.warnings)


# ---- 4. Sobolev fit and distillation (regression tests) ------------------------------------------------------
def test_fit_with_zero_sobolev_weight_is_the_plain_fit():
    X = sample(4, 300)
    y, dy = f_m2(X), torch.zeros(300, 4)
    h0 = ks.fit(ks.KAN([4, 2, 1], K=5, seed=0, domain=(1.0, 2.0)), X, y, steps=40)
    h1 = ks.fit(ks.KAN([4, 2, 1], K=5, seed=0, domain=(1.0, 2.0)), X, y, steps=40, dy=dy, sobolev=0.0)
    assert list(h0) == list(h1)
    with pytest.raises(ValueError):
        ks.fit(ks.KAN([4, 2, 1], seed=0), X, y, steps=1, dy=dy[:, :3])


def test_sobolev_fit_improves_the_gradient():
    X, Xt = sample(4, 400), sample(4, 400, seed=5)
    grad = lambda Z: torch.autograd.functional.jacobian(lambda z: f_m2(z).sum(), Z)
    mu, sd = f_m2(X).mean(), f_m2(X).std()                     # standardised target, as distill does
    y, dy, dyt = (f_m2(X) - mu) / sd, grad(X) / sd, grad(Xt) / sd
    err = []
    for kw in ({}, {"dy": dy}):
        m = ks.KAN([4, 2, 1], K=6, seed=0, domain=(1.0, 2.0))
        ks.fit(m, X, y, steps=600, **kw)
        Z = Xt.clone().requires_grad_(True)
        (g,) = torch.autograd.grad(m(Z).sum(), Z)
        err.append(float((g - dyt).pow(2).mean().sqrt() / dyt.pow(2).mean().sqrt()))
    assert err[1] < err[0], err
    print('gradient error, values only vs Sobolev:', err)


def test_distill_reports_every_restart():
    X = sample(4, 500)
    student, rep = ks.distill(f_m2, 2, X, seeds=(0, 1), steps=1500, K=6)
    assert student.widths == [4, 2, 1] and len(rep.value_error) == len(rep.gradient_error) == 2
    assert rep.best == int(np.argmin(rep.value_error)) and rep.regime.unique
    assert min(rep.value_error) < 0.05
    assert "seed 0" in rep.summary()
    Xt = sample(4, 300, seed=9)                                # the returned student is in the units of the teacher
    assert float((student(Xt)[:, 0] - f_m2(Xt)).pow(2).mean().sqrt() / f_m2(Xt).std()) < 0.05


# ---- 5. outside the scope of the theorems --------------------------------------------------------------------
def test_bspline_network_is_reported_as_not_analytic():
    m = ks.KAN([4, 2, 1], basis="bspline", grid=6, order=3, seed=0, domain=(1.0, 2.0))
    X = sample(4, 600)
    m.refresh_domains(X, 0.25, support=(torch.ones(4), 2 * torch.ones(4)))
    r = ks.check_hypotheses(m, X)
    assert not r.analytic and not r.supported
    assert any("B-spline" in n for n in r.notes)


def test_clamped_network_is_reported_as_not_analytic():
    m = ks.KAN([4, 2, 1], K=6, seed=0, domain=(1.0, 2.0), init_scale=1.0, hidden_domain=(-0.01, 0.01))
    r = ks.check_hypotheses(m, sample(4))
    assert r.clamped > 0 and not r.analytic and not r.supported


@pytest.mark.parametrize("widths", [[4, 2, 2], [4, 2, 2, 1], [4, 1]])
def test_functions_for_two_layers_refuse_other_architectures(widths):
    m = ks.KAN(widths, seed=0, domain=(1.0, 2.0))
    assert ks.uniqueness_regime(widths).regime == "no-theorem"
    with pytest.raises(ValueError):
        ks.check_hypotheses(m, sample(4))


def test_detect_width_accepts_any_scalar_function_but_not_bad_blocks():
    deep = ks.KAN([4, 2, 2, 1], K=5, seed=0, domain=(1.0, 2.0))
    rep = ks.detect_width(deep, sample(4))                   # a rank of mixed derivatives, no claim about depth
    assert 0 <= rep.width <= 2
    with pytest.raises(ValueError):
        ks.detect_width(f_m1, sample(4), block=3)
    with pytest.raises(ValueError):
        ks.detect_width(f_m1, sample(1, 50))


def test_sobolev_fit_refuses_several_outputs_and_custom_losses():
    X = sample(4, 50)
    with pytest.raises(ValueError):
        ks.fit(ks.KAN([4, 2, 2], seed=0), X, torch.zeros(50, 2), steps=1, dy=torch.zeros(50, 4))
    with pytest.raises(ValueError):
        ks.fit(ks.KAN([4, 2, 1], seed=0), X, torch.zeros(50), steps=1, dy=torch.zeros(50, 4), loss=lambda a, b: (a - b).abs().mean())
    with pytest.raises(ValueError):
        ks.fit(ks.KAN([4, 2, 1], seed=0), X, torch.zeros(50), steps=1, dy=torch.zeros(50, 4), sobolev=-1.0)
