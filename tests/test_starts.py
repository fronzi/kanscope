"""Known-answer tests of the single-direction search and of stuck_check (kanscope.starts). No training is run."""
import numpy as np
import pytest
import torch

import kanscope as ks
from kanscope.gauge import random_gauge
from kanscope.experimental.starts import pursuit, stuck_check

torch.set_default_dtype(torch.float64)
W0 = np.array([0.6, 0.0, -0.5, -0.6])


def data(kind, n=1000, noise=0.5, seed=0):
    r = np.random.default_rng(seed)
    X = r.uniform(-1, 1, (n, 4)) * 1.7
    f = {"bump": np.exp(-(X @ W0) ** 2 * 2), "linear": X @ W0, "additive": X[:, 0] ** 2 + np.sin(2 * X[:, 1]),
         "null": np.zeros(n)}[kind]
    s = f.std() if f.std() > 0 else 1.0
    return X, f / s + noise * r.normal(size=n)


def additive_ls(X, y, K=6):
    """Depth-1 KAN at its least-squares solution: the best additive model."""
    m = ks.KAN([4, 1], K=K, seed=0, domain=(-1.8, 1.8))
    L, Xt = m.layers[0], torch.tensor(X)
    with torch.no_grad():
        D = np.c_[L.basis(L.t(Xt)).numpy().reshape(len(X), -1), np.ones(len(X))]
        c = np.linalg.lstsq(D, y, rcond=None)[0]
        L.coef.copy_(torch.tensor(c[:-1]).reshape(1, 4, K))
        L.bias.copy_(torch.tensor(c[-1:]))
    return m


def index_model(X, y, w, K=6):
    """[4, 1, 1] with linear inner edges along w and a least-squares outer edge."""
    m = ks.KAN([4, 1, 1], K=K, seed=0, domain=(-1.8, 1.8))
    Xt = torch.tensor(X)
    with torch.no_grad():
        L0, L1 = m.layers
        B = L0.basis(L0.t(Xt))
        L0.coef.zero_(), L0.bias.zero_()
        for i in range(4):
            L0.coef[0, i] = torch.linalg.lstsq(B[:, i], (float(w[i]) * Xt[:, i])[:, None]).solution[:, 0]
        h = L0(Xt)
        L1.set_domain(h.min(0).values - .1, h.max(0).values + .1)
        L1.coef[0, 0] = torch.linalg.lstsq(L1.basis(L1.t(h))[:, 0], torch.tensor(y)[:, None]).solution[:, 0]
        L1.bias.zero_()
    return m


def test_pursuit_finds_an_even_index():
    X, y = data("bump")
    p = pursuit(X, y)
    assert abs(np.corrcoef(X @ p.directions[0], X @ W0)[0, 1]) > 0.98
    assert np.allclose((X @ p.directions.T).std(0, ddof=1), 1.0, atol=1e-6) and (np.diff(p.mse) >= 0).all()
    assert np.allclose(pursuit(X, y).directions, p.directions)           # deterministic


def test_alarm_on_a_planted_additive_solution():
    X, y = data("bump")
    r = stuck_check(additive_ls(X, y), X, y)
    assert r.stuck and r.pursuit_mse < r.model_mse and "POSSIBLY STUCK" in r.summary()
    Xv, yv = data("bump", seed=1)
    assert stuck_check(additive_ls(X, y), X, y, val=(Xv, yv)).stuck


def test_no_alarm_on_the_right_model():
    X, y = data("bump")
    r = stuck_check(index_model(X, y, W0), X, y)
    assert not r.stuck and "no alarm" in r.summary()


@pytest.mark.parametrize("kind", ["linear", "additive", "null"])
def test_no_alarm_where_the_additive_model_is_right(kind):
    for seed in range(5):
        X, y = data(kind, seed=seed)
        assert not stuck_check(additive_ls(X, y), X, y).stuck, (kind, seed)


def test_gauge_invariance_and_inputs():
    X, y = data("bump")
    m = index_model(X, y, np.array([1.0, 1.0, 0.0, 0.0]))
    a = stuck_check(m, X, y)
    b = stuck_check(random_gauge(m, torch.Generator().manual_seed(0)), torch.tensor(X), torch.tensor(y)[:, None])
    assert a.stuck and abs(a.z - b.z) < 1e-6
    with pytest.raises(ValueError):
        stuck_check(ks.KAN([4, 2], K=4, seed=0), X, y)


# ---------------------------------------------------------------- starting points

def test_set_directions_is_the_planted_index_model():
    from kanscope.experimental.starts import set_directions
    X, y = data("bump")
    m = ks.KAN([4, 1, 1], K=6, seed=0, domain=(-1.8, 1.8))
    mse = set_directions(m, torch.tensor(X), torch.tensor(y), [W0])
    h = m.layers[0](torch.tensor(X)).detach().numpy()[:, 0]
    assert abs(np.corrcoef(h, X @ W0)[0, 1]) > 1 - 1e-10
    ref = index_model(X, y, W0)(torch.tensor(X)).detach().numpy()[:, 0]
    t = X @ W0
    poly = np.polynomial.Polynomial.fit(t, y, 5)(t)                      # independent: degree 5 in the true index
    assert abs(mse - ((ref - y) ** 2).mean()) < 1e-9 and abs(mse - ((poly - y) ** 2).mean()) < 1e-9
    with pytest.raises(ValueError):
        set_directions(m, torch.tensor(X), torch.tensor(y), [W0, W0])


def test_pursuit_directions_find_two_indices():
    from kanscope.experimental.starts import pursuit_directions
    r = np.random.default_rng(0)
    X = r.normal(size=(3000, 4))
    y = 2 * np.cos(1.5 * X[:, 0]) + 0.4 * X[:, 2] ** 2 + 0.05 * r.normal(size=3000)
    D = pursuit_directions(X, y, 2, 8)
    c = np.abs(np.corrcoef((X @ D.T).T, X[:, [0, 2]].T)[:2, 2:])
    assert min(max(c[0, 0], c[1, 0]), max(c[0, 1], c[1, 1])) > 0.95


def test_curriculum_keeps_inner_edges_linear_in_the_first_stage():
    from kanscope.experimental.starts import fit_curriculum
    X, y = data("linear")
    m = ks.KAN([4, 1, 1], K=6, seed=0, domain=(-1.8, 1.8))
    fit_curriculum(m, torch.tensor(X), torch.tensor(y), steps=20, linear_fraction=1.0)
    assert float(m.layers[0].coef[..., 2:].abs().max()) == 0.0 and not m.layers[0].coef._backward_hooks
    fit_curriculum(m, torch.tensor(X), torch.tensor(y), steps=40, linear_fraction=0.5)
    assert float(m.layers[0].coef[..., 2:].abs().max()) > 0.0


def test_fit_started_default_only_is_fit():
    from kanscope.experimental.starts import fit_started
    X, y = (torch.tensor(a) for a in data("additive", n=200))
    a, b = (ks.KAN([4, 1, 1], K=5, seed=0, domain=(-1.8, 1.8)) for _ in range(2))
    ks.fit(a, X, y, steps=60)
    r = fit_started(b, X, y, starts=(), steps=60)
    assert r.chosen == "default" and all(torch.equal(p, q) for p, q in zip(a.state_dict().values(), b.state_dict().values()))


def test_fit_started_escapes_and_applies_the_guards():
    from kanscope.experimental.starts import fit_started, paired_z
    X, y = (torch.tensor(a) for a in data("bump", n=800))
    val = tuple(torch.tensor(a) for a in data("bump", n=400, seed=1))
    m = ks.KAN([4, 1, 1], K=6, seed=0, domain=(-1.8, 1.8))
    r = fit_started(m, X, y, val=val, starts=("pursuit",), steps=300, race_steps=50, smooth=(0.0, 1e-3))
    full = [q for q in r.rows if q["stage"] == "full"]
    assert {q["smooth"] for q in full if q["start"] == "default"} == {0.0, 1e-3}
    assert {q["smooth"] for q in full if q["start"] == "pursuit"} == {1e-4, 1e-3}                # floor for challengers
    a, b = (ks.KAN([4, 1, 1], K=6, seed=0, domain=(-1.8, 1.8)) for _ in range(2))
    a.load_state_dict(r.states["default"]), b.load_state_dict(r.states["pursuit"])
    assert abs(paired_z(a, b, val) - r.z) < 1e-12 and r.chosen == ("pursuit" if r.z > 1 else "default")
    assert "chosen" in r.summary()
    m = ks.KAN([4, 1, 1], K=6, seed=0, domain=(-1.8, 1.8))                                         # 5 steps: the default start is
    r = fit_started(m, X, y, val=val, starts=("pursuit",), steps=5, race_steps=2, lr=1e-4)          # untrained, the searched one is fitted
    h = m.layers[0](X).detach().numpy()[:, 0]
    assert r.chosen == "pursuit" and r.z > 5 and abs(np.corrcoef(h, X.numpy() @ W0)[0, 1]) > 0.95
    q = fit_started(ks.KAN([4, 1, 1], K=6, seed=0, domain=(-1.8, 1.8)), X, y, val=val, starts=("pursuit",), steps=50, race_steps=10, z_gain=1e9)
    assert q.chosen == "default"                                                                   # the rule can refuse
    for bad in (dict(starts=("magic",), val=val), dict(starts=("pursuit",))):
        with pytest.raises(ValueError):
            fit_started(m, X, y, **bad)
    with pytest.raises(ValueError):
        fit_started(ks.KAN([4, 1], K=4, seed=0), X, y, val=val)


def test_paired_z_known_answer():
    from kanscope.experimental.starts import paired_z
    f = lambda c: (lambda Z: c * torch.ones(len(Z), 1))
    y = torch.tensor([0., 1., 2., 3.])
    d = (y - 0) ** 2 - (y - 1.5) ** 2
    assert abs(paired_z(f(0.), f(1.5), (torch.zeros(4, 1), y)) - float(d.mean() / (d.std() / 2))) < 1e-12
    assert paired_z(f(1.), f(1.), (torch.zeros(4, 1), y)) == 0.0


def test_clipped_predictor():
    from kanscope.experimental.starts import clipped_predictor
    X, y = data("linear")
    m = index_model(X, y, W0)
    Xt = torch.tensor(X)
    f, g = m(Xt).detach(), clipped_predictor(m, Xt[:100])
    lo, hi = f[:100].min(), f[:100].max()
    assert torch.equal(g(Xt), f.clamp(lo, hi)) and torch.equal(g(Xt[:100]), f[:100]) and bool((f > hi).any() or (f < lo).any())
