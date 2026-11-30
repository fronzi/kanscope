from fractions import Fraction as F

import numpy as np
import pytest
import torch

import kanscope as kl
from kanscope.units import BASE

DRAG = {"rho": "kg m^-3", "v": "m/s", "L": "m", "mu": "Pa s"}
PEND = {"l": "m", "g": "m s^-2", "m": "kg", "theta0": "1"}


def _vec(**kw):
    return [F(kw.get(b, 0)) for b in BASE]


def law(Z):                                     # synthetic drag law F = rho v^2 L^2 (24/Re + 0.4)
    rho, v, L, mu = Z.T
    return rho * v ** 2 * L ** 2 * (24 * mu / (rho * v * L) + 0.4)


def logU(n, d, seed=0, lo=-1.0, hi=1.0):
    g = torch.Generator().manual_seed(seed)
    return torch.exp(lo + (hi - lo) * torch.rand(n, d, generator=g))


@pytest.mark.parametrize("unit,expected", [
    ("kg m^-3", _vec(M=1, L=-3)), ("Pa s", _vec(M=1, L=-1, T=-1)), ("m/s^2", _vec(L=1, T=-2)),
    ("J mol^-1 K^-1", _vec(M=1, L=2, T=-2, Theta=-1, N=-1)), ("1", _vec()), ("m^(1/2)", _vec(L=F(1, 2))),
    ("N", _vec(M=1, L=1, T=-2)), ("W/m^2", _vec(M=1, T=-3)),
])
def test_dimension_parser(unit, expected):
    assert list(kl.dimension(unit)) == expected


def test_dimension_parser_rejects_prefixes_and_unknowns():
    for bad in ("km", "furlong", "kg/m/s"):
        with pytest.raises(ValueError):
            kl.dimension(bad)


def test_drag_groups():
    b = kl.pi_groups(DRAG, "N")
    assert b.n_pi == 1 and b.repeating == ["rho", "v", "L"]
    assert list(b.exponents[0]) == [-1, -1, -1, 1]                    # mu / (rho v L) = 1 / Re
    assert list(b.out_exponents) == [1, 2, 2, 0]                       # rho v^2 L^2
    b2 = kl.pi_groups(DRAG, "N", repeating=["mu", "v", "L"])
    assert list(b2.exponents[0]) == [1, 1, 1, -1]                      # rho v L / mu = Re
    with pytest.raises(ValueError):
        kl.pi_groups(DRAG, "N", repeating=["rho", "v"])


def test_pendulum_groups_and_irrelevant_mass():
    b = kl.pi_groups(PEND, "s")
    assert b.n_pi == 1 and list(b.exponents[0]) == [0, 0, 0, 1]        # theta0
    assert list(b.out_exponents) == [F(1, 2), F(-1, 2), 0, 0]          # sqrt(l / g); mass cannot enter


def test_random_problems_give_dimensionless_groups():
    rng = np.random.default_rng(0)
    for _ in range(20):
        n, nb = rng.integers(3, 7), 3
        vars_ = {f"x{i}": [int(v) for v in rng.integers(-2, 3, nb)] + [0] * 4 for i in range(int(n))}
        out = [int(v) for v in rng.integers(-2, 3, nb)] + [0] * 4
        try:
            b = kl.pi_groups(vars_, out)
        except ValueError:                                              # output not expressible: allowed
            continue
        D = b.dims
        assert b.n_pi == len(vars_) - len(b.repeating)
        assert all(all(x == 0 for x in D.dot(row)) for row in b.exponents)
        assert list(D.dot(b.out_exponents)) == list(b.out_dim)


def test_groups_invariant_under_change_of_units():
    b = kl.pi_groups(DRAG, "N")
    X = logU(200, 4)
    s = torch.exp(torch.randn(len(BASE), generator=torch.Generator().manual_seed(1)))
    D = torch.tensor(np.array(b.dims, dtype=float))
    Xs = X * torch.prod(s[:, None] ** D, 0)
    assert torch.allclose(b.log_pi(X), b.log_pi(Xs), atol=1e-12)


def test_homogeneity_residual():
    X = logU(500, 4)
    assert kl.homogeneity_residual(law, X, DRAG, "N")["overall"] < 1e-13
    assert kl.homogeneity_residual(lambda Z: Z[:, 0] + Z[:, 1], X, DRAG, "N")["overall"] > 0.1
    raw = kl.KAN([4, 3, 1], K=5, init_scale=0.5, seed=0, domain=(0.3, 3.0))
    assert kl.homogeneity_residual(raw, X, DRAG, "N")["overall"] > 1e-3


def test_dimensional_kan_is_homogeneous_for_any_parameters():
    b = kl.pi_groups(DRAG, "N")
    X = logU(500, 4)
    for seed in range(3):
        dk = kl.DimensionalKAN(b, hidden=(3,), K=6, init_scale=0.5, seed=seed)
        dk.set_domains(X)
        assert kl.homogeneity_residual(dk, X, DRAG, "N")["overall"] < 1e-12


def test_fit_dimensional_learns_law_and_survives_unit_change():
    b = kl.pi_groups(DRAG, "N")
    X = logU(1500, 4, seed=2)
    dk = kl.DimensionalKAN(b, hidden=(2,), log_output=True, K=6, seed=0)
    kl.fit_dimensional(dk, X, law(X), steps=1500, lr=1e-2)
    rel = lambda Z: ((dk(Z)[:, 0] - law(Z)) / law(Z)).abs()
    X2 = X.clone()
    X2[:, 2] *= 10                      # L x10 and mu x10: same Reynolds numbers, outside the training box
    X2[:, 3] *= 10
    with torch.no_grad():
        e_in, e_out = rel(X), rel(X2)
    # typical accuracy (tails of log Re are sparse), and EXACTLY the same error after the change of units
    assert float(e_in.median()) < 1e-2 and float((e_out - e_in).abs().max()) < 1e-12
