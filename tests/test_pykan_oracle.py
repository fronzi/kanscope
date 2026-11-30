"""pykan as an oracle: B-spline basis and model import (skipped if pykan is not installed).
Checked against pykan 0.2.8."""

import warnings

import pytest
import torch

import kanscope as kl

kan = pytest.importorskip("kan")
from kan.spline import B_batch, extend_grid  # noqa: E402

warnings.filterwarnings("ignore")


def U(n, d, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(n, d, generator=g) * 2 - 1


def _pykan(width, grid=5, k=3, base=False, seed=0, X=None, node_params=True, grid_eps=1.0):
    kw = {} if base else {"scale_base_mu": 0.0, "scale_base_sigma": 0.0}
    pk = kan.KAN(width=list(width), grid=grid, k=k, seed=seed, auto_save=False, grid_eps=grid_eps,
                 symbolic_enabled=False, noise_scale=1.0, **kw)
    if node_params:
        g = torch.Generator().manual_seed(seed + 1)
        with torch.no_grad():
            for p in list(pk.node_scale) + list(pk.subnode_scale):
                p.copy_(1 + 0.5 * torch.rand(p.shape, generator=g))
            for p in list(pk.node_bias) + list(pk.subnode_bias):
                p.copy_(torch.randn(p.shape, generator=g))
    if X is not None:                      # grids follow the activations (uniform for grid_eps = 1)
        pk(X)
        pk.update_grid(X)
    return pk


@pytest.mark.parametrize("G,k", [(5, 3), (8, 3), (4, 2), (6, 1), (3, 0)])
def test_bspline_basis_matches_pykan(G, k):
    g = extend_grid(torch.linspace(-1, 1, G + 1)[None, :], k_extend=k)
    t = torch.linspace(-1, 1, 2001)[:-1]
    ref = B_batch(t[:, None], g, k=k)[:, 0, :].to(t.dtype)       # pykan returns bool for k = 0
    assert float((kl.BSpline(G, k)(t) - ref).abs().max()) < 1e-14


@pytest.mark.parametrize("width", [[2, 3, 1], [3, 2, 2], [2, 2, 2, 1]])
@pytest.mark.parametrize("grid", [None, 10])          # same grid, and a nested refinement (exact too)
def test_import_is_exact_for_uniform_spline_models(width, grid):
    X = U(800, width[0])
    pk = _pykan(width, X=X)
    m, rep = kl.from_pykan(pk, X, grid=grid)
    assert rep.exact_basis and not rep.base_active
    assert rep.max_rel_err < 1e-12
    inside = torch.ones(len(X), dtype=torch.bool)
    for L, h in zip(m.layers, m.activations(X)[:-1]):
        u = L.a * h + L.b
        inside &= ((u >= -1 - 1e-12) & (u <= 1 + 1e-12)).all(1)
    assert int(inside.sum()) > 0.99 * len(X)
    with torch.no_grad():
        assert float((pk(X[inside]) - m(X[inside])).abs().max()) < 1e-12


def test_residual_silu_is_projected_and_converges():
    X = U(800, 2)
    pk = _pykan([2, 3, 1], base=True, X=X)
    errs = []
    for G in (5, 10, 20, 40):
        _, rep = kl.from_pykan(pk, X, grid=G)
        assert rep.base_active and rep.data_max_abs_err is not None
        errs.append(rep.max_rel_err)
    assert all(b < a / 8 for a, b in zip(errs, errs[1:]))         # cubic: ~h^4
    assert errs[-1] < 1e-6


def test_default_adaptive_grid_is_flagged_as_projection():
    X = U(800, 2)
    pk = _pykan([2, 3, 1], base=True, X=X, node_params=False, grid_eps=0.02)
    _, rep = kl.from_pykan(pk, X)
    assert not rep.exact_basis and rep.max_rel_err > 0
    assert any("projection" in n for n in rep.notes)


def test_imported_model_runs_through_kanscope_pipeline():
    X = U(800, 2)
    m, _ = kl.from_pykan(_pykan([2, 3, 1], X=X), X)
    c, rep = kl.canonicalize(m, X)
    with torch.no_grad():
        assert float((c(X) - m(X)).abs().max()) < 1e-10
    r = kl.local_identifiability(m, X)
    assert r.P == m.n_params()


def test_import_refuses_multiplication_nodes():
    pk = kan.KAN(width=[2, [1, 1], 1], grid=3, k=3, seed=0, auto_save=False)
    with pytest.raises(ValueError, match="multiplication"):
        kl.from_pykan(pk)
