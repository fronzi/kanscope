import copy

import pytest
import torch

import kanscope as kl

BASES = ["legendre", "chebyshev", "bspline"]


def model(basis, widths=(3, 4, 2, 1), seed=0):
    return kl.KAN(list(widths), basis=basis, K=6, grid=5, init_scale=0.5, seed=seed, hidden_domain=(-2, 2))


def data(n=400, d=3, lo=-1.0, hi=1.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    return lo + (hi - lo) * torch.rand(n, d, generator=g)


@pytest.mark.parametrize("basis", BASES)
def test_random_gauge_preserves_function_everywhere(basis):
    m = model(basis)
    mg = kl.random_gauge(m, torch.Generator().manual_seed(1))
    for X in (data(), data(lo=-2.5, hi=2.5, seed=1)):       # second set probes the clamped region
        assert torch.allclose(m(X), mg(X), atol=1e-12)


@pytest.mark.parametrize("basis", BASES)
def test_shares_invariant_and_sum_to_one(basis):
    m = model(basis)
    X = data()
    g = torch.Generator().manual_seed(2)
    mg = copy.deepcopy(m)
    for l in range(m.depth):
        kl.shift_constants(mg, l, torch.randn(mg.layers[l].d_out, mg.layers[l].d_in, generator=g))
    kl.affine_node(mg, 0, 1, -1.9, 0.7)
    kl.affine_node(mg, 1, 0, 0.3, -2.0)
    for s, sg in zip(kl.variance_shares(m, X), kl.variance_shares(mg, X)):
        assert torch.allclose(s, sg, atol=1e-10)
        assert torch.allclose(s.sum(-1), torch.ones(s.shape[0]), atol=1e-12)


@pytest.mark.parametrize("basis", BASES)
def test_shares_permutation_equivariant(basis):
    m = model(basis)
    X = data()
    mp = copy.deepcopy(m)
    perm = torch.tensor([2, 0, 3, 1])
    kl.permute_nodes(mp, 0, perm)
    s, sp = kl.variance_shares(m, X), kl.variance_shares(mp, X)
    assert torch.allclose(sp[0], s[0][perm], atol=1e-12)
    assert torch.allclose(sp[1], s[1][:, perm], atol=1e-12)


@pytest.mark.parametrize("basis", BASES)
def test_canonical_form_properties(basis):
    m = model(basis)
    X = data()
    c, rep = kl.canonicalize(m, X)
    assert rep.clean
    assert torch.allclose(c(X), m(X), atol=1e-12)
    acts = c.activations(X)
    for l in range(1, c.depth):
        assert torch.allclose(acts[l].mean(0), torch.zeros(acts[l].shape[1]), atol=1e-12)
        assert torch.allclose(acts[l].var(0, unbiased=False), torch.ones(acts[l].shape[1]), atol=1e-10)
    for l, L in enumerate(c.layers):
        assert L.edges(acts[l]).mean(0).abs().max() < 1e-12


@pytest.mark.parametrize("basis", BASES)
def test_canonical_form_is_a_section(basis):
    """canon(g . m) == canon(m) parameter by parameter: the canonical form is gauge-free."""
    m = model(basis)
    X = data()
    c1, _ = kl.canonicalize(m, X)
    c2, _ = kl.canonicalize(kl.random_gauge(m, torch.Generator().manual_seed(5)), X)
    for p, q in zip(list(c1.parameters()) + list(c1.buffers()), list(c2.parameters()) + list(c2.buffers())):
        assert torch.allclose(p, q, atol=1e-10)


def test_canonicalize_idempotent():
    m = model("legendre")
    X = data()
    c1, _ = kl.canonicalize(m, X)
    c2, _ = kl.canonicalize(c1, X)
    for p, q in zip(c1.parameters(), c2.parameters()):
        assert torch.allclose(p, q, atol=1e-10)


def test_dead_node_reported():
    m = model("legendre", widths=(3, 3, 1))
    with torch.no_grad():
        m.layers[0].coef[1] = 0.0
    c, rep = kl.canonicalize(m, data())
    assert rep.dead_nodes == [(0, 1)] and not rep.clean
    assert torch.allclose(c(data()), m(data()), atol=1e-12)


def test_output_node_not_gauge():
    m = model("legendre")
    with pytest.raises(ValueError):
        kl.affine_node(m, m.depth - 1, 0, 2.0, 0.0)
