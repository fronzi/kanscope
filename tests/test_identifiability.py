"""Gauge basis, gauge-projected spectrum, attribution, architecture certificate, canonical margins.
Reference values: notes/theory/gauge-identifiability-2026-11-29.md (sections 4.3, 4.4, 4.5, 6)."""

import numpy as np
import pytest
import torch

import kanscope as kl
from kanscope.identifiability import _jacobian


def U(n, d, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(n, d, generator=g) * 2 - 1


# --- analytic gauge basis -------------------------------------------------------------------

@pytest.mark.parametrize("basis", ["legendre", "chebyshev"])
@pytest.mark.parametrize("widths,K", [([2, 2, 1], 4), ([3, 3, 1], 3), ([2, 3, 2, 1], 5)])
def test_gauge_basis_is_in_kernel(basis, widths, K):
    m = kl.KAN(widths, basis=basis, K=K, init_scale=0.5, hidden_domain=(-6, 6), seed=3)
    X = U(1500, widths[0])
    assert all(float(L.clamped_fraction(h).max()) == 0 for L, h in zip(m.layers, m.activations(X)[:-1]))
    V, labels = kl.gauge_basis(m)
    J = _jacobian(m, X)
    rel = torch.linalg.norm(J @ V, dim=0) / (torch.linalg.svdvals(J)[0] * torch.linalg.norm(V, dim=0))
    assert V.shape[1] == len(labels) == kl.gauge_dimension(m)
    assert int(torch.linalg.matrix_rank(V)) == kl.gauge_dimension(m)
    assert float(rel.max()) < 1e-13


def test_gauge_broken_by_clamping_is_reported():
    m = kl.KAN([2, 2, 1], K=4, init_scale=0.7, hidden_domain=(-0.3, 0.3), seed=3)
    r = kl.local_identifiability(m, U(1500, 2))
    assert r.gauge_broken and r.gauge_residual > 1e-6
    assert any("gauge broken" in w for w in r.warnings)


# --- architecture certificate (exact, mod p) ------------------------------------------------

@pytest.mark.parametrize("widths,excess", [
    ([2, 2, 1], [2, 1, 0, 0]), ([3, 3, 1], [6, 3, 0, 0]), ([2, 2, 2], [2, 0, 0, 0]),
    ([1, 2, 1], [1, 2, 1, 0]), ([2, 3, 2, 1], [7, 1, 0, 0]),
])
def test_certificate_reproduces_note_table(widths, excess):
    certs = [kl.architecture_certificate(widths, K) for K in (2, 3, 4, 5)]
    assert [c.excess for c in certs] == excess
    assert all(c.exact for c in certs)


def test_certificate_counting_defect():
    c = kl.architecture_certificate([2, 6, 1], 4)
    assert c.excess == 3 and c.excess_lower <= 3


def test_float_spectrum_matches_certificate():
    for widths, K in (([2, 2, 1], 3), ([3, 3, 1], 3), ([3, 3, 1], 5), ([2, 3, 2, 1], 5)):
        m = kl.KAN(widths, K=K, init_scale=0.7, seed=3)
        r = kl.local_identifiability(m, U(2000, widths[0]))
        assert not r.gauge_broken and r.gap > 1e6, (widths, K, r.gap)
        assert r.excess == r.excess_perp == r.certificate.excess
        assert r.attribution["architecture"] == r.excess and r.unexplained == 0
        assert r.margin > 0


# --- attribution on the degenerate strata of note section 4.4 (Legendre K=4, [2,2,1]) --------

def _stratum(edit=None, X=None):
    m = kl.KAN([2, 2, 1], K=4, init_scale=0.7, seed=3)
    if edit:
        with torch.no_grad():
            edit(m)
    return kl.local_identifiability(m, U(1500, 2) if X is None else X)


def _binary():
    X = U(1500, 2)
    X[:, 1] = torch.sign(X[:, 1]) * 0.5
    return X


@pytest.mark.parametrize("name,edit,X,excess,source", [
    ("generic", None, None, 0, None),
    ("e1 binary input", None, _binary(), 4, "data"),
    ("g1 12 samples", None, U(12, 2), 5, "data"),
    ("b1 constant node", lambda m: m.layers[0].coef[1, :, 1:].zero_(), None, 3, "data"),
    ("b2 dead node", lambda m: m.layers[1].coef[0, 1, 1:].zero_(), None, 5, "strata"),
    ("q1 quadratic output edges", lambda m: m.layers[1].coef[..., 3:].zero_(), None, 1, "strata"),
    ("a2 one affine output edge", lambda m: m.layers[1].coef[0, 0, 2:].zero_(), None, 1, "strata"),
    ("c1 duplicated node", lambda m: (m.layers[0].coef[1].copy_(m.layers[0].coef[0]),
                                      m.layers[0].bias[1].copy_(m.layers[0].bias[0])), None, 3, "strata"),
])
def test_strata_attribution(name, edit, X, excess, source):
    r = _stratum(edit, X)
    assert r.excess == excess, (name, r.summary())
    assert r.unexplained == 0, (name, r.summary())
    if source:
        assert r.attribution[source] == excess


def test_all_affine_stratum_is_flagged_not_explained():
    r = _stratum(lambda m: m.layers[1].coef[..., 2:].zero_())
    assert r.excess == 6 and r.unexplained == 6
    assert any("affine downstream" in d for _, d, _ in r.items)
    assert r.excess_vectors.shape == (r.P, 6) and len(r.excess_loadings) == 6


# --- Theorem 5: the excess direction is the O(p,q) mixing, and it moves the shares ------------

def _quadratic_in_x(m, j):
    """psi(x) = p x^2 + q x + r for the single downstream edge of hidden node j (K = 3)."""
    N = m.layers[1]
    lo, hi = [float(v) for v in N.domain()[j]]
    xs = torch.linspace(0.8 * lo, 0.8 * hi, 7)
    H = torch.zeros(7, N.d_in)
    H[:, j] = xs
    ys = N.edges(H)[:, 0, j]
    return torch.linalg.lstsq(torch.stack([xs ** 2, xs, torch.ones_like(xs)], 1), ys[:, None]).solution[:, 0]


def _opq_flow(m, theta):
    c = [_quadratic_in_x(m, j) for j in range(2)]
    p = torch.stack([ci[0] for ci in c])
    sh = torch.stack([ci[1] / (2 * ci[0]) for ci in c])
    S, sg = p.abs().sqrt(), torch.sign(p)
    if sg[0] == sg[1]:
        H = torch.tensor([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    else:
        H = torch.tensor([[np.cosh(theta), np.sinh(theta)], [np.sinh(theta), np.cosh(theta)]])
    A = torch.diag(1 / S) @ H @ torch.diag(S)
    m2 = kl.KAN([2, 2, 1], K=3, hidden_domain=(-20, 20))
    m2.load_state_dict(m.state_dict())
    with torch.no_grad():
        L = m2.layers[0]
        L.coef.copy_(torch.einsum("qr,rik->qik", A, m.layers[0].coef))
        L.bias.copy_(A @ (m.layers[0].bias + sh) - sh)
    return m2


def test_theorem5_flow_preserves_f_and_spans_the_excess():
    m = kl.KAN([2, 2, 1], K=3, init_scale=0.7, hidden_domain=(-20, 20), seed=3)
    X = U(2000, 2)
    m2 = _opq_flow(m, 0.8)
    assert float(m2.layers[1].clamped_fraction(m2.activations(X)[1]).max()) == 0
    assert float((m(X) - m2(X)).abs().max()) < 1e-12
    s1, s2 = kl.variance_shares(m, X)[1], kl.variance_shares(m2, X)[1]
    assert float((s1 - s2).abs().max()) > 1e-2           # gauge section != fibre section
    r = kl.local_identifiability(m, X)
    assert r.excess == 1
    flat = lambda mm: torch.cat([p.detach().reshape(-1) for p in mm.parameters()])
    eps = 1e-6
    tan = (flat(_opq_flow(m, eps)) - flat(_opq_flow(m, -eps))) / (2 * eps)
    V, _ = kl.gauge_basis(m)
    Q = torch.linalg.qr(V).Q
    t_perp = tan - Q @ (Q.T @ tan)
    e = torch.as_tensor(r.excess_vectors[:, 0])
    cos = abs(float(t_perp @ e)) / float(torch.linalg.norm(t_perp))
    assert cos > 1 - 1e-6


# --- Ritt pair: two solutions with excess 0 and different canonical forms ---------------------

def _ritt(inner, outer):
    m = kl.KAN([1, 1, 1], basis="chebyshev", K=4, hidden_domain=(-1, 1))
    with torch.no_grad():
        for L, deg in ((m.layers[0], inner), (m.layers[1], outer)):
            L.coef.zero_()
            L.bias.zero_()
            L.coef[0, 0, deg] = 1.0
    return m


def test_ritt_pair_excess_zero_is_not_uniqueness():
    X = U(1500, 1) * 0.999
    a, b = _ritt(2, 3), _ritt(3, 2)                 # T3(T2(x)) = T2(T3(x)) = T6(x)
    assert float((a(X) - b(X)).abs().max()) < 1e-12
    ra, rb = kl.local_identifiability(a, X), kl.local_identifiability(b, X)
    assert ra.excess == rb.excess == 0 and not ra.gauge_broken and not rb.gauge_broken
    ca, _ = kl.canonicalize(a, X)
    cb, _ = kl.canonicalize(b, X)
    ha, hb = ca.activations(X)[1][:, 0], cb.activations(X)[1][:, 0]
    assert abs(float(torch.corrcoef(torch.stack([ha, hb]))[0, 1])) < 0.5


# --- canonical margins and the sign fallback chain ---------------------------------------------

def test_canonical_margins_are_gauge_invariant():
    m = kl.KAN([3, 3, 2], K=5, init_scale=0.5, seed=1)
    X = U(800, 3)
    _, r0 = kl.canonicalize(m, X)
    g = torch.Generator().manual_seed(2)
    _, r1 = kl.canonicalize(kl.random_gauge(m, g), X)
    for k in r0.margins:
        assert abs(r0.margins[k] - r1.margins[k]) <= 1e-8 * max(1.0, abs(r0.margins[k])), k
    assert len(r0.node_margins) == 3 and {d["node"] for d in r0.node_margins} == {0, 1, 2}


def test_sign_fallback_to_upstream_when_corr_and_skew_vanish():
    """Note section 6, caveat 2: symmetric data, odd node, even downstream edge -> Corr = mu3 = 0."""
    m = kl.KAN([1, 1, 1], K=4, hidden_domain=(-3, 3))
    with torch.no_grad():
        for L in m.layers:
            L.coef.zero_()
            L.bias.zero_()
        m.layers[0].coef[0, 0, 1] = -1.0          # x_1 = -x (odd)
        m.layers[1].coef[0, 0, 2] = 1.0           # P2 (even)
    X = torch.linspace(-0.9, 0.9, 201)[:, None]
    c, rep = kl.canonicalize(m, X)
    assert rep.node_margins[0]["criterion"] == "upstream"
    h = c.activations(X)[1][:, 0]
    assert float(torch.corrcoef(torch.stack([h, X[:, 0]]))[0, 1]) > 0.999
    c2, _ = kl.canonicalize(kl.random_gauge(m, torch.Generator().manual_seed(4)), X)
    for p, q in zip(c.parameters(), c2.parameters()):
        assert torch.allclose(p, q, atol=1e-10)


def test_multi_output_sign_uses_most_correlated_output():
    m = kl.KAN([2, 2, 2], K=5, init_scale=0.5, seed=0)
    X = U(800, 2)
    _, rep = kl.canonicalize(m, X)
    F = m(X)
    c, _ = kl.canonicalize(m, X)
    H = c.activations(X)[1]
    for d in rep.node_margins:
        corr = [abs(float(torch.corrcoef(torch.stack([H[:, d["node"]], F[:, o]]))[0, 1])) for o in range(2)]
        assert d["output"] == int(np.argmax(corr))


# --- B-splines: Theorem 11 attribution and approximate gauge -----------------------------------

def test_bspline_approximate_gauge_reported():
    m = kl.KAN([2, 2, 1], basis="bspline", grid=4, init_scale=0.5, hidden_domain=(-2, 2), seed=0)
    r = kl.local_identifiability(m, U(1500, 2))
    assert r.certificate is None and r.gauge_dim == 6
    assert len(r.approx_gauge) == 4 and all(v >= 0 for _, v in r.approx_gauge)
