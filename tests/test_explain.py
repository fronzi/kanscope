import numpy as np
import torch

import kanscope as kl


def test_input_importance_ignores_unused_input():
    m = kl.KAN([3, 2, 1], K=5, init_scale=0.5, seed=0)
    with torch.no_grad():
        m.layers[0].coef[:, 2, 1:] = 0.0      # edges from x3 constant -> x3 unused
    X = torch.rand(500, 3) * 2 - 1
    imp = kl.input_importance(m, X)
    assert imp.shape == (1, 3) and float(imp[0, 2]) < 1e-12 and float(imp[0, :2].min()) > 0


def test_stability_of_gauge_copies_is_perfect():
    m = kl.KAN([3, 3, 1], K=5, init_scale=0.5, seed=0)
    X = torch.rand(500, 3) * 2 - 1
    g = torch.Generator().manual_seed(0)
    rep = kl.stability([m] + [kl.random_gauge(m, g) for _ in range(3)], X)
    assert abs(rep.importance_cosine - 1) < 1e-10
    assert np.allclose(rep.importance_std, 0, atol=1e-10)
    assert all(np.allclose(c, 1, atol=1e-8) for c in rep.node_match_corr)
    assert all(np.allclose(s, 0, atol=1e-8) for s in rep.share_std)


def test_identifiability_polynomial_generic_has_no_excess():
    for widths in ([2, 1, 1], [2, 2, 1], [2, 3, 2, 1]):
        m = kl.KAN(widths, K=5, init_scale=0.7, seed=3)
        r = kl.local_rank(m, torch.rand(1500, widths[0]) * 2 - 1)
        assert r["max_clamped_fraction"] == 0 and r["gap"] > 1e6
        assert r["excess"] == 0, r


def test_identifiability_detects_affine_downstream_degeneracy():
    """All layer-2 edges affine -> hidden nodes can be mixed by GL(n): excess nullity > 0."""
    m = kl.KAN([2, 2, 1], K=5, init_scale=0.7, seed=3)
    with torch.no_grad():
        m.layers[1].coef[..., 2:] = 0.0       # Legendre P0, P1 only -> affine edges
    r = kl.local_rank(m, torch.rand(1500, 2) * 2 - 1)
    assert r["excess"] > 0, r


def test_k3_single_output_has_opq_mixing():
    """Theorem 5 (notes/theory): K=3, [d,n,1] -> generic excess n(n-1)/2; two outputs remove it."""
    for widths, expected in (([2, 2, 1], 1), ([3, 3, 1], 3), ([2, 2, 2], 0)):
        m = kl.KAN(widths, K=3, init_scale=0.7, seed=3)
        r = kl.local_rank(m, torch.rand(2000, widths[0]) * 2 - 1)
        assert r["max_clamped_fraction"] == 0
        assert r["excess"] == expected, (widths, r["excess"])


def test_experimental_tools_are_only_reachable_through_the_subpackage():
    import pytest
    import kanscope as ks
    from kanscope import experimental as kx
    for name in kx.__all__:
        assert hasattr(kx, name)
        with pytest.raises(AttributeError, match="kanscope.experimental"):
            getattr(ks, name)
    with pytest.raises(AttributeError):
        ks.no_such_function
    for name in ("refit_study", "input_scores", "explanation_report", "consensus_align", "resample", "polish"):
        assert hasattr(ks, name)
