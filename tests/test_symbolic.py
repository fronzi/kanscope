import numpy as np
import pytest
import torch

import kanscope as kl
from kanscope.benchmarks import TASKS
from kanscope.identifiability import _jacobian


def _fit(task, arch, noise, n=1500, steps=2000, seed=0):
    X, y = task.sample(n, seed)
    y = y + noise * torch.randn(len(y), generator=torch.Generator().manual_seed(seed + 1))
    box = (torch.as_tensor(task.lo), torch.as_tensor(task.hi))
    m = kl.KAN(arch, K=8, seed=seed, domain=box)
    kl.fit(m, X, y, steps=steps)
    return m, X, y


@pytest.fixture(scope="module")
def additive():
    return _fit(TASKS["additive"], [5, 1], 0.05)


def test_laplace_is_zero_along_gauge_and_consistent(additive):
    m, X, y = additive
    lp = kl.laplace_posterior(m, X, y)
    V, _ = kl.gauge_basis(lp.model)
    V = V.numpy()
    assert np.abs(lp.cov @ V).max() < 1e-10 * np.abs(lp.cov).max()
    J = _jacobian(lp.model, lp.X).numpy()
    assert abs(np.trace(J @ lp.cov @ J.T) / lp.sigma2 - lp.p_eff) < 1e-6 * lp.p_eff
    assert 0.03 < lp.sigma2 ** 0.5 < 0.08                     # noise sd 0.05
    mean, sd = lp.edge(0, 0, 0, np.linspace(-1, 1, 50))
    assert np.all(sd > 0) and mean.shape == (50,)


def test_additive_edges_recovered(additive):
    m, X, y = additive
    lp, res = kl.symbolic_posterior(m, X, y)
    top = {e: r.ranked()[0] for e, r in res.items()}
    assert top[(0, 0, 0)][0] == "sin" and top[(0, 0, 0)][1] > 0.9
    assert top[(0, 0, 1)][0] == "quadratic" and top[(0, 0, 1)][1] > 0.9
    assert "linear" in res[(0, 0, 2)].credible_set()
    for e in ((0, 0, 3), (0, 0, 4)):
        assert top[e][0] == "zero" and top[e][1] > 0.9
    a, b, c = res[(0, 0, 0)].theta["sin"][0]
    assert abs(abs(b) / res[(0, 0, 0)].u_sd - np.pi) < 0.05          # frequency pi in the original variable


def test_composition_outer_edge_is_exp():
    m, X, y = _fit(TASKS["composition"], [3, 1, 1], 0.02, n=2000, steps=3000)
    lp, res = kl.symbolic_posterior(m, X, y)
    assert res[(0, 0, 0)].ranked()[0][0] == "sin"
    assert res[(0, 0, 1)].ranked()[0][0] == "quadratic"
    assert res[(0, 0, 2)].ranked()[0][0] == "zero"
    assert "exp" in res[(1, 0, 0)].credible_set()


def test_plot_edge_forms_both_themes_pass_qa(additive):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from kanscope import viz
    m, X, y = additive
    lp, res = kl.symbolic_posterior(m, X, y, edges=[(0, 0, 0), (0, 0, 3)])
    for e in res:
        for th in ("editorial", "modern"):
            with viz.theme(th):
                fig = viz.plot_edge_forms(lp, res[e])
                assert viz.check_figure(fig) == []
                plt.close(fig)


def test_degenerate_fits_are_reported_and_can_be_merged(additive):
    # the quadratic edge: sin or gauss can imitate a parabola with extreme parameters
    import numpy as np
    from kanscope.symbolic import IMITATION_TOL, _imitated_polynomial
    u = np.linspace(-1.7, 1.7, 400)
    names = ["zero", "linear", "quadratic", "sin"]
    assert _imitated_polynomial(-1.3e4 * np.sin(0.008 * u + np.pi / 2), u, names) == "quadratic"
    assert _imitated_polynomial(50.0 * np.tanh(0.01 * u), u, names) == "linear"
    assert _imitated_polynomial(np.sin(3.0 * u), u, names) is None
    assert _imitated_polynomial(-1.3e4 * np.sin(0.008 * u + np.pi / 2), u, ["zero", "sin"]) is None
    assert 0 < IMITATION_TOL < 1e-2

    m, X, y = additive
    lp = kl.laplace_posterior(m, X, y)
    keep = kl.edge_forms(lp, 0, 0, 1)
    merge = kl.edge_forms(lp, 0, 0, 1, degenerate="merge")
    assert keep.imitates == merge.imitates
    lz = np.array([(-np.inf if n in keep.imitates else v) for n, v in zip(keep.names, keep.log_evidence)])
    w = np.exp(lz - lz[np.isfinite(lz)].max())
    assert np.allclose(merge.posterior, w / w.sum(), atol=1e-12)          # merge = keep without the imitations
    assert all(merge.posterior[merge.names.index(n)] == 0 for n in merge.imitates)
    assert merge.ranked()[0][0] == "quadratic"
    assert merge.posterior[merge.names.index("quadratic")] >= keep.posterior[keep.names.index("quadratic")] - 1e-12
    with pytest.raises(ValueError):
        kl.edge_forms(lp, 0, 0, 1, degenerate="drop")
