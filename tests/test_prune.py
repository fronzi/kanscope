"""Tests of kanscope.prune on constructions with a known answer (validations, except the trained case)."""
import copy

import numpy as np
import pytest
import torch

import kanscope as ks

BOX = (-torch.ones(3), torch.ones(3))


def net(widths=(3, 3, 1), seed=0, N=500):
    m = ks.KAN(list(widths), K=6, seed=seed, domain=(-1.0, 1.0), init_scale=1.0)
    X = torch.rand(N, widths[0], generator=torch.Generator().manual_seed(seed + 1)) * 2 - 1
    lo, hi = -torch.ones(widths[0]), torch.ones(widths[0])
    m.refresh_domains(X, 0.25, support=(lo, hi))
    return m, X


def test_cost_of_an_output_edge_is_its_standard_deviation():
    m, X = net()
    with torch.no_grad():
        h = m.layers[0](X)
        E, f = m.layers[1].edges(h)[:, 0, :], m(X)[:, 0]
    C = ks.edge_costs(m, X)
    assert np.allclose(C[1][0], (E.std(0, unbiased=False) / f.std()).numpy(), rtol=1e-12)


def test_costs_are_gauge_invariant():
    m, X = net()
    g = ks.random_gauge(m, torch.Generator().manual_seed(5))
    assert torch.allclose(g(X), m(X), atol=1e-9)
    for a, b in zip(ks.edge_costs(m, X), ks.edge_costs(g, X)):
        assert np.allclose(np.sort(a.ravel()), np.sort(b.ravel()), rtol=1e-6, atol=1e-9)


def test_a_constant_edge_is_removed_at_no_cost():
    m, X = net()
    with torch.no_grad():
        m.layers[0].coef[1, 2, 1:] = 0.0                       # Legendre: only the constant term is left
        m.layers[0].coef[1, 2, 0] = 0.8
    p, path = ks.prune(m, X, tol=1e-10)
    assert path.steps[1].detail == "layer 0: x3 -> node 1 of layer 1" and path.steps[1].total_change < 1e-13
    assert torch.allclose(p(X), m(X), atol=1e-12) and float(p.layers[0].mask[1, 2]) == 0.0
    assert len(path.steps) == 2 and "tol" in path.stop


def test_each_step_costs_what_was_measured_and_the_bound_holds():
    m, X = net()
    p, path = ks.prune(m, X, tol=0.5)
    assert len(path.steps) > 3
    for s in path.steps[1:]:
        assert s.step_change == pytest.approx(s.extra["cost"], rel=1e-9, abs=1e-13)
        assert s.total_change <= s.bound * (1 + 1e-12) + 1e-13
    assert path.steps[-1].total_change <= 0.5
    assert [s.n_edges for s in path.steps] == sorted([s.n_edges for s in path.steps], reverse=True)
    assert torch.equal(path.model_at(-1)(X), p(X)) and torch.equal(path.model_at(0)(X), m(X))
    assert "stopped" in path.summary() and len(path.table()) == len(path.steps)


def test_input_model_is_not_modified():
    m, X = net()
    before = copy.deepcopy(m.state_dict())
    ks.prune(m, X, tol=0.3)
    assert all(torch.equal(v, before[k]) for k, v in m.state_dict().items())


def test_dead_and_constant_nodes_are_removed_exactly():
    m, X = net()
    with torch.no_grad():
        m.layers[1].coef[0, 2].zero_()                         # node 2 has no effect on the output
        m.layers[0].coef[0, :, 1:] = 0.0                       # node 0 is a constant
    p, path = ks.prune(m, X, tol=1e-10)
    assert torch.allclose(p(X), m(X), atol=1e-12)
    assert ks.active_structure(p)[1] == [1]
    c, kept = ks.compact(p)
    assert c.widths == [3, 1, 1] and kept[1] == [1]
    assert torch.allclose(c(X[:, kept[0]]), m(X), atol=1e-12)


def test_compact_drops_an_input():
    m, X = net()
    with torch.no_grad():
        m.layers[0].coef[:, 1, 1:] = 0.0                       # x2 enters only through constants
    p, _ = ks.prune(m, X, tol=1e-10)
    c, kept = ks.compact(p)
    assert kept[0] == [0, 2] and c.widths == [2, 3, 1]
    assert torch.allclose(c(X[:, kept[0]]), m(X), atol=1e-12)
    assert ks.sobol(c).total.shape[-1] == 2                    # other tools accept the compact network


def test_removed_edges_stay_zero_in_fit_and_gauge_operations():
    m, X = net()
    y = torch.sin(X[:, 0]) + X[:, 1] ** 2
    p, path = ks.prune(m, X, y, tol=0.3, refit_steps=20)
    masks = [L.mask.clone() for L in p.layers]
    assert any(not bool(k.all()) for k in masks) and path.steps[-1].error is not None
    zero = lambda mm: all(float(L.coef[~L.mask.bool()].abs().sum()) == 0.0 for L in mm.layers)
    assert zero(p)
    ks.fit(p, X, y, steps=30)
    assert zero(p) and all(torch.equal(a, L.mask) for a, L in zip(masks, p.layers))
    c, _ = ks.canonicalize(p, X)
    g = ks.random_gauge(p, torch.Generator().manual_seed(2))
    assert zero(c) and zero(g)
    assert torch.allclose(c(X), p(X), atol=1e-9) and torch.allclose(g(X), p(X), atol=1e-9)
    with pytest.raises(ValueError):
        ks.polish(p, X, y)


def test_checkpoints_without_a_mask_still_load():
    m, _ = net()
    sd = {k: v for k, v in m.state_dict().items() if not k.endswith("mask")}
    ks.KAN([3, 3, 1], K=6).load_state_dict(sd)


def test_error_limit_needs_data_and_is_respected():
    m, X = net()
    with pytest.raises(ValueError):
        ks.prune(m, X, max_error_increase=0.1)
    with torch.no_grad():
        y = m(X)[:, 0] + 0.05 * torch.randn(len(X), generator=torch.Generator().manual_seed(4))
    p, path = ks.prune(m, X, y, tol=1.0, max_error_increase=0.5)
    assert path.steps[-1].error <= 1.5 * path.steps[0].error and "error" in path.stop


def test_irrelevant_input_of_a_trained_network_is_pruned():
    """Regression test: y = exp(sin(pi x1) + x2^2), x3 irrelevant (the quick-start function)."""
    g = torch.Generator().manual_seed(0)
    X = torch.rand(1500, 3, generator=g) * 2 - 1
    y = torch.exp(torch.sin(np.pi * X[:, 0]) + X[:, 1] ** 2)
    m = ks.KAN([3, 1, 1], K=8, seed=0, domain=BOX)
    ks.fit(m, X, y, steps=1500, support=BOX)
    p, path = ks.prune(m, X, y, tol=0.02)
    assert ks.active_structure(p) == (3, [1], 2) and path.steps[1].detail.startswith("layer 0: x3")
    c, kept = ks.compact(p)
    assert kept[0] == [0, 1] and torch.allclose(c(X[:, :2]), p(X), atol=1e-10)
    assert path.steps[-1].error <= 1.05 * path.steps[0].error


# ---- route to the uniqueness regime (regression tests on a trained network) ----------------------------------
@pytest.fixture(scope="module")
def trained_wide():
    g = torch.Generator().manual_seed(0)
    X = torch.rand(1500, 3, generator=g) * 2 - 1
    y = torch.exp(torch.sin(np.pi * X[:, 0]) + X[:, 1] ** 2)       # one hidden node is enough; x3 is irrelevant
    m = ks.KAN([3, 3, 1], K=8, seed=0, domain=BOX)
    ks.fit(m, X, y, steps=2000, support=BOX)
    return m, X, y


def test_route_to_the_unique_regime(trained_wide):
    m, X, y = trained_wide
    st, path = ks.prune_to_unique(m, X, y, tol=0.05, seeds=(0, 1), steps=1500)
    r = path.result
    assert r["kept_inputs"] == [0, 1] and r["width"] == 1 and st.widths == [2, 1, 1] and r["regime"] == "one-node"
    assert [s.action for s in path.steps] == ["start", "input", "distill"]
    last = path.steps[-1]
    assert last.total_change <= 0.05 and last.total_change <= last.bound + 1e-12 and last.error is not None
    with torch.no_grad():                                          # the recorded change is the one of the returned student
        d = float((st(X[:, [0, 1]]) - m(X)).pow(2).mean().sqrt() / m(X).std())
    assert d == pytest.approx(last.total_change, rel=1e-9)
    assert r["label"].startswith("unique regime") or r["label"].startswith("not determined")
    assert "agreement" in r and len(r["restart_errors"]) == 2


def test_route_reports_not_determined_when_no_width_fits(trained_wide):
    m, X, y = trained_wide
    st, path = ks.prune_to_unique(m, X, y, tol=1e-6, seeds=(0,), steps=200, max_width=1)
    assert path.result["width"] is None and path.result["label"].startswith("not determined")
    assert path.steps[-1].extra["accepted"] is False


def test_route_refuses_several_outputs():
    with pytest.raises(ValueError):
        ks.prune_to_unique(ks.KAN([3, 2, 2], seed=0), torch.rand(20, 3))


# ---- removal in groups ----------------------------------------------------------------------------------------
def test_groups_respect_the_tolerance_and_take_fewer_steps():
    m, X = net((4, 4, 1), seed=3)
    p1, path1 = ks.prune(m, X, tol=0.3)
    p4, path4 = ks.prune(m, X, tol=0.3, batch=4)
    assert path4.steps[-1].total_change <= 0.3 and len(path4.steps) < len(path1.steps)
    assert any(s.action == "edges" and len(s.extra["edges"]) > 1 for s in path4.steps)
    for s in path4.steps[1:]:
        assert s.total_change <= s.bound * (1 + 1e-12) + 1e-13
    assert "tol" in path4.stop                                     # ends on a single edge that does not fit, as batch = 1
    assert abs(ks.active_structure(p4)[0] - ks.active_structure(p1)[0]) <= 3
    with pytest.raises(ValueError):
        ks.prune(m, X, batch=0)


def test_group_of_exactly_removable_edges_is_one_step():
    m, X = net()
    with torch.no_grad():
        m.layers[0].coef[:, 1, 1:] = 0.0                       # the three edges of x2 are constants
    p, path = ks.prune(m, X, tol=1e-10, batch=3)
    assert path.steps[1].action == "edges" and path.steps[1].n_inputs == 2 and path.steps[1].total_change < 1e-13
    assert torch.allclose(p(X), m(X), atol=1e-12)


def test_parameters_describe_before_and_after():
    m, X = net()
    y = m(X)[:, 0].detach()
    p, path = ks.prune(m, X, y, tol=0.3, batch=2)
    d = path.parameters()
    assert d["before"]["edges"] == 12 and d["after"]["edges"] == ks.active_structure(p)[0]
    assert d["before"]["coefficients"] == 12 * 6 and d["after"]["coefficients"] == d["after"]["edges"] * 6
    assert d["removed_edges"] == 12 - d["after"]["edges"] and d["total_change"] == path.steps[-1].total_change
    assert d["settings"]["batch"] == 2 and d["settings"]["tol"] == 0.3 and d["before"]["error"] is not None


# ---- figures and descriptive parameters -----------------------------------------------------------------------
def test_prune_figures_are_written_in_both_themes(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    from kanscope import viz
    m, X = net((3, 3, 1))
    y = m(X)[:, 0].detach()
    p, path = ks.prune(m, X, y, tol=0.3, batch=2)
    out = viz.render_prune(path, X, tmp_path / "run", input_names=["a", "b", "c"], formats=("png",), dpi=60)
    assert set(out) == {"path", "costs", "network_before", "network_after", "edges_before", "edges_after", "parameters"}
    for th in ("editorial", "modern"):
        for name in ("path", "costs", "network_before", "network_after", "edges_before", "edges_after"):
            assert (tmp_path / th / f"run_{name}.png").exists()             # saved, so the overlap check passed
            assert (tmp_path / th / f"run_{name}_caveats.md").read_text().count("stopped because") == 1
    md = out["parameters"]["md"].read_text()
    assert "| edges | 12 |" in md and "stopped because" in md and "| step | action |" in md
    out2 = viz.render_prune(path, X, tmp_path / "run", formats=("png",), dpi=60)      # nothing is overwritten
    assert out2["parameters"]["md"] != out["parameters"]["md"]


def test_removed_edges_are_marked_absent_for_the_plots():
    from kanscope import viz
    m, X = net()
    p, _ = ks.prune(m, X, tol=0.3)
    specs = viz.layer_edges(p, X)
    assert any(s.present is not None and not s.present.all() for s in specs)
    assert all(s.present is None for s in viz.layer_edges(m, X))
