"""Gallery of every plot type in kanscope.viz, in both themes, for the README.

The data and model are those of examples/quickstart.py: y = exp(sin(pi x1) + x2^2) on [-1, 1]^3, x3 irrelevant,
no noise, KAN [3, 1, 1] with K = 8, seed 0. The basin plot needs several training runs, so it uses eight seeds of a
wider model [3, 2, 1] on the same data. One function and few seeds: this illustrates the plot types; it is not a
validation (see docs/validation.md for that).

Usage:  python examples/gallery.py [OUTDIR]        (default docs/gallery)
Plots whose files already exist are skipped (resume); existing files are never overwritten.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
import torch

import kanscope as ks
from kanscope import viz

torch.set_default_dtype(torch.float64)
NAMES = ["x1", "x2", "x3"]
SAVE = dict(formats=("pdf", "png"), dpi=200, meta={"script": "examples/gallery.py"})   # README size
BOX = (-torch.ones(3), torch.ones(3))


def truth(X):
    X = np.asarray(X)
    return np.exp(np.sin(np.pi * X[:, 0]) + X[:, 1] ** 2)


def data(n, seed):
    g = torch.Generator().manual_seed(seed)
    X = torch.rand(n, 3, generator=g) * 2 - 1
    return X, torch.exp(torch.sin(np.pi * X[:, 0]) + X[:, 1] ** 2)


def single_model_plots(out, X, y, Xt, yt):
    """plot_network, plot_edges, plot_sobol, plot_edge_forms for the quick-start model."""
    m = ks.KAN([3, 1, 1], K=8, seed=0, domain=BOX)
    ks.fit(m, X, y, steps=3000, support=BOX)
    with torch.no_grad():
        nrmse = float(((m(Xt).squeeze(-1) - yt) ** 2).mean().sqrt() / yt.std())
    print(f"[3,1,1] seed 0: test nRMSE = {nrmse:.4g}")
    common = ["Data and model of examples/quickstart.py (y = exp(sin(pi x1) + x2^2), no noise, KAN [3,1,1], K = 8, "
              f"seed 0; test nRMSE {nrmse:.3g}). One model of one function: an illustration of the plot type."]

    # network diagram and edge functions, after canonicalization (the gauge-invariant reading of the edges)
    c, _ = ks.canonicalize(m, X)
    specs = viz.layer_edges(c, X, in_names=NAMES, out_names=["y"])
    viz.render(viz.plot_network, specs, stem=out / "network", title="plot_network", data={"nrmse": nrmse},
               plot_kwargs={"layer_names": ["input", "hidden", "output"]}, caveats=common, **SAVE)
    viz.render(viz.plot_edges, specs, stem=out / "edges", title="plot_edges", data={"nrmse": nrmse},
               caveats=common, **SAVE)

    # Sobol indices of the model, against a Monte Carlo estimate on the true function
    rep = ks.sobol(m, second_order=True)
    ref = ks.sobol_mc(truth, -np.ones(3), np.ones(3), n=2 ** 15)
    print(f"sobol ({rep.method}): first {np.round(rep.first, 3)}, total {np.round(rep.total, 3)}; "
          f"true function (MC): first {np.round(ref.first, 3)}, total {np.round(ref.total, 3)}")
    viz.render(viz.plot_sobol, rep, stem=out / "sobol", title="plot_sobol",
               plot_kwargs={"input_names": NAMES,
                            "reference": {"first": ref.first, "total": ref.total, "label": "true function (MC)"}},
               data={"first": rep.first, "total": rep.total, "ref_first": ref.first, "ref_total": ref.total},
               caveats=common + ["Reference: Saltelli/Jansen Monte Carlo on the true function, 2^15 points; it is an "
                                 "estimate with its own sampling error."], **SAVE)

    # symbolic posterior of the outer edge
    lp, res = ks.symbolic_posterior(m, X, y, edges=[(1, 0, 0)])
    ef = res[(1, 0, 0)]
    print("outer edge, top forms:", ef.ranked()[:3])
    viz.render(viz.plot_edge_forms, lp, ef, stem=out / "edge_forms", title="plot_edge_forms",
               plot_kwargs={"x_label": "hidden node (standardised)"}, data={"ranked": ef.ranked()},
               caveats=common + ["Laplace posterior local to this one solution; a symbolic label means "
                                 "'indistinguishable from this form on the data range'."], **SAVE)


def basin_plot(out, X, y, Xt, yt, n_seeds=8):
    """plot_basins over n_seeds training runs of KAN [3, 2, 1]."""
    models = []
    for s in range(n_seeds):
        m = ks.KAN([3, 2, 1], K=8, seed=s, domain=BOX)
        ks.fit(m, X, y, steps=2000, support=BOX)
        models.append(m)
    br = ks.basins(models, X, X_test=Xt, y_test=yt, names=[str(s) for s in range(n_seeds)])
    print(br.summary())
    viz.render(viz.plot_basins, br, stem=out / "basins", title="plot_basins", plot_kwargs={"input_names": NAMES},
               data={"distance": br.distance, "labels": br.labels},
               caveats=[f"{n_seeds} seeds (0 to {n_seeds - 1}) of KAN [3,2,1], K = 8, 2000 Adam steps, same data as "
                        "examples/quickstart.py. Basins are operational clusters at the default cut 0.02; a few "
                        "seeds of one function are an illustration, not a study of basin frequencies."], **SAVE)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    out = Path(argv[0] if argv else "docs/gallery")
    X, y = data(2000, 0)
    Xt, yt = data(2000, 1)
    done = lambda stem: (out / "modern" / f"{stem}.png").exists()
    if done("edge_forms"):
        print("network, edges, sobol, edge_forms: already made, skipped")
    else:
        single_model_plots(out, X, y, Xt, yt)
    if done("basins"):
        print("basins: already made, skipped")
    else:
        basin_plot(out, X, y, Xt, yt)


if __name__ == "__main__":
    main()
