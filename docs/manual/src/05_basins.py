# %% md
# # 5. Several seeds: solution basins
#
# Train the same architecture on the same data with different random seeds. Often the models are equally accurate
# but **not** the same, even after the canonical form of chapter 2. They sit in different *basins*: different
# internal solutions for the same data.
#
# If you look at one seed only, you cannot know which basin you are in, or that there are several.
# `basins` trains nothing: you give it the trained models and it groups them.
#
# ## Train a few models
# %%
import numpy as np
import torch
import kanscope as ks
from kanscope import viz

torch.set_default_dtype(torch.float64)
torch.manual_seed(0)
X = torch.rand(2000, 3) * 2 - 1
target = lambda Z: torch.exp(torch.sin(np.pi * Z[:, 0]) + Z[:, 1] ** 2)
y = target(X)
X_test = torch.rand(2000, 3) * 2 - 1
box = (-torch.ones(3), torch.ones(3))

models = []
for seed in range(8):
    m = ks.KAN([3, 2, 1], K=8, seed=seed, domain=box)     # two hidden nodes: one more than the target needs
    ks.fit(m, X, y, steps=1500, support=box)
    models.append(m)
print(len(models), "models trained")
# %% md
# ## Group them
#
# The distance between two models compares their hidden nodes after canonicalisation: 0 means the same hidden
# nodes, larger values mean different ones. Models closer than `cut` end up in the same basin.
# %%
report = ks.basins(models, X, X_test=X_test, y_test=target(X_test), names=list(range(8)))
print(report.summary(["x1", "x2", "x3"]))
print("the grouping is the same for any cut in:", tuple(round(float(c), 4) for c in report.cut_range))
# %%
viz.render(viz.plot_basins, report, stem="figures/basins", formats=("png",), dpi=200,
           plot_kwargs={"input_names": ["$x_1$", "$x_2$", "$x_3$"]},
           caveats=["Eight KANs [3,2,1] (seeds 0-7, 1500 steps) on exp(sin(pi x1) + x2^2); 2000 uniform points, no noise.",
                    "Importance in panel (b) is a parameter-level quantity (product of variance shares along paths), "
                    "not a Sobol index.", "One target and one training budget: an illustration, not a general result."])
# %% md
# How to read the figure:
#
# - **(a)** distance between every pair of models. Blocks on the diagonal are basins (A is the largest).
# - **(b)** importance of each input in each basin, read from the parameters.
# - **(c)** test error of every model.
#
# What to look for:
#
# - **One basin**: the seeds agree, and the edge-level explanation is reproducible.
# - **Several basins with similar test error**: the data do not choose between them. Report all of them; do not pick
#   the one you like.
# - **A basin with a single model**: a solution that no other seed found.
# - A wide `cut_range` means that the grouping is clear and does not depend on the threshold.
#
# ## What stays the same across basins
#
# The Sobol indices of chapter 4 belong to the function, so they should agree across basins whenever the models are
# equally accurate.
# %%
for i, m in enumerate(models):
    r = ks.sobol(m)
    print(f"seed {i}  basin {'ABCDEFGH'[report.labels[i]]}  total indices {np.round(r.total[0], 3)}  ({r.method})")
# %% md
# This is the main practical message of the library: **numbers computed from the function are stable across seeds;
# numbers read from the parameters are stable only inside one basin.**
#
# Next: [6. Formulas for the edges](06_symbolic.md)
