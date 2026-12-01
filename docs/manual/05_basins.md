# 5. Several seeds: solution basins

Train the same architecture on the same data with different random seeds. Often the models are equally accurate
but **not** the same, even after the canonical form of chapter 2. They sit in different *basins*: different
internal solutions for the same data.

If you look at one seed only, you cannot know which basin you are in, or that there are several.
`basins` trains nothing: you give it the trained models and it groups them.

## Train a few models

```python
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
```

Output:

```text
8 models trained
```

## Group them

The distance between two models compares their hidden nodes after canonicalisation: 0 means the same hidden
nodes, larger values mean different ones. Models closer than `cut` end up in the same basin.

```python
report = ks.basins(models, X, X_test=X_test, y_test=target(X_test), names=list(range(8)))
print(report.summary(["x1", "x2", "x3"]))
print("the grouping is the same for any cut in:", tuple(round(float(c), 4) for c in report.cut_range))
```

Output:

```text
8 models, 2 basins at cut d=0.02 (same partition for cut in [0.00135, 0.245))
  A: 7/8 models [0, 1, 2, 3, 4, 5, 6], within d max 1.8e-03, test RMSE 0.05967 (median); importance x1 0.763±0.004, x2 0.237±0.004, x3 0.000±0.000
  B: 1/8 models [7], within d max 0.0e+00, test RMSE 0.08372 (median); importance x1 0.882±0.000, x2 0.118±0.000, x3 0.000±0.000
  1 basin(s) with a single model: not reproduced by any other seed
the grouping is the same for any cut in: (0.0014, 0.2445)
```

```python
viz.render(viz.plot_basins, report, stem="figures/basins", formats=("png",), dpi=200,
           plot_kwargs={"input_names": ["$x_1$", "$x_2$", "$x_3$"]},
           caveats=["Eight KANs [3,2,1] (seeds 0-7, 1500 steps) on exp(sin(pi x1) + x2^2); 2000 uniform points, no noise.",
                    "Importance in panel (b) is a parameter-level quantity (product of variance shares along paths), "
                    "not a Sobol index.", "One target and one training budget: an illustration, not a general result."])
```

![basins](figures/editorial/basins.png)

*Same figure in the other theme: [modern](figures/modern/basins.png).*

Caveats of this figure:

- Eight KANs [3,2,1] (seeds 0-7, 1500 steps) on exp(sin(pi x1) + x2^2); 2000 uniform points, no noise.
- Importance in panel (b) is a parameter-level quantity (product of variance shares along paths), not a Sobol index.
- One target and one training budget: an illustration, not a general result.

How to read the figure:

- **(a)** distance between every pair of models. Blocks on the diagonal are basins (A is the largest).
- **(b)** importance of each input in each basin, read from the parameters.
- **(c)** test error of every model.

What to look for:

- **One basin**: the seeds agree, and the edge-level explanation is reproducible.
- **Several basins with similar test error**: the data do not choose between them. Report all of them; do not pick
  the one you like.
- **A basin with a single model**: a solution that no other seed found.
- A wide `cut_range` means that the grouping is clear and does not depend on the threshold.

## What stays the same across basins

The Sobol indices of chapter 4 belong to the function, so they should agree across basins whenever the models are
equally accurate.

```python
for i, m in enumerate(models):
    r = ks.sobol(m)
    print(f"seed {i}  basin {'ABCDEFGH'[report.labels[i]]}  total indices {np.round(r.total[0], 3)}  ({r.method})")
```

Output:

```text
seed 0  basin A  total indices [0.817 0.256 0.   ]  (moments)
seed 1  basin A  total indices [0.818 0.258 0.   ]  (moments)
seed 2  basin A  total indices [0.817 0.259 0.   ]  (moments)
seed 3  basin A  total indices [0.817 0.258 0.   ]  (moments)
seed 4  basin A  total indices [0.818 0.258 0.   ]  (moments)
seed 5  basin A  total indices [0.817 0.259 0.   ]  (moments)
seed 6  basin A  total indices [0.817 0.259 0.   ]  (moments)
seed 7  basin B  total indices [0.816 0.255 0.   ]  (moments)
```

This is the main practical message of the library: **numbers computed from the function are stable across seeds;
numbers read from the parameters are stable only inside one basin.**

Next: [6. Formulas for the edges](06_symbolic.md)
