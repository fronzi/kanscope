![kanscope](assets/logo.png#only-light){ width="440" }
![kanscope](assets/logo-dark.png#only-dark){ width="440" }

# What a trained KAN actually determines

A trained Kolmogorov–Arnold network (KAN) can be written in infinitely many equivalent ways: constants can move between
edges, hidden nodes can be rescaled and reordered. Different training runs can also land in different solutions. Reading
the edge functions of one run "as they are" is therefore not a reliable explanation.

kanscope provides tools that say what is determined by the model and the data.

| tool | what it answers |
|---|---|
| `canonicalize` | one standard form per model: equivalent parametrisations become identical |
| `local_identifiability`, `architecture_certificate` | are the edges determined by the data, and if not, why |
| `sobol`, `sobol_dependent` | how much of the output variance each input explains |
| `basins` | do different seeds find the same solution, and what does each solution say |
| `pi_groups`, `DimensionalKAN`, `homogeneity_residual` | models that respect physical units, and a units check for any model |
| `symbolic_posterior` | probability of each symbolic form (sin, exp, …, "absent", "unknown") for every edge |
| `kanscope.viz` | publication figures in two themes, with data and caveat files |
| `prune`, `prune_to_unique` (beta, experimental) | remove edges, inputs and nodes, with the change of the function recorded at every step |
| `uniqueness_regime`, `check_hypotheses`, `detect_width` (beta, experimental) | what is proved about global uniqueness for networks [n, m, 1], and how far a network is from the hypotheses |

!!! warning "Which version these pages describe"
    The stable version is **0.1.3** (`pip install kanscope`). These pages describe the pre-release **0.2.0b1**
    (`pip install --pre kanscope`). The guides use only functions of 0.1.3, except the
    [pruning guide](manual/11_pruning.md). Functions that exist only in the pre-release are listed
    apart in the [Reference](reference/index.md), and several of them are experimental: read their measured limits in the
    [changelog](changelog.md).

!!! note "Read the limits first"
    Every tool has cases where it fails or does not decide. They are listed in [Limits](limits.md) and measured in
    [Validation](validation.md). Read them before you rely on a result.

## Install

```bash
pip install kanscope
```

More options: [Install](install.md).

## A first look

```python
import numpy as np, torch
import kanscope as ks

torch.set_default_dtype(torch.float64)
X = torch.rand(2000, 3) * 2 - 1
y = torch.exp(torch.sin(np.pi * X[:, 0]) + X[:, 1] ** 2)       # x3 is irrelevant
box = (-torch.ones(3), torch.ones(3))

model = ks.KAN([3, 1, 1], K=8, seed=0, domain=box)
ks.fit(model, X, y, steps=3000, support=box)

print(ks.local_identifiability(model, X).summary())            # is the explanation determined?
print(ks.sobol(model).summary(["x1", "x2", "x3"]))             # exact Sobol indices
```

The [Quickstart](quickstart.md) explains each line, and the [Tutorial](manual/01_first_steps.md) goes step by step.

## Where to go

- New to the library: [Quickstart](quickstart.md), then the [Tutorial](manual/01_first_steps.md).
- A specific question: the [Guides](manual.md), one per tool.
- What the figures look like: the [Gallery](gallery/index.md).
- How far to trust a result: [Validation](validation.md) and [Limits](limits.md).
- Every function: the [Reference](reference/index.md).

## How to cite

Cite the version you used. The record of all versions is [10.5281/zenodo.24672421](https://doi.org/10.5281/zenodo.24672421);
version 0.1.3 is [10.5281/zenodo.25511730](https://doi.org/10.5281/zenodo.25511730), and that record lists the DOI of every other version. The file
[CITATION.cff](https://github.com/fronzi/kanscope/blob/main/CITATION.cff) has the details. Licence: BSD-3-Clause.
See also [Related work](related-work.md) for the papers this library builds on.
