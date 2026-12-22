<p align="center">
  <img src="https://raw.githubusercontent.com/fronzi/kanscope/v0.1.0/docs/assets/kanscope_logo_800.png" alt="kanscope" width="560">
</p>

# kanscope

**Gauge-invariant interpretability of Kolmogorov–Arnold networks (KANs).**

A trained KAN can be written in infinitely many equivalent ways (constants can move between edges, hidden nodes can
be rescaled and reordered), and different training runs can land in different solutions. Reading the edge
functions of one run "as they are" is therefore not a reliable explanation. kanscope provides tools that say what
is actually determined by the model and the data:

| tool | what it answers |
|---|---|
| `canonicalize` | one standard form per model: equivalent parametrisations become identical |
| `local_identifiability`, `architecture_certificate` | are the edges determined by the data, and if not, why |
| `sobol`, `sobol_dependent` | how much of the output variance each input explains (exact for depth ≤ 2 polynomial KANs with independent inputs; nearest-neighbour estimates under the joint data distribution) |
| `basins` | do different seeds find the same solution, and what does each solution say |
| `pi_groups`, `DimensionalKAN`, `homogeneity_residual` | dimensional analysis: models that respect units by construction, and a units check for any model |
| `symbolic_posterior` | probability of each symbolic form (sin, exp, …, "absent", "unknown") for every edge |
| `kanscope.viz` | publication figures in two themes, with data and caveat files |

Status: **beta**. The stable version is 0.1.3 ([10.5281/zenodo.25511730](https://doi.org/10.5281/zenodo.25511730)). This is the pre-release **0.2.0b1**: the functions it adds are
opt-in and several are experimental: read their measured limits in the [changelog](https://github.com/fronzi/kanscope/blob/main/CHANGELOG.md). All versions on Zenodo: [10.5281/zenodo.24672421](https://doi.org/10.5281/zenodo.24672421).

## Install

```bash
pip install kanscope          # the stable version, 0.1.3
pip install --pre kanscope    # the pre-release 0.2.0b1, with the functions marked "beta" above
```

From a clone, for development: `pip install -e .[dev]`

**User manual with runnable examples:** [docs/manual](https://github.com/fronzi/kanscope/blob/main/docs/manual/README.md)

**The whole library in one notebook**, with outputs and figures: [examples/kanscope_tutorial.ipynb](https://github.com/fronzi/kanscope/blob/main/examples/kanscope_tutorial.ipynb)

## Quick start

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
lp, forms = ks.symbolic_posterior(model, X, y)                 # symbolic form of each edge
for edge in forms.values():
    print(edge.summary(top=2))
```

Output of `examples/quickstart.py` (abridged): Sobol total indices 0.814, 0.259, 0.000 (true values 0.816, 0.262, 0);
inner edges `1.302*sin(3.139*x + ...)` and `1.311*x**2 + ...` with probability ≥ 0.98; x3 edge "absent" (0.995);
outer edge `exp` (0.60) with `tanh` as the alternative (0.35).

## Gallery

Every plot type in `kanscope.viz`, made by [`examples/gallery.py`](https://github.com/fronzi/kanscope/blob/main/examples/gallery.py) on the quick-start data
and model. Each figure is written in two themes with the same content (`modern`, shown here, and `editorial`), as PDF and PNG,
with a JSON file of the plotted data and a caveats file: see [`docs/gallery/`](https://github.com/fronzi/kanscope/tree/main/docs/gallery). These are
illustrations of the plot types on one function; they are not a validation.

**`plot_network`**: the network after `canonicalize`. One box per edge shows its function; line width and opacity
scale with the edge's share of the variance |s|, and the colour gives its sign.

<img src="https://raw.githubusercontent.com/fronzi/kanscope/main/docs/gallery/modern/network.png" alt="plot_network" width="760">

**`plot_edges`**: every edge function on the range of its input, with the input density (grey) and the
extrapolation region (dashed). The x3 edge is flagged as negligible.

<img src="https://raw.githubusercontent.com/fronzi/kanscope/main/docs/gallery/modern/edges.png" alt="plot_edges" width="760">

**`plot_sobol`**: (a) first-order and total Sobol indices of the model, here exact (closed form), with a Monte Carlo
estimate on the true function as reference; (b) second-order interactions.

<img src="https://raw.githubusercontent.com/fronzi/kanscope/main/docs/gallery/modern/sobol.png" alt="plot_sobol" width="560">

**`plot_edge_forms`**: (a) one edge with its 95% Laplace band and the most probable symbolic forms; (b) the
posterior probability of each form. Here the outer edge: `exp` 0.60, `tanh` 0.35.

<img src="https://raw.githubusercontent.com/fronzi/kanscope/main/docs/gallery/modern/edge_forms.png" alt="plot_edge_forms" width="560">

**`plot_basins`**: eight seeds (model number = seed) of a KAN [3, 2, 1] on the same data. (a) distance between the
explanations of every pair of models; (b) input importance in each basin; (c) test error of each model. Seven
seeds share basin A; seed 7 alone finds a different solution, with a larger test error.

<img src="https://raw.githubusercontent.com/fronzi/kanscope/main/docs/gallery/modern/basins.png" alt="plot_basins" width="760">

Every figure is checked for overlapping text when it is saved (`kanscope.viz.check_figure`). To make the figures
in your own project: `kanscope.viz.render(plot_fn, ..., stem="path/name")`.

## What it does not do

Read [docs/validation.md](https://github.com/fronzi/kanscope/blob/main/docs/validation.md) before relying on a result. In short:
- Exact Sobol indices assume independent inputs and a polynomial KAN of depth ≤ 2. For correlated real data use
  `sobol_dependent` (a nearest-neighbour estimate that depends on the neighbourhood size).
- A symbolic label means "indistinguishable from this form on the data range", not "is this form".
- Zero excess in `local_identifiability` is local: different seeds can still give different explanations
  (use `basins`).
- The Laplace posterior behind `symbolic_posterior` is local to one solution.

## Related work

kanscope builds on, and should be read together with, the following work (see `docs/related-work.md` for what each
covers): the scale and shift non-identifiability of two-layer KAN components (Liu, Chatzi, Lai, arXiv:2509.19830);
exact functional ANOVA of boosted Kolmogorov–Arnold units on a grid (Cheon, Joo, Lee, arXiv:2611.25942);
nearest-neighbour estimation of variance-based indices with dependent inputs (Broto, Bachoc, Depecker,
arXiv:1812.09168); reparametrisation-invariant Laplace approximations (Roy et al., arXiv:2406.03334; Pal, Rai,
arXiv:2611.12031); clustering of equally good models by their explanations (Zuin, Veloso, arXiv:2509.09073).
What is specific to kanscope is the combination for KANs of any depth, the closed-form (grid-free) Sobol indices
for polynomial edges, the per-edge symbolic posterior, and the pre-specified validation.

## Licence and citation

BSD-3-Clause, see [LICENSE](https://github.com/fronzi/kanscope/blob/main/LICENSE). To cite, see [CITATION.cff](https://github.com/fronzi/kanscope/blob/main/CITATION.cff).
