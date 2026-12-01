# 1. First steps: train a KAN and look at it

A Kolmogorov–Arnold network (KAN) is a network in which every connection ("edge") carries a small function of
one variable, and every node adds up what it receives. To understand a trained KAN you look at these edge functions.

This chapter trains a small KAN on a function we know, checks its accuracy and draws it.
All the code on this page runs in well under a minute on a laptop.

## The data

We use a target with a known structure: `y = exp(sin(pi*x1) + x2**2)`. The third input, `x3`, does nothing.
A good interpretation tool should find a sine for `x1`, a parabola for `x2`, nothing for `x3`, and an exponential
on top.

```python
import numpy as np
import torch
import kanscope as ks

torch.set_default_dtype(torch.float64)      # kanscope is tested in double precision
torch.manual_seed(0)

def target(X):
    return torch.exp(torch.sin(np.pi * X[:, 0]) + X[:, 1] ** 2)

X = torch.rand(2000, 3) * 2 - 1             # training inputs, uniform in [-1, 1]^3
y = target(X)
X_test = torch.rand(2000, 3) * 2 - 1
y_test = target(X_test)
print(X.shape, y.shape)
```

Output:

```text
torch.Size([2000, 3]) torch.Size([2000])
```

## The model

`KAN([3, 1, 1])` means 3 inputs, one hidden node, one output. `K=8` is the number of basis functions per edge
(Legendre polynomials up to degree 7 by default). `domain` is the box where the inputs live.

`fit(..., support=box)` tells the training that the model must be valid on the whole box, not only on the training
points. You need this if you want exact Sobol indices later (chapter 4).

```python
box = (-torch.ones(3), torch.ones(3))
model = ks.KAN([3, 1, 1], K=8, seed=0, domain=box)
history = ks.fit(model, X, y, steps=3000, support=box)

def nrmse(m, X, y):
    """Root-mean-square error divided by the standard deviation of the target."""
    with torch.no_grad():
        return float(((m(X).squeeze(-1) - y) ** 2).mean().sqrt() / y.std())

print(f"number of parameters: {sum(p.numel() for p in model.parameters())}")
print(f"train nRMSE: {nrmse(model, X, y):.4f}")
print(f"test  nRMSE: {nrmse(model, X_test, y_test):.4f}")
```

Output:

```text
number of parameters: 34
train nRMSE: 0.0419
test  nRMSE: 0.0431
```

The test error is close to the training error, so the model did not just memorise the data.
The nRMSE is the error divided by the spread of the target: 0.04 means an error of 4% of that spread.

## Draw the network

Before drawing, we put the model in its *canonical form* with `canonicalize` (chapter 2 explains why).
`viz.layer_edges` collects what is needed for the plots. `viz.render` draws the figure in both visual themes
and saves, next to each image, the plotted data and a file of caveats.

```python
from kanscope import viz

canonical, report = ks.canonicalize(model, X)
edges = viz.layer_edges(canonical, X)
note = ["Synthetic target exp(sin(pi x1) + x2^2), x3 irrelevant; 2000 uniform points, no noise. One model, seed 0."]
viz.render(viz.plot_network, edges, stem="figures/first_network", formats=("png",), dpi=200,
           plot_kwargs={"layer_names": ["input", "hidden", "output"]}, caveats=note)
print(report.summary())
```

Output:

```text
min |Corr(x_j,f)|=0.939  min sign statistic=0.939  min order gap=inf  min importance=1  min Var ratio=1  clean=True
```

![first_network](figures/editorial/first_network.png)

*Same figure in the other theme: [modern](figures/modern/first_network.png).*

Caveats of this figure:

- Synthetic target exp(sin(pi x1) + x2^2), x3 irrelevant; 2000 uniform points, no noise. One model, seed 0.

How to read the diagram:

- each box shows the function on one edge;
- a thick, dark line means the edge carries a large share of the variation of the node it feeds;
- a grey line means the edge carries almost nothing (here: `x3`).

## Draw every edge function

```python
viz.render(viz.plot_edges, edges, stem="figures/first_edges", formats=("png",), dpi=200, caveats=note)
```

![first_edges](figures/editorial/first_edges.png)

*Same figure in the other theme: [modern](figures/modern/first_edges.png).*

Caveats of this figure:

- Synthetic target exp(sin(pi x1) + x2^2), x3 irrelevant; 2000 uniform points, no noise. One model, seed 0.

How to read these panels:

- the curve is the edge function; `s` in the corner is its share of the variance of the target node;
- the grey histogram at the bottom shows where the data are;
- a shaded area with a dashed curve is *extrapolation*: no data there, so do not trust the curve.

You can already see the sine for `x1`, the parabola for `x2`, the flat line for `x3` and the exponential-like
outer edge. The next chapters make this quantitative.

## Things that often go wrong

- **Inputs outside the domain.** Values outside `domain` are clipped. Give the true range of your inputs.
- **Single precision.** Call `torch.set_default_dtype(torch.float64)` first; the rank tests of chapter 3 need it.
- **Noisy data.** Without regularisation a KAN fits the noise. See chapter 9.

Next: [2. Canonical form](02_canonical_form.md)
