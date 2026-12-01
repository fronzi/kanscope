# 4. Importance of the inputs: Sobol indices

A Sobol index says which fraction of the variance of the output is due to an input.

- The **first-order** index of `x1` is the fraction explained by `x1` alone.
- The **total** index of `x1` also counts what `x1` does together with the other inputs.
- The difference between the two is the *interaction* share of `x1`.

Sobol indices are properties of the *function*, not of the parameters. Two models that compute the same function
have the same indices, whatever their hidden nodes look like. This makes them the safest numbers to report.

For a KAN with one hidden layer and polynomial edges, kanscope computes them **exactly**, from the coefficients,
with no sampling.

## Exact indices of a trained model

```python
import numpy as np
import torch
import kanscope as ks
from kanscope import viz

torch.set_default_dtype(torch.float64)
torch.manual_seed(0)
X = torch.rand(2000, 3) * 2 - 1
y = torch.exp(torch.sin(np.pi * X[:, 0]) + X[:, 1] ** 2)
box = (-torch.ones(3), torch.ones(3))

model = ks.KAN([3, 1, 1], K=8, seed=0, domain=box)
ks.fit(model, X, y, steps=3000, support=box)

report = ks.sobol(model)                      # inputs uniform and independent on the box
print(report.summary(["x1", "x2", "x3"]))
print("exact:", report.exact, "| method:", report.method)
```

Output:

```text
Sobol indices, output 0: method=moments (exact), measure=uniform, Var f=1.94365
   input     first     total
      x1   0.74110   0.81355
      x2   0.18644   0.25889
      x3   0.00001   0.00001
sum of first-order = 0.92755 (1 - this = interaction share)
exact: True | method: moments
```

`method=moments` and `exact=True` mean that the closed formula was used. The first-order indices do not add up
to 1: the rest is the interaction between `x1` and `x2`, created by the exponential.

## Compare with the true answer

For this target the true indices are known (kanscope ships a few such test problems in `kanscope.benchmarks`).

```python
truth = ks.benchmarks.TASKS["composition"].truth()
print("true first-order:", np.round(truth.first, 4))
print("true total      :", np.round(truth.total, 4))
print("largest error of the model:", float(np.abs(report.total[0] - truth.total).max().round(4)))

viz.render(viz.plot_sobol, report, stem="figures/sobol_exact", formats=("png",), dpi=200,
           plot_kwargs={"input_names": ["$x_1$", "$x_2$", "$x_3$"],
                        "reference": {"first": truth.first, "total": truth.total, "label": "true value"}},
           caveats=["Synthetic target exp(sin(pi x1) + x2^2), x3 irrelevant; uniform independent inputs; no noise.",
                    "Indices of the fitted model (exact closed form); grey diamonds: indices of the true function.",
                    "One model, seed 0."])
```

Output:

```text
true first-order: [0.7383 0.184  0.    ]
true total      : [0.816  0.2617 0.    ]
largest error of the model: 0.0028
```

![sobol_exact](figures/editorial/sobol_exact.png)

*Same figure in the other theme: [modern](figures/modern/sobol_exact.png).*

Caveats of this figure:

- Synthetic target exp(sin(pi x1) + x2^2), x3 irrelevant; uniform independent inputs; no noise.
- Indices of the fitted model (exact closed form); grey diamonds: indices of the true function.
- One model, seed 0.

How to read the figure: filled circle = first-order index, open circle = total index, the bar between them is the
interaction share. The right panel gives the interaction of each pair of inputs.

## When the exact formula is not available

The exact formula needs: independent inputs, polynomial edges (the default), at most one hidden layer, and no
clipping of the hidden nodes anywhere in the box (this is what `fit(..., support=box)` takes care of).
Otherwise `sobol` falls back to another method and says so. Here is a deeper model.

```python
deep = ks.KAN([3, 2, 2, 1], K=5, seed=0, domain=box)
ks.fit(deep, X, y, steps=1500, support=box)
r_deep = ks.sobol(deep)
print("method:", r_deep.method, "| exact:", r_deep.exact)
print(r_deep.summary(["x1", "x2", "x3"]))
```

Output:

```text
method: quadrature | exact: True
Sobol indices, output 0: method=quadrature (exact), measure=uniform, Var f=1.93945
   input     first     total
      x1   0.74209   0.81701
      x2   0.18299   0.25790
      x3   0.00000   0.00001
sum of first-order = 0.92509 (1 - this = interaction share)
! exactness of the quadrature assumes no clamping; checked on 40000 points only
```

With few inputs the fallback is a numerical integration (`quadrature`), still exact for polynomial edges; note the
warning about clipping in the last line. With many inputs the fallback is Monte Carlo (`mc`): then the result is
an estimate with confidence intervals, and `exact` is `False`. Always look at `method` and `exact`.

## Correlated inputs (real data)

The indices above assume that the inputs are independent. Real descriptors are usually correlated, and then the
classical indices describe combinations of inputs that never occur in the data.

`sobol_dependent` works directly on your data points and returns two numbers per input:

- `first_full`: how much of the output you can predict from this input alone. It *includes* what the input shares
  with the inputs correlated with it.
- `total_ind`: how much is lost if only this input is unknown. It is what the input explains *on its own*.

Example: three correlated inputs and a simple linear function, for which the true values can be computed.

```python
rng = np.random.default_rng(0)
S = np.array([[1.0, 0.8, 0.0], [0.8, 1.0, 0.0], [0.0, 0.0, 1.0]])     # x1 and x2 are strongly correlated
beta = np.array([1.0, 0.5, -1.0])
Xc = rng.multivariate_normal(np.zeros(3), S, 4000)

dep = ks.sobol_dependent(lambda Z: Z @ beta, Xc, k=30)
print(dep.summary(["x1", "x2", "x3"]))

V = beta @ S @ beta
print("true first_full:", np.round((S @ beta) ** 2 / np.diag(S) / V, 3))
print("true total_ind :", np.round(beta ** 2 / np.diag(np.linalg.inv(S)) / V, 3))
```

Output:

```text
dependent-input indices (joint data distribution, n=4000, k=30), Var f=3.0333
             input  first (full)  total (indep.)
                x1        0.6458          0.1242
                x2        0.5543          0.0300
                x3        0.2887          0.3212
true first_full: [0.643 0.554 0.328]
true total_ind : [0.118 0.03  0.328]
```

`x1` and `x2` have a large `first_full` because each one carries information about the other, but a small
`total_ind`: once you know one, the other adds little. `x3` is independent of the others, so its two true values
are equal. The estimates for `x3` differ a little from each other and from the truth: that difference shows the
size of the estimation error you should expect.

To use it on a trained KAN, pass the model as the function:
`ks.sobol_dependent(lambda Z: model(torch.as_tensor(Z)).detach().numpy()[:, 0], X_numpy, k=30)`.

Warnings for `sobol_dependent`:

- it is a nearest-neighbour *estimate*, and it depends on the number of neighbours `k`. Repeat it with two or
  three values of `k` and report how much it moves;
- the two numbers are not a decomposition: they need not add up to 1;
- it was validated on cases with up to three inputs.

Next: [5. Several seeds](05_basins.md)
