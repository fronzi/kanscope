# Quickstart

Train a small KAN on a function with a known answer, then ask three questions about it. The script is
[`examples/quickstart.py`](https://github.com/fronzi/kanscope/blob/main/examples/quickstart.py).

## The data and the model

```python
import numpy as np, torch
import kanscope as ks

torch.set_default_dtype(torch.float64)
torch.manual_seed(0)

# y = exp(sin(pi x1) + x2^2); x3 is irrelevant
X = torch.rand(2000, 3) * 2 - 1
y = torch.exp(torch.sin(np.pi * X[:, 0]) + X[:, 1] ** 2)
box = (-torch.ones(3), torch.ones(3))

model = ks.KAN([3, 1, 1], K=8, seed=0, domain=box)
ks.fit(model, X, y, steps=3000, support=box)
```

`[3, 1, 1]` means three inputs, one hidden node, one output. `K=8` is the number of basis functions of each edge.
`support=box` keeps the hidden node inside its domain over the whole input box; the exact Sobol indices need it.

## 1. Is the explanation determined by the data?

```python
print(ks.local_identifiability(model, X).summary())
```

An excess of 0 means that, near this solution, the edges are determined up to the known equivalent rewritings (the
gauge). It is a local statement: other seeds can still find other solutions. See [Identifiability](manual/03_identifiability.md)
and [Several seeds](manual/05_basins.md).

## 2. How much does each input matter?

```python
print(ks.sobol(model).summary(["x1", "x2", "x3"]))
```

For this model the total Sobol indices are 0.814, 0.259 and 0.000. The true values for the function are 0.816, 0.262 and 0.
They are exact for the *model* (no sampling), for polynomial KANs of depth up to 2 with independent inputs. See
[Importance of the inputs](manual/04_sobol.md).

## 3. Which formula is each edge?

```python
lp, forms = ks.symbolic_posterior(model, X, y)
for edge in forms.values():
    print(edge.summary(top=2))
```

Abridged output: the inner edges are `1.302*sin(3.139*x + ...)` and `1.311*x**2 + ...` with probability at least 0.98; the
x3 edge is "absent" (0.995); the outer edge is `exp` (0.60) with `tanh` as the alternative (0.35).

A label means "indistinguishable from this form on the range of the data", not "is this form". Here the outer edge is
not decided between `exp` and `tanh`, and the output says so. See [Formulas for the edges](manual/06_symbolic.md).

!!! note "With a hidden layer, refine first"
    For models with a hidden layer, version 0.1.2 recommends `ks.polish` after `ks.fit`, a check with `ks.convergence`,
    and `symbolic_posterior(..., gauge="canonical")`. The reason and the measured effect are in
    [Uncertainty bands of an edge](manual/10_edge_bands.md) and in [Validation](validation.md).

## Next

The [Tutorial](manual/01_first_steps.md) draws this network and its edges. The [Gallery](gallery/index.md) shows every figure.
