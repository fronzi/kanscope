# 2. Canonical form: when are two networks the same?

The same function can be written by many different KANs. Three operations change the parameters and the edge
plots, but not the output of the network:

1. move a constant from an edge to the bias of the node it feeds;
2. rescale or shift a hidden node, and let the next layer compensate;
3. swap two hidden nodes of the same layer.

Together these are called the *gauge* of the network. Two models that differ only by the gauge are the same model,
even if their plots look different. The *canonical form* picks one fixed way of writing each model, so that models
can be compared.

## Make a disguised copy of a model

```python
import numpy as np
import torch
import kanscope as ks

torch.set_default_dtype(torch.float64)
torch.manual_seed(0)
X = torch.rand(2000, 3) * 2 - 1
y = torch.exp(torch.sin(np.pi * X[:, 0]) + X[:, 1] ** 2)
box = (-torch.ones(3), torch.ones(3))

model = ks.KAN([3, 2, 1], K=8, seed=0, domain=box)
ks.fit(model, X, y, steps=1500)

copy = ks.random_gauge(model, torch.Generator().manual_seed(1))   # random constants, scales, shifts, swaps

def flat(m):
    return torch.cat([p.detach().flatten() for p in m.parameters()])

with torch.no_grad():
    print("largest difference between the parameters:", float((flat(model) - flat(copy)).abs().max()))
    print("largest difference between the outputs   :", float((model(X) - copy(X)).abs().max()))
```

Output:

```text
largest difference between the parameters: 4.055245932174958
largest difference between the outputs   : 2.886579864025407e-15
```

The parameters are very different, the outputs agree to rounding error. Anything you read from the parameters of
one of them (for example "the first hidden node is the important one") could be false for the other.

## Put both in canonical form

`canonicalize(model, X)` returns a new model and a report. The rules are: every edge has zero mean on the data,
every hidden node has zero mean and unit variance, its sign is fixed by its correlation with the output, and
the hidden nodes are sorted by how much they matter.

```python
c1, r1 = ks.canonicalize(model, X)
c2, r2 = ks.canonicalize(copy, X)
with torch.no_grad():
    print("largest difference between canonical parameters:", float((flat(c1) - flat(c2)).abs().max()))
    print("largest difference between canonical outputs   :", float((c1(X) - c2(X)).abs().max()))
print()
print(r1.summary())
```

Output:

```text
largest difference between canonical parameters: 7.771561172376096e-16
largest difference between canonical outputs   : 2.1094237467877974e-15

min |Corr(x_j,f)|=0.938  min sign statistic=0.938  min order gap=0.831  min importance=0.123  min Var ratio=0.995  clean=True
```

After canonicalisation the two models are the same, parameter by parameter.

The last line is the report. `clean=True` means that no problem was found. The numbers are safety margins:
how strongly each hidden node correlates with the output (used to fix its sign), how far apart the nodes are in
the ordering (`order gap`), and how far each node is from being dead (`importance`, `Var ratio`).

Read the report before trusting a canonical form. It tells you if a hidden node is nearly dead, if a sign could
not be fixed, or if two nodes are almost tied in the ordering. In those cases a tiny change of the model can flip
the canonical form, and comparisons between models become unreliable. The *margins* say how far the model is from
such a flip.

## Quantities that do not depend on the gauge

The *variance share* of an edge is the part of the variance of its target node that the edge explains. It is the
same for every gauge copy.

```python
for name, m in (("model", model), ("copy", copy)):
    shares = ks.variance_shares(m, X)
    print(name, "- shares into the output node:", np.round(shares[-1].numpy().ravel(), 4))
```

Output:

```text
model - shares into the output node: [0.8005 0.1995]
copy - shares into the output node: [0.1995 0.8005]
```

The two lines contain the same numbers; the order differs only if the copy swapped the hidden nodes.
The shares of the edges entering one node add up to 1. A share can be negative, or larger than 1, when two edges
partly cancel each other.

## What the canonical form does not do

It removes the three operations listed above, nothing more. Two trainings with different random seeds can end in
*really* different solutions that are equally accurate. The canonical form will then show two different models,
correctly. Chapter 5 deals with that case.

Next: [3. Identifiability](03_identifiability.md)
