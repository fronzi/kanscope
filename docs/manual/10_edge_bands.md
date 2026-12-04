# 10. How sure is the shape of an edge? Uncertainty bands

An edge plot shows one curve. With noisy data the curve is only known within a band. `laplace_posterior` gives
that band.

**Use `gauge="canonical"`.** There are two bands in the library:

- `gauge="complement"` is the band of version 0.1 and is still the default, so that old results can be reproduced.
  It is the band of a different quantity, and on inner edges it is far too wide (16 times in the example below).
- `gauge="canonical"` (new in 0.2) is the band of the curve that is actually plotted: the edge in canonical form.

## Example

A model with one hidden node. We look at the inner edge of `x1`, whose true shape we know.

```python
import numpy as np
import torch
import kanscope as ks

torch.set_default_dtype(torch.float64)
torch.manual_seed(0)
X = torch.rand(1500, 3) * 2 - 1
g = torch.sin(np.pi * X[:, 0]) + X[:, 1] ** 2                  # what the hidden node should learn; x3 does nothing
f = torch.exp(g)
y = f + 0.2 * f.std() * torch.randn(len(f))                    # noise: 20% of the spread of the target
box = (-torch.ones(3), torch.ones(3))

model = ks.KAN([3, 1, 1], K=8, seed=0, domain=box)
ks.fit(model, X, y, steps=3000, support=box)
posterior = ks.laplace_posterior(model, X, y)

grid = np.linspace(-0.9, 0.9, 7)
mean, sd_new = posterior.edge(0, 0, 0, grid, gauge="canonical")
_, sd_old = posterior.edge(0, 0, 0, grid, gauge="complement")
truth = np.sin(np.pi * grid) / float(g.std())                  # true canonical edge: the hidden node has unit spread
print("    x     edge   truth   90% band (canonical)   90% band (0.1 default)")
for x, m, t, a, b in zip(grid, mean, truth, sd_new, sd_old):
    print(f"{x:5.2f}  {m:6.3f}  {t:6.3f}          +-{1.64 * a:.3f}                +-{1.64 * b:.3f}")
print(f"the 0.1 band is {np.mean(sd_old / sd_new):.1f} times wider on average")
print(f"true edge inside the 90% canonical band at {int((np.abs(mean - truth) <= 1.64 * sd_new).sum())} of {len(grid)} points")
```

Output:

```text
    x     edge   truth   90% band (canonical)   90% band (0.1 default)
-0.90  -0.452  -0.404          +-0.054                +-0.298
-0.60  -1.200  -1.243          +-0.038                +-0.350
-0.30  -1.072  -1.058          +-0.027                +-0.334
-0.00  -0.042  -0.000          +-0.027                +-0.307
 0.30   1.065   1.058          +-0.013                +-0.436
 0.60   1.253   1.243          +-0.016                +-0.468
 0.90   0.382   0.404          +-0.029                +-0.342
the 0.1 band is 16.2 times wider on average
true edge inside the 90% canonical band at 5 of 7 points
```

Two things to notice. The old band is so wide that it says almost nothing. And the new band is narrow enough to
be wrong: here it contains the true edge at 5 points of 7, not at all of them. One example proves little (the
points of one curve are not independent), which is why we measured the coverage on many datasets (table below).

`edge(layer, target node, source node, x)` returns the curve and its standard deviation at the points `x`.
Multiply the standard deviation by 1.64 for a 90% band, by 1.96 for a 95% band. The band is pointwise: it is not a
band for the whole curve at once.

## Where the band can be trusted

We measured how often the 90% canonical band contains the true edge, on 180 synthetic datasets:

| Model and edge | Measured coverage (nominal 0.90) | Use it? |
|---|---|---|
| additive model, or one hidden node: **inner** edges | 0.90-0.93 (0.95-0.98 with very noisy data) | yes |
| one hidden node: **outer** edge | 0.72-0.82 | no: too narrow |
| two hidden nodes | 0.45-0.88 | no |

Other limits:

- the band describes one trained solution; another seed can give another solution (chapter 5);
- if you trained with a penalty (`smooth`), the penalty pulls the edges and this is not in the band;
- with clean data the band is very narrow and mostly reflects the approximation error, not noise.

Next: [11. Which inputs matter?](11_refits.md)
