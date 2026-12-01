# 3. Identifiability: do the data pin the model down?

Chapter 2 removed the trivial freedom (the gauge). A harder question remains: once the gauge is removed, do the
data determine the parameters, or is there still room to move them without changing the output?

If there is room, an edge plot is one choice among many, and reading it as "the" explanation is not safe.

kanscope answers with two tools:

- `local_identifiability(model, X)` looks at one trained model on your data;
- `architecture_certificate(widths, K)` looks at an architecture before any training, with exact arithmetic.

## One trained model

```python
import numpy as np
import torch
import kanscope as ks

torch.set_default_dtype(torch.float64)
torch.manual_seed(0)
X = torch.rand(2000, 3) * 2 - 1
y = torch.exp(torch.sin(np.pi * X[:, 0]) + X[:, 1] ** 2)
box = (-torch.ones(3), torch.ones(3))

model = ks.KAN([3, 1, 1], K=8, seed=0, domain=box)
ks.fit(model, X, y, steps=3000, support=box)

report = ks.local_identifiability(model, X)
print(report.summary())
```

Output:

```text
P=34  rows=2000  rank=28  dim G0=6  excess=0
gauge residual=2.1e-17
identifiability margin=3.526e-04  gap=1.09e+12
attribution: architecture=0 data=0 strata=0 unexplained=0
  ! excess 0 proves local identifiability up to gauge only; check seed stability for uniqueness (distinct isolated solutions are possible)
```

How to read it:

- **P** is the number of parameters; **dim G0** is the number of directions that are pure gauge.
- **rank** is the number of independent directions that the data can see.
- **excess** = P − dim G0 − rank. It counts the directions that change the parameters, are *not* gauge, and still
  leave the output on the data unchanged.

**excess = 0** is the good case: near this model, the only way to keep the same output is a gauge move. The model
is *locally identifiable up to gauge*.

**excess > 0** means hidden freedom. The report tries to say where it comes from (too few data, a dead or
duplicated node, the architecture itself).

Three warnings:

1. Excess 0 is a *local* statement. A different model far away could give the same function.
2. The rank is computed in floating point with a tolerance. It is numerical evidence, not a proof. The `gap` in
   the report says how clear the decision was: a large gap is a clear decision.
3. A negative excess means the gauge assumed by the theory is broken, usually because some hidden values are
   clipped at the border of their domain.

## An architecture, before training

Some architectures have extra freedom for *every* choice of parameters. The certificate finds it with integer
arithmetic modulo a prime number, so there is no rounding.

```python
for widths, K in (([2, 2, 1], 3), ([2, 2, 1], 4), ([2, 2, 2], 3), ([2, 1, 2, 1], 4)):
    cert = ks.architecture_certificate(widths, K)
    print(cert.summary())
    print()
```

Output:

```text
widths=[2, 2, 1] K=3: P=21, dim G0=10, rank mod p=10, generic excess=1 (certified)
  - Theorem 5 (K=3, hidden layer into a width-1 layer): O(p,q) mixing, excess >= 1

widths=[2, 2, 1] K=4: P=27, dim G0=10, rank mod p=17, generic excess=0 (certified)

widths=[2, 2, 2] K=3: P=28, dim G0=12, rank mod p=16, generic excess=0 (certified)

widths=[2, 1, 2, 1] K=4: P=28, dim G0=12, rank mod p=15, generic excess=1 (in [0, 1])
  - excess_upper is the mod-p value: exact with probability ~1, not certified
```

What these four cases show:

- `[2, 2, 1]` with `K=3` (quadratic edges) has one extra direction. With quadratic edges into a single node, the
  two hidden nodes can be "rotated" into each other. **Do not use `K=3` with a hidden layer that feeds one node.**
- The same architecture with `K=4` has none.
- With two output nodes, `K=3` is fine again.
- `[2, 1, 2, 1]` with `K=4` has one extra direction, although it looks harmless. The part of the network behind
  the single node has more parameters than a function of one variable needs.

The word `certified` means that the computed value is matched by a proved lower bound. In the last case the
program prints `in [0, 1]`: its automatic lower bounds do not cover this situation, so it only guarantees "at most
1". (That the value is exactly 1 is proved by hand in the article that describes the library.)

## What to do in practice

1. Choose `K` of at least 4 (the default is 8).
2. Run `architecture_certificate` once for your architecture.
3. After training, run `local_identifiability` and check that the excess is 0 and the gap is large.
4. Then compare several seeds (chapter 5): excess 0 does not protect you from distant, different solutions.

Next: [4. Importance of the inputs](04_sobol.md)
