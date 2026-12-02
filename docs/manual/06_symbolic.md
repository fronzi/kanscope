# 6. Formulas for the edges, with their uncertainty

A common way to interpret a KAN is to replace each edge function by a formula: "this edge is a sine". The usual
method picks the best-fitting formula and gives no measure of doubt.

`symbolic_posterior` gives, for every edge, a **probability for each candidate formula**, and two extra answers:
"absent" (the edge does nothing) and "unknown" (the edge is real, but no formula in the library describes it).

## Run it

The data need some noise: with perfect data every tiny mismatch looks significant.

```python
import numpy as np
import sympy as sp
import torch
import kanscope as ks
from kanscope import viz

torch.set_default_dtype(torch.float64)
torch.manual_seed(0)
X = torch.rand(2000, 3) * 2 - 1
f = torch.exp(torch.sin(np.pi * X[:, 0]) + X[:, 1] ** 2)
y = f + 0.05 * f.std() * torch.randn(len(f))            # noise: 5% of the spread of the target
box = (-torch.ones(3), torch.ones(3))

model = ks.KAN([3, 1, 1], K=8, seed=0, domain=box)
ks.fit(model, X, y, steps=3000, support=box)

posterior, forms = ks.symbolic_posterior(model, X, y)
for edge in forms.values():
    print(edge.summary(top=3))
    print()
```

Output:

```text
edge layer 0, node 0 <- input 0  (u = (x - 0.0115) / 0.579)
  P = 1.000  sin        1.3*sin(3.138*x - 0.0002718)   misfit 1.3e-02  tau 4.5e-03
  P = 0.000  unknown    no library form (discrepancy > tau_max)   misfit 1.0e+00  tau 3.6e-01
  P = 0.000  gauss      2.198*exp(-(1.996*x - 1.013)**2)   misfit 2.8e-01  tau 3.0e-02
  95% credible set: ['sin']   status: approximate
  degenerate fits (imitate a polynomial): exp ~ quadratic, sqrt ~ quadratic

edge layer 0, node 0 <- input 1  (u = (x - -0.00227) / 0.567)
  P = 0.989  quadratic  1.304*x**2 - 0.001294*x + 3.209e-7   misfit 3.2e-02  tau 5.7e-03
  P = 0.011  gauss      -11.35*exp(-(0.3475*x - 9.892e-5)**2)   misfit 4.7e-02  tau 9.1e-03
  P = 0.000  unknown    no library form (discrepancy > tau_max)   misfit 1.0e+00  tau 1.5e-01
  95% credible set: ['quadratic']   status: approximate

edge layer 0, node 0 <- input 2  (u = (x - -0.00764) / 0.584)
  P = 0.995  zero       0 (edge absent)   misfit 1.0e+00  tau 1.1e-03
  P = 0.003  inverse    -0.01711/(1.712*x + 3.77)   misfit 9.5e-01  tau 1.1e-03
  P = 0.001  sqrt       0.004586*sqrt(1.712*x + 2.763)   misfit 9.5e-01  tau 1.1e-03
  95% credible set: ['zero']   status: absent
  degenerate fits (imitate a polynomial): sin ~ linear, tanh ~ linear

edge layer 1, node 0 <- input 0  (u = (x - -3.55e-18) / 1)
  P = 0.636  exp        1.276*exp(0.7488*x)   misfit 1.1e-01  tau 1.9e-02
  P = 0.325  tanh       8.632*tanh(0.49*x - 1.324)   misfit 4.8e-02  tau 1.9e-02
  P = 0.030  cubic      0.06698*x**3 + 0.472*x**2 + 1.109*x + 0.8682   misfit 5.2e-02  tau 2.4e-02
  95% credible set: ['exp', 'tanh']   status: approximate
  degenerate fits (imitate a polynomial): log ~ quadratic, sqrt ~ quadratic
```

How to read one block:

- the first line names the edge: layer, target node, source node. Layer 0 goes from the inputs to the hidden node,
  layer 1 from the hidden node to the output;
- each line `P = ...` is a candidate: its probability, its name, and the fitted formula;
- `misfit` is how far the formula is from the edge (small is good), and `tau` is the size of the mismatch that
  had to be allowed for this candidate;
- the **95% credible set** is the smallest list of candidates whose probabilities add up to 95%;
- **status** is a one-word summary:

| status | meaning |
|---|---|
| `exact-like` | a formula describes the edge within the noise |
| `approximate` | a formula wins, but a visible difference remains |
| `unknown` | a real edge that no formula in the library describes |
| `absent` | the edge is compatible with zero |
| `undetermined` | the data do not constrain this edge enough to say anything |

Here the inner edges are recognised as a sine and a parabola, the edge of `x3` as absent. The status of the real
edges is `approximate`: the formula wins clearly, but the trained edge is not exactly that formula. For the outer edge the
exponential is the most likely, with `tanh` as a real alternative: on this range the two curves are close, and
the result says so instead of hiding it.

## Draw one edge

```python
edge = forms[(1, 0, 0)]                                  # the outer edge
viz.render(viz.plot_edge_forms, posterior, edge, stem="figures/edge_forms_outer", formats=("png",), dpi=200,
           plot_kwargs={"x_label": "hidden node (standardised)"},
           caveats=["Target exp(sin(pi x1) + x2^2) with noise of 5% of its spread; KAN [3,1,1], seed 0.",
                    "Band: 95% pointwise uncertainty of the edge (Laplace approximation), local to this solution.",
                    "Probabilities are relative to the library of forms and test one edge at a time."])
print("formula in the edge input:", edge.expression_x[edge.ranked()[0][0]])
print("credible set:", edge.credible_set(), "| status:", edge.status)
```

Output:

```text
formula in the edge input: 1.276*exp(0.7488*x)
credible set: ['exp', 'tanh'] | status: approximate
```

![edge_forms_outer](figures/editorial/edge_forms_outer.png)

*Same figure in the other theme: [modern](figures/modern/edge_forms_outer.png).*

Caveats of this figure:

- Target exp(sin(pi x1) + x2^2) with noise of 5% of its spread; KAN [3,1,1], seed 0.
- Band: 95% pointwise uncertainty of the edge (Laplace approximation), local to this solution.
- Probabilities are relative to the library of forms and test one edge at a time.

## Add your own formula

The library has 14 formulas (`ks.FORMS`). You can add one. A form is `a * g(u)`, where `u` is the standardised
input of the edge and `a` an amplitude. You give the function `g` and a few starting values for its parameters.
The new form competes with the others; it wins only if the data support it.

```python
print("built-in forms:", ", ".join(ks.FORMS))

ks.register_form(
    "sech",                                             # name
    3,                                                  # parameters: the amplitude a, and two shape parameters
    lambda u, t, u_min: 1.0 / np.cosh(t[0] * u + t[1]), # g(u); t holds the shape parameters
    [(1.0, 0.0), (2.0, 0.0), (0.5, 0.0)],               # starting values for t
    template="{a} sech({b} u {c:+})",
    sympy_fn=lambda a, t, u, u_min: a * sp.sech(t[0] * u + t[1]),   # optional: how to print the formula
)
_, again = ks.symbolic_posterior(model, X, y, edges=[(0, 0, 1)])
print(again[(0, 0, 1)].summary(top=3))
```

Output:

```text
built-in forms: zero, linear, quadratic, cubic, sin, tanh, gauss, exp, log, sqrt, inverse, abs, quartic, lorentz
edge layer 0, node 0 <- input 1  (u = (x - -0.00227) / 0.567)
  P = 0.980  quadratic  1.304*x**2 - 0.001294*x + 3.209e-7   misfit 3.2e-02  tau 5.7e-03
  P = 0.011  gauss      -11.35*exp(-(0.3475*x - 9.892e-5)**2)   misfit 4.7e-02  tau 9.1e-03
  P = 0.009  sech       -13.76*sech(0.449839305599395*x - 9.43233207407036e-5)   misfit 5.2e-02  tau 9.1e-03
  95% credible set: ['quadratic']   status: approximate
```

## Forms that imitate a line or a parabola

Some forms can copy a straight line or a parabola with extreme parameters (a square root with a huge offset is
a straight line on the data). When this happens the summary adds a line "degenerate fits". By default these fits
stay in the posterior, as in version 0.1.0. With `degenerate="merge"` they are removed, and their probability
goes to the other forms. In our calibration this made the label of linear edges correct in 30 cases out of 30
(10 out of 30 without it), and changed nothing else.

```python
_, strict = ks.symbolic_posterior(model, X, y, edges=[(0, 0, 2)], degenerate="merge")
print(strict[(0, 0, 2)].summary(top=3))
```

Output:

```text
edge layer 0, node 0 <- input 2  (u = (x - -0.00764) / 0.584)
  P = 0.995  zero       0 (edge absent)   misfit 1.0e+00  tau 1.1e-03
  P = 0.003  inverse    -0.01711/(1.712*x + 3.77)   misfit 9.5e-01  tau 1.1e-03
  P = 0.001  sqrt       0.004586*sqrt(1.712*x + 2.763)   misfit 9.5e-01  tau 1.1e-03
  95% credible set: ['zero']   status: absent
  degenerate fits (imitate a polynomial): sin ~ linear, tanh ~ linear
```

## Read this before you trust a label

- A label means "the data cannot tell this edge from that formula **on the range of the data**". It never means
  "the edge is that formula".
- Formulas that differ by about 1% on the data range cannot be told apart (for example `erf` and `tanh`).
- The probabilities compare the formulas **in the library**. If the true form is missing and looks like a library
  form, it will get that label.
- Each edge is tested on its own, with the rest of the network kept as trained.
- The result is for one trained model. If chapter 5 finds several basins, repeat it in each.
- If the model has more hidden nodes than it needs, the edges are poorly constrained and you will mostly get
  `undetermined`. This is the correct answer, not a bug: use a smaller model.

Next: [7. Units of measure](07_units.md)
