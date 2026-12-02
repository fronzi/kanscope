# %% md
# # 6. Formulas for the edges, with their uncertainty
#
# A common way to interpret a KAN is to replace each edge function by a formula: "this edge is a sine". The usual
# method picks the best-fitting formula and gives no measure of doubt.
#
# `symbolic_posterior` gives, for every edge, a **probability for each candidate formula**, and two extra answers:
# "absent" (the edge does nothing) and "unknown" (the edge is real, but no formula in the library describes it).
#
# ## Run it
#
# The data need some noise: with perfect data every tiny mismatch looks significant.
# %%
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
# %% md
# How to read one block:
#
# - the first line names the edge: layer, target node, source node. Layer 0 goes from the inputs to the hidden node,
#   layer 1 from the hidden node to the output;
# - each line `P = ...` is a candidate: its probability, its name, and the fitted formula;
# - `misfit` is how far the formula is from the edge (small is good), and `tau` is the size of the mismatch that
#   had to be allowed for this candidate;
# - the **95% credible set** is the smallest list of candidates whose probabilities add up to 95%;
# - **status** is a one-word summary:
#
# | status | meaning |
# |---|---|
# | `exact-like` | a formula describes the edge within the noise |
# | `approximate` | a formula wins, but a visible difference remains |
# | `unknown` | a real edge that no formula in the library describes |
# | `absent` | the edge is compatible with zero |
# | `undetermined` | the data do not constrain this edge enough to say anything |
#
# Here the inner edges are recognised as a sine and a parabola, the edge of `x3` as absent. The status of the real
# edges is `approximate`: the formula wins clearly, but the trained edge is not exactly that formula. For the outer edge the
# exponential is the most likely, with `tanh` as a real alternative: on this range the two curves are close, and
# the result says so instead of hiding it.
#
# ## Draw one edge
# %%
edge = forms[(1, 0, 0)]                                  # the outer edge
viz.render(viz.plot_edge_forms, posterior, edge, stem="figures/edge_forms_outer", formats=("png",), dpi=200,
           plot_kwargs={"x_label": "hidden node (standardised)"},
           caveats=["Target exp(sin(pi x1) + x2^2) with noise of 5% of its spread; KAN [3,1,1], seed 0.",
                    "Band: 95% pointwise uncertainty of the edge (Laplace approximation), local to this solution.",
                    "Probabilities are relative to the library of forms and test one edge at a time."])
print("formula in the edge input:", edge.expression_x[edge.ranked()[0][0]])
print("credible set:", edge.credible_set(), "| status:", edge.status)
# %% md
# ## Add your own formula
#
# The library has 14 formulas (`ks.FORMS`). You can add one. A form is `a * g(u)`, where `u` is the standardised
# input of the edge and `a` an amplitude. You give the function `g` and a few starting values for its parameters.
# The new form competes with the others; it wins only if the data support it.
# %%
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
# %% md
# ## Forms that imitate a line or a parabola
#
# Some forms can copy a straight line or a parabola with extreme parameters (a square root with a huge offset is
# a straight line on the data). When this happens the summary adds a line "degenerate fits". By default these fits
# stay in the posterior, as in version 0.1.0. With `degenerate="merge"` they are removed, and their probability
# goes to the other forms. In our calibration this made the label of linear edges correct in 30 cases out of 30
# (10 out of 30 without it), and changed nothing else.
# %%
_, strict = ks.symbolic_posterior(model, X, y, edges=[(0, 0, 2)], degenerate="merge")
print(strict[(0, 0, 2)].summary(top=3))
# %% md
# ## Read this before you trust a label
#
# - A label means "the data cannot tell this edge from that formula **on the range of the data**". It never means
#   "the edge is that formula".
# - Formulas that differ by about 1% on the data range cannot be told apart (for example `erf` and `tanh`).
# - The probabilities compare the formulas **in the library**. If the true form is missing and looks like a library
#   form, it will get that label.
# - Each edge is tested on its own, with the rest of the network kept as trained.
# - The result is for one trained model. If chapter 5 finds several basins, repeat it in each.
# - If the model has more hidden nodes than it needs, the edges are poorly constrained and you will mostly get
#   `undetermined`. This is the correct answer, not a bug: use a smaller model.
#
# Next: [7. Units of measure](07_units.md)
