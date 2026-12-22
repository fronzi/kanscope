# %% md
# # 13. More tools, briefly
#
# The chapters above cover the main workflow. This chapter runs the remaining functions of the library once each,
# on small examples, so that you can see what they take and what they return. Most of them are in the development
# version only. Each section says what the tool is for and names its main limit.
#
# ## Setup: one target, three seeds
# %%
import copy
import numpy as np
import torch
import kanscope as ks

torch.set_default_dtype(torch.float64)

def target(X):
    return torch.exp(torch.sin(np.pi * X[:, 0]) + X[:, 1] ** 2)       # x3 does nothing

g = torch.Generator().manual_seed(0)
X = torch.rand(1500, 3, generator=g) * 2 - 1
y = target(X)
X_val = torch.rand(800, 3, generator=g) * 2 - 1
y_val = target(X_val)
box = (-torch.ones(3), torch.ones(3))

def train(seed, widths=(3, 1, 1)):
    m = ks.KAN(list(widths), K=8, seed=seed, domain=box)
    ks.fit(m, X, y, steps=1500, support=box)
    return m

def nrmse(m, X, y):
    """Root-mean-square error divided by the standard deviation of the target."""
    with torch.no_grad():
        return float(((m(X).squeeze(-1) - y) ** 2).mean().sqrt() / y.std())

models = [train(seed) for seed in range(3)]
model = models[0]
print("trained", len(models), "models with widths", model.widths)
print(f"validation nRMSE of the first one: {nrmse(model, X_val, y_val):.4f}")
# %% md
# ## The gauge moves, by hand
#
# Chapter 2 used `random_gauge`. The single moves are available too. They change the parameters and leave the
# function alone. They act in place, so we work on a copy. Here on a network with two hidden nodes:
# %%
two = train(0, widths=(3, 2, 1))
moved = copy.deepcopy(two)
ks.permute_nodes(moved, 0, [1, 0])                                 # swap the two hidden nodes
ks.shift_constants(moved, 0, 0.3 * torch.ones(2, 3))               # move constants between edges and biases
ks.affine_node(moved, 0, 0, 2.0, 0.5)                              # rescale and shift hidden node 0

with torch.no_grad():
    print("largest change of the function: ", float((moved(X) - two(X)).abs().max()))
    print("largest change of a coefficient:", float((moved.layers[0].coef - two.layers[0].coef).abs().max()))
print("dimension of the gauge group:", ks.gauge_dimension(two))
# %% md
# `gauge_dimension` counts these freedoms: one constant per edge, plus a scale and a shift per hidden node.
# `local_rank` is the raw version of the identifiability check of chapter 3 (prefer `local_identifiability`):
# %%
rank = ks.local_rank(two, X)
print({k: rank[k] for k in ("P", "rank", "nullity", "gauge_dim", "excess")})
# %% md
# `excess = 0` means that the only directions in which the parameters can move without changing the predictions
# are the gauge moves.
#
# ## Do different seeds give the same explanation?
#
# `stability` compares models trained from different seeds, after matching their hidden nodes.
# `explanation_report` says how much of the difference between them is only gauge.
# %%
print(ks.stability(models, X).summary())
print()
print(ks.explanation_report(models, X).summary())
# %% md
# Read the second report like this: before canonicalisation the edges of the three models look different
# (distance 0.6); after it they coincide. Almost all of the apparent disagreement was gauge.
#
# `consensus_align` returns the aligned copies themselves, if you want to plot them on top of each other:
# %%
aligned, edge_sets, iterations, converged = ks.consensus_align(models, X)
print(f"{len(aligned)} aligned models, {iterations} iterations, converged: {converged}")
# %% md
# ## Is an input relevant?
#
# Three tools, from the roughest to the most careful.
#
# - `input_importance`: a quick score from the edges. A heuristic: edges that cancel each other can inflate it.
# - `input_scores`: how much the output changes when one input is shuffled. It depends only on the function.
# - `refit_study`: refits the model several times together with shuffled copies of the inputs ("shadows"), and
#   counts how often each input beats every shadow. This gives a reference for "no relevance".
# %%
print("input_importance:", np.round(ks.input_importance(model, X).numpy()[0], 4))
print("input_scores:    ", np.round(ks.input_scores(model, X), 4))
study = ks.refit_study([3, 1, 1], X[:600], y[:600], n_refits=5, K=6, steps=400)
print(study.summary())
# %% md
# `x1` and `x2` are above the shuffled inputs in every refit, `x3` never. Five refits are few: use more in real work.
# A real input that is correlated with a relevant one can still score above the shadows (see `conditional=True`).
#
# ## Sobol indices of any function
#
# `sobol` (chapter 4) is exact, but only for a KAN. `sobol_mc` estimates the indices of **any** function by
# Monte Carlo, with intervals. Here we apply it to the true target and compare with the exact indices of the model.
# %%
mc = ks.sobol_mc(lambda A: np.exp(np.sin(np.pi * A[:, 0]) + A[:, 1] ** 2), -np.ones(3), np.ones(3), n=8192)
exact = ks.sobol(model, measure="uniform")
print("first-order indices      x1      x2      x3")
print("true function (MC):  ", np.round(mc.first[0], 4))
print("trained model (exact):", np.round(exact.first[0], 4))
print("x1 and x2 together (closed index, exact):", np.round(ks.closed_index(model, [0, 1]), 4))
# %% md
# The closed index of `{x1, x2}` is 1: together they explain everything, as they should.
#
# ## Is an edge there at all? Is it a straight line?
#
# `shape_tests` runs two statistical tests on every edge: "the edge is absent" and "the edge is a straight line".
# The label is `absent`, `linear` or `nonlinear`. It needs noisy data to make sense, so we add noise here.
# %%
y_noisy = y + 0.2 * y.std() * torch.randn(len(y), generator=g)
noisy = ks.KAN([3, 1, 1], K=8, seed=0, domain=box)
ks.fit(noisy, X, y_noisy, steps=1500, support=box)
posterior, tests = ks.shape_tests(noisy, X, y_noisy)
print("edge (layer, to, from)   label       p(absent)   p(straight line)")
for edge, t in tests.items():
    print(f"{str(edge):24s} {t.label:10s}  {t.p_zero:9.2g}   {t.p_linear:9.2g}")
# %% md
# "Absent" and "linear" mean *not rejected*, not *proven*. No correction for testing many edges is applied.
#
# ## Did training get stuck?
#
# `stuck_check` compares the trained model with a simple model found by a direct search (one direction, one
# function). If the simple model predicts better on new rows, the training missed something.
# %%
print(ks.stuck_check(model, X, y, val=(X_val, y_val)).summary())
# %% md
# No alarm here. As the message says, this does not show that training found the best solution.
#
# `fit_started` trains from several starting points and keeps another start only if it is clearly better on
# validation rows. `pursuit` is the direct search it uses, and `fit_curriculum` is one of the alternative starts
# (straight inner edges first, free edges later).
# %%
fresh = ks.KAN([3, 1, 1], K=8, seed=1, domain=box)
print(ks.fit_started(fresh, X, y, val=(X_val, y_val), steps=800, race_steps=150).summary())
print()
search = ks.pursuit(X, y)
print("best single direction found by pursuit:", np.round(search.directions[0], 3), " mse:", round(float(search.mse[0]), 4))
other = ks.KAN([3, 1, 1], K=8, seed=1, domain=box)
ks.fit_curriculum(other, X, y, steps=1500, support=box)
print(f"fit_curriculum: validation nRMSE {nrmse(other, X_val, y_val):.4f}")
# %% md
# Two things to notice. `fit_started` kept the default start, because no other start was better on the validation
# rows. And the curriculum start alone is much worse here (0.45 against 0.06 for the default training of the
# setup): starting with straight inner edges is a bad idea when the true inner edges are a sine and a parabola.
# This is the reason for the guard in `fit_started`. One target and one seed: do not generalise from it.
#
# ## A straight-line model first, a KAN on what is left
#
# `fit_anchored` fits a linear model and then a KAN on its residual. `nonlinear_fraction` says how much of the
# result is not a straight line: near 0 means that a linear model was enough.
# %%
anchored = ks.fit_anchored([3, 1, 1], X, y, K=8, steps=1500, domain=box, support=box)
print("linear coefficients:", np.round(anchored.beta.numpy().ravel(), 3))
print("nonlinear fraction: ", np.round(anchored.nonlinear_fraction(X).numpy(), 3))
print(f"validation nRMSE: anchored {nrmse(anchored, X_val, y_val):.4f}   plain KAN {nrmse(model, X_val, y_val):.4f}")
# %% md
# On this target the anchored model is **worse** than the plain KAN (0.19 against 0.06). The target is far from a
# straight line (nonlinear fraction 0.54), and once a linear part is subtracted, what is left is no longer a function
# that one hidden node can write. The tool is meant for data where a linear model already does most of the work.
#
# ## Penalties and clipped data
#
# `FunctionPenalty` measures the slope and the curvature of the whole function, in a way that does not depend on
# the gauge. They are the penalties that `fit(slope=..., curvature=...)` uses.
# `hidden_clamped_fraction` is the share of data that falls outside the range of a hidden edge; it should be near 0.
# %%
slope, curvature = ks.FunctionPenalty(model).terms(model, X)
print(f"slope term: {float(slope):.2f}   curvature term: {float(curvature):.2f}")
print("clamped fraction of hidden inputs:", ks.hidden_clamped_fraction(model, X))
# %% md
# ## Other bases for the edges
#
# The edges are polynomials by default. Splines and Chebyshev polynomials are available. Some exact tools (the
# exact Sobol indices, the full gauge certificate) need a polynomial basis.
# %%
for name in ("legendre", "chebyshev", "bspline"):
    m = ks.KAN([3, 1, 1], basis=name, K=8, seed=0, domain=box)
    ks.fit(m, X, y, steps=1500, support=box)
    print(f"{name:10s} {str(ks.make_basis(name, K=8)):24s} validation nRMSE {nrmse(m, X_val, y_val):.4f}")
# %% md
# ## Forecasts with uncertainty
#
# `ks.losses` has losses for probabilistic forecasts. With `pinball` the outputs of the model are quantiles. Here
# three outputs give the 10%, 50% and 90% quantiles of noisy data. `monotone_outputs=True` makes them unable to cross.
# %%
levels = [0.1, 0.5, 0.9]
quantile_model = ks.KAN([3, 1, 3], K=6, seed=0, domain=box)
ks.fit(quantile_model, X, y_noisy, steps=1500, loss=ks.losses.pinball(levels, monotone_outputs=True))
with torch.no_grad():
    q = ks.losses.monotone(quantile_model(X))
print("share of the data below each predicted quantile (wanted: 0.1, 0.5, 0.9):")
print(np.round((y_noisy[:, None] < q).double().mean(0).numpy(), 3))
print("rows where the quantiles cross:", float(ks.losses.crossing_fraction(q)))
# %% md
# The shares are measured on the training rows. On new rows they can be worse: check them there.
#
# ## Data that are ordered in time
#
# Rows of a time series are not independent, so ordinary bootstrap and ordinary cross-validation are too optimistic.
# `ks.resample` gives the block versions.
# %%
blocks = ks.resample.block_ids(20, block=7)
print("block of each of 20 rows:", blocks)
print("one block-bootstrap resample:", ks.resample.block_bootstrap(blocks, np.random.default_rng(0)))
folds = ks.resample.blocked_folds(100, k=5, purge=2)
print("blocked folds, (training rows, test rows):", [(len(a), len(b)) for a, b in folds])
# %% md
# `purge=2` drops two rows on each side of the test part, so that neighbouring rows do not leak into training.
#
# ## Where to go next
#
# - The reference of every function: https://fronzi.github.io/kanscope/reference/
# - What is validated and what is not: https://fronzi.github.io/kanscope/validation/
