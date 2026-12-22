# Changelog

## 0.1.3 (2026-12-22)
Documentation only. The code is identical to 0.1.2: no function, default or result changes.
- The README links the documentation site, https://fronzi.github.io/kanscope/.
- README and theory note: editorial changes.

## 0.1.2 (2026-12-05)
Corrections that follow an external review of the article. Defaults of 0.1.1 are unchanged; everything new is an
option, a report field or a warning. None of the experimental tools of the 0.2 development line is included.

- `LaplacePosterior.edge(gauge="canonical")` and `edge_coef(gauge="canonical")`: band and coefficient covariance of
  the canonical edge (delta method through the canonicalisation). The default `gauge="complement"` is the covariance
  on the Euclidean complement of the gauge orbit, as in 0.1.1; it is not the covariance of the plotted edge and is 4
  to 6 times too wide on the inner edges of a one-hidden-node model.
- `edge_forms(gauge=)`, `symbolic_posterior(gauge=)`: the form posterior can use the canonical covariance.
  Calibration on 30 two-layer models (120 edges): after `polish` and with `gauge="canonical"`, coverage 120/120 and
  the MAP form correct on 119; after `polish` with the default covariance, coverage 113/120 and 9 real inner edges
  reported "undetermined". `symbolic_posterior` warns when the default is used on a model with a hidden layer.
- `laplace_posterior` reports `tangent_fraction` and `centre_shift`, and fills `warnings` when the model is not at a
  stationary point of the squared error (the Gaussian is then not centred at the trained parameters). All 30 two-layer
  models trained by Adam for 3000 steps were flagged; 27 of 30 were stationary after `polish`.
- Identifiability report: a persistent positive excess is described as continuous local non-identifiability beyond
  the gauge, not necessarily a symmetry; a negative excess can have several causes.
- `plot_sobol`: the cells of the interaction heatmap are outlined.
- Manual: chapter 10, uncertainty bands of an edge.

## 0.1.1 (2026-12-02)
Defaults of the functions of 0.1.0 are unchanged, except the two `sobol` items marked below.

- User manual in `docs/manual/` (nine chapters, built by running its examples; `tools/build_manual.py`).
- Note: the penalty `smooth` of `fit` depends on the scale of the target; standardise `y` (manual, chapter 9).
- New `convergence(model, X, y)`: says whether the training reached a stationary point (fraction of the squared
  residual that a linearised step would remove). New `polish(model, X, y)`: finishes a training run by
  Levenberg-Marquardt (opt-in; `fit` is unchanged). On a problem that is linear in the parameters all seeds reach the
  same function. On noisy data use it with `smooth` and `val`: without them it fits the noise.
- Analytic Jacobian (`local_identifiability`, `laplace_posterior`, `convergence`): chain rule through the layers
  instead of generic automatic differentiation. Same matrix to 2e-14, same rank and excess in every case tested;
  0.016 s instead of 6.8 s and a few MB instead of 3.3 GB for a [10,5,1] model with 2000 points.
- Faster closed-form Sobol indices: the bivariate moment convolution is computed as a 2-D convolution of
  factorial-scaled moments (scipy) instead of nested Python loops. 5-7x faster; agrees with exact rational
  arithmetic to 1e-14 (relative to the largest entry) for moment orders 0-20.
- `edge_forms` / `symbolic_posterior`: new `degenerate="keep" | "merge"` (default "keep"). Fitted forms that imitate
  a line or a parabola with extreme parameters are listed in `EdgeForms.imitates`; "merge" removes them from the
  posterior.
- New tests: `tests/test_speedups.py`, `tests/test_convergence.py`.
- `sobol(method="quadrature")` now refuses a tensor grid larger than `max_grid` (it used to try to allocate it).
- `sobol` warns when the outer edges have degree above 15: the closed form then loses digits (about 1e-7 at degree 20).
- `fit`: detach the loss before converting it to a float (removes a warning with recent PyTorch).
- Tested from PyPI with NumPy 2.2 and PyTorch 2.14 (120 passed, 1 skipped: pykan not installed).

## 0.1.0 (2026-11-30)
First release.

Theory corrections after external review (see the errata at the top of `docs/theory/gauge-identifiability.md`):
two conjectures withdrawn (C1, C3), the canonical-section and knot theorems restricted, and the discrepancy scale
`tau` of the symbolic posterior documented as a per-coefficient scale (expected RMS about sqrt(K-1) tau). No
numerical result changed.

First packaged version. Canonical form and gauge tools, identifiability diagnostics and architecture certificate,
exact and dependent-input Sobol indices, solution basins, dimensional analysis, Laplace posterior and symbolic-form
posterior, pykan importer, publication figures.
