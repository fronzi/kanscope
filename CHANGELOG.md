# Changelog

## Unreleased (branch feature/stability-tools, local only)
- `fit(slope=, curvature=)`: gauge-invariant penalties on the function (`regularise.py`; depth 1-2, polynomial bases).
  Defaults are 0 and leave training unchanged. `smooth` is not gauge invariant for depth >= 2. The benefit of the new
  penalty has not been tested yet.
- `consensus_align`, `explanation_report`: compare refits, with warnings (excess, clamping, edges noisier between
  refits than along the input).
- `fit(loss=)` and `losses`: quantile (pinball) loss and Gaussian CRPS for probabilistic forecasts. Default unchanged.
- `resample`: block bootstrap and purged blocked folds for time-ordered data.
- `fit_anchored`, `AnchoredKAN`: least-squares linear model plus a KAN on its residual; `nonlinear_fraction` says how far
  f is from linear. Construction tested on known answers; benefit on real data not tested.
- `refit_study`, `input_scores`: relevance of each input against shuffled copies of the inputs, over refits with new
  seeds and (block) bootstrap resamples. Function-level and model-agnostic. `explanation_report` now states that
  `edge_snr` measures repetition across refits, not relevance.
- `fit(penalty_rows=)`: slope/curvature on a random subset of rows (cheaper, still gauge invariant).
- `fit` warns when hidden inputs are clamped (> 1 %) and when a penalised fit collapses to a constant. Training is unchanged.
- `losses.monotone`, `pinball(monotone_outputs=True)`: quantiles that cannot cross. `losses.spread_factor`: one-parameter
  recalibration of the Gaussian spread.
- `refit_study(conditional=True)`: shadows that keep the linear dependence on the other inputs; each input is compared
  with its own shadow.
- `input_importance` documented as a diagnostic only.
- Note on `canonicalize`: on one- and two-node benchmark models it equalled, to 2e-14, a four-line normalisation
  (centre, unit-variance nodes, sign, sort). Its node order is unstable between refits.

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
