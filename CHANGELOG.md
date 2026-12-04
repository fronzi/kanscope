# Changelog

## 0.2.0b1 (beta, 2026-12-04, not released)
Reorganisation (branch `reorg-experimental`, 2026-12-04):
- New subpackage `kanscope.experimental` for tools whose benefit is not established: `shape_tests`, `edge_test`,
  `pursuit`, `stuck_check`, `set_directions`, `pursuit_directions`, `fit_curriculum`, `fit_started`, `clipped_predictor`,
  `fit_anchored`, `AnchoredKAN`, `losses`. They are no longer in the top-level namespace; `kanscope.<name>` raises an
  error that points to the new place. The code of the tools is unchanged.
- Kept in the main namespace: `LaplacePosterior.edge(gauge="canonical")`, `refit_study`, `input_scores`,
  `explanation_report`, `consensus_align`, `resample`, the warnings of `fit`.
- Manual: chapters 10 (uncertainty bands), 11 (refit study) and 12 (experimental tools, with the measured numbers).
- `LaplacePosterior.edge_coef(gauge="canonical")`, `edge_forms(gauge=)`, `symbolic_posterior(gauge=)`: the form posterior
  can use the covariance of the canonical edge (default "complement", as in 0.1.1). In a 24-model check the two give
  the same coverage (108/108); the MAP form changes only on the outer exponential edge (3 of 12 models).
- `laplace_posterior` now reports `tangent_fraction` and `centre_shift` and fills `warnings` when the model is not at a
  stationary point of the squared error (the Gaussian is then not centred at the trained parameters). In the same check
  all 12 two-layer models trained by Adam for 3000 steps were flagged.
- `plot_sobol`: the cells of the interaction heatmap are outlined.
- Wording of the identifiability report: a persistent positive excess is "continuous local non-identifiability beyond
  the gauge", not necessarily a symmetry; a negative excess can have several causes.
- Measured while writing chapter 11 (8 synthetic datasets, [4,1], 10 refits): relevant inputs "above null" in 16 of 16;
  inputs that do nothing "at null" in 11 of 16, "unclear" in 4, wrongly "above null" in 1. Refits of one dataset
  are not independent tests.

Defaults of 0.1.1 are unchanged: `ks.fit`, `LaplacePosterior.edge` and `symbolic_posterior` give the same numbers unless a new option is used.

Correction of a defect (opt-in)
- `LaplacePosterior.edge(gauge="canonical")`: band of the canonical edge. The band of 0.1.1 (still the default, `gauge="complement"`) belongs to another
  quantity and is about twice too wide on inner edges of a one-hidden-node model. In 180 synthetic datasets the new band covers inner edges of
  additive and one-node models at 0.90-0.93 (nominal 0.90; 0.95-0.98 at R2 = 0.5). It is **not** reliable for outer edges (0.72-0.82) nor
  with two hidden nodes (0.45-0.88). The training penalty biases edges and is not in the covariance.

New, experimental
- `shape_tests`, `edge_test`: "absent / straight line / curved" for each edge. 109 of 120 linear and 280 of 280 curved edges labelled correctly
  in one synthetic study; too many false edges on pure noise (13.7 % against 5 % nominal).
- `pursuit`, `stuck_check`: warns when a one-direction model predicts better than the trained network. 0 of 88 false alarms, but it
  sees 5 to 8 of 32 stuck trainings. Silence is not evidence.
- `set_directions`, `pursuit_directions`, `fit_curriculum`, `fit_started`, `clipped_predictor`: other starting points for training, with guards. A
  pre-specified confirmation (168 datasets) did **not** support any of its five hypotheses; 0 of 168 datasets got worse by more than 0.10. Not a default.
- Stability and forecast tools:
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
