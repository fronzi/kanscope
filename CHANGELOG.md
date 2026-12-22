# Changelog

## 0.2.0b1 (2026-12-23, pre-release)
A pre-release: `pip install --pre kanscope`. The stable version is 0.1.3, which `pip install kanscope` still gives.
It contains everything of 0.1.2 and 0.1.3. Several of the new functions are experimental; their measured limits are stated below.

Documentation
- Manual: chapter 11 on the two kinds of pruning, with figures.
- `examples/kanscope_tutorial.ipynb`: the whole library in one notebook, built by running its cells (`tools/build_notebook.py`).
- Web site: https://fronzi.github.io/kanscope/, built from the files of the repository (`tools/build_site.py`).

New, experimental: `kanscope.uniqueness`, for networks [n, m, 1]. Defaults of existing functions are unchanged.
- `uniqueness_regime(widths)`: what is proved about global uniqueness for the architecture (unique up to gauge for n >= 2m under
  hypotheses H2, H3; exact counterexamples below). From a manuscript that is not yet published.
- `check_hypotheses(model, X)`: gauge-invariant distances of a network from each degenerate case (dependent inner functions, affine,
  quadratic or exponential outer functions). The comparison with `tol` is a numerical convention, not a proof.
- `detect_width(fn, X)`, `mixed_hessian`: minimal number of hidden nodes from the rank of blocks of mixed second derivatives. Exact
  functions of width 0, 1, 2, 3 are recognised (tests). Not validated on trained networks: the threshold for them is an input.
- `fit(..., dy=, sobolev=)`: optional gradient data (Sobolev loss). `sobolev=0` reproduces the plain fit exactly.
- `distill(teacher, m, X)`: re-represent a function at width m from its values and gradients; every restart is reported.
- `local_identifiability`: one more line in `warnings` saying whether n >= 2m (global uniqueness under hypotheses) or not.
- Measured limits of `detect_width` and `check_hypotheses` on trained networks are in their docstrings (3 seeds per law).

New, experimental: `kanscope.prune`. Every function returns the network and a `PrunePath` with the change of the function at each step.
- `prune(model, X, y)`: practical pruning. Removes edges, cheapest first by measured cost (`edge_costs`, gauge invariant), then the
  nodes and inputs that became useless; optional refit. No uniqueness statement.
- `prune_to_unique(model, X, y)`: removes irrelevant inputs, distils to the smallest width within the tolerance, checks the regime
  n >= 2m and the hypotheses, and measures the agreement of restarts. Label "unique regime, restarts agree" or "not determined: why".
- `compact(model)`: smaller network with the same function. `KANLayer.mask` records removed edges; `fit` keeps them at zero.
- `prune(..., batch=k)`: removal in groups of up to k edges per step with one refit; a group that breaks a stopping rule is halved.
- `PrunePath.parameters()`: sizes, coefficients, change, bound, error before and after, settings.
- Figures (`kanscope.viz`): `plot_prune_path` (cost, accuracy, size against the step), `plot_prune_costs` (cost of every edge, removed
  edges marked), and `render_prune`, which also writes the networks and edge functions before and after and a parameter table
  (markdown and JSON), in both themes. `plot_network` and `plot_edges` no longer draw edges removed by pruning.
- `polish` refuses networks with removed edges (not supported yet).
Not done: threshold from ensembles and trust test (waiting for a separate study), several outputs, validation on noisy or real data.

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
