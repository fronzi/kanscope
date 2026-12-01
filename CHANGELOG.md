# Changelog

## 0.1.1 (unreleased)
- User manual in `docs/manual/` (nine chapters, built by running its examples; `tools/build_manual.py`).
- Note: the penalty `smooth` of `fit` depends on the scale of the target; standardise `y` (manual, chapter 9).
- Faster Jacobian (`local_identifiability`, `laplace_posterior`): forward-mode automatic differentiation when the
  model has at most half as many parameters as data rows, reverse mode otherwise. 2.4-20x faster on the models
  tested; same matrix to 2e-14, same rank and excess in every case tested.
- Faster closed-form Sobol indices: the bivariate moment convolution is computed as a 2-D convolution of
  factorial-scaled moments (scipy) instead of nested Python loops. 5-7x faster; agrees with exact rational
  arithmetic to 1e-14 (relative to the largest entry) for moment orders 0-20.
- New tests: `tests/test_speedups.py`.
- Known issue (not changed): `sobol(method="quadrature")` does not check the grid size when the method is forced,
  and can try to allocate a huge array for many inputs.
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
