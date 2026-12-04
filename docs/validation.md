# Validation and limits

All studies below were run on 2026-11-29/30 with the code that became kanscope 0.1.0.dev0 (then named kanlib).
Hypotheses were written before the runs ("pre-specified") unless marked post-hoc. They were not deposited with an independent timestamp, so they are not pre-specified in the formal sense. Negative results are listed.
The full records (protocols, per-run JSON, logs, figures) are kept in the author's research archive.

## Synthetic benchmarks with known answers
| study | result |
|---|---|
| Canonical form | gauge copies of a model canonicalise to identical parameters (tests) |
| Architecture certificate | exact mod-p generic excess for 68 (architecture, K) pairs; K = 3 with a hidden layer feeding one node has n(n-1)/2 extra symmetries. Post hoc: a width-one layer followed by a wider layer can add a defect at K ≥ 4 ([2,1,2,1], K = 4: excess 1), so an earlier conjecture was withdrawn |
| Exact Sobol | analytic case to 1e-13; agreement with independent tensor quadrature to 1e-15 |
| Sobol across seeds and solution basins (40 models, one target) | Sobol indices agree to ~1e-3 across all seeds and basins and match the target; parameter-level importance spreads over 0.55–0.91 |
| Identifiability margin as predictor of seed instability | **not supported** (within-architecture correlation has the opposite sign) |
| Faithfulness benchmark, 7 tasks × 5 seeds, vs MLP, gradient boosting, EBM, PySR | KAN + Sobol error ≤ 0.02 wherever the fit is accurate; better than MLP/GBM on 5/7, EBM 6/7, PySR 4/7 (PySR is exact when it finds the formula: 3 tasks) |
| Same, unregularised KAN on noisy data | **overfits** (nRMSE 0.26 vs 0.09 for the MLP); fixed by `fit(smooth=, val=)`: 0.062 |
| Exact Sobol availability | only 14/35 runs with data-range hidden domains (rest: Monte Carlo fallback); 35/35 with `fit(support=box)` (post-hoc) |
| Units (synthetic drag law) | Pi-based model keeps exactly the same error under similarity transformations; homogeneity residual at rounding level |
| Symbolic posterior, forms inside the library (270 edges, 60 models) | true form in the 95% credible set 270/270; absent edges recognised 90/90. Edges of one model are not independent: the 95% lower bound over the 60 models is 0.951 |
| Symbolic posterior, forms outside the library | first version reported relevant edges as "absent" (**failure**); fixed with the "unknown" form (post-hoc). Look-alikes within ~1% (erf vs tanh, Bessel J0 vs sin) are **not detectable** |

## Real data (matminer `elastic_tensor_2015`, 1,181 compounds, DFT)
| study | result |
|---|---|
| Poisson ratio from K and G (exact law known) | law recovered with correct coefficients in 4/5 seeds; 1 seed converged poorly and was flagged "approximate" (pre-specified 5/5: **not supported**) |
| Bulk modulus from six descriptors | accuracy equal to gradient boosting; product-measure Sobol indices **not reproducible** across seeds (sd up to 0.12) |
| Same, joint-distribution indices, 5 splits × 5 seeds | main-effect index reproducible (sd ≤ 0.007); independent total index sd ≤ 0.015 except one input (0.042, **not supported** for that input) |
| Symbolic posterior on that model | "undetermined" for all input edges (weakly identified model) |

## Checks made after the first release (post hoc, December 2026)
| study | result |
|---|---|
| Convergence of the training (0.1.1) | 4 of 5 Poisson-ratio models were not at a stationary point; after `polish` the 5 seeds give the same function and the exact law (a = -0.7491, b = 0.5003, centre 1.0965) |
| `polish` on four noiseless tasks | test nRMSE 5 to 80 times lower in 20 of 20 runs; **without `smooth` and `val` it made a noisy fit worse in 3 of 5 seeds** |
| Gradient boosting with the same dependent-input indices, real data | same main-effect index and same accuracy as the KAN; gradient boosting is **more reproducible** on the independent total index |
| Degenerate forms (`degenerate="merge"`) | linear edges labelled correctly in 30 of 30 cases (10 of 30 without) |
| Covariance of the canonical edge (0.1.2), 24 models | same coverage (108/108) with both covariances; MAP changes only on the outer exponential edge |
| Calibration after `polish`, 30 two-layer models, 120 edges | canonical covariance: coverage 120/120, MAP correct on 119; default covariance: coverage 113/120, 9 real inner edges **"undetermined"** |
| Stationarity of the calibration models | all 30 two-layer models trained by Adam (3000 steps) **were not stationary**; 27 of 30 after `polish` |

Recommended use for a model with a hidden layer: `polish`, then `symbolic_posterior(..., gauge="canonical")`.

## Standing limits
- Exact Sobol: independent inputs, polynomial bases, depth ≤ 2. Otherwise quadrature (few inputs) or Monte Carlo.
- `sobol_dependent`: nearest-neighbour estimate of population indices; it depends on k (on the real data it moved by
  up to 0.09 between k = 15 and k = 60 at n ≈ 1000, where the true value is unknown); validated on
  synthetic cases with up to three inputs.
- `local_identifiability`: excess 0 is local identifiability up to gauge, not uniqueness.
- The floating-point rank of a trained model is numerical evidence, not a certificate; only the mod-p computation is exact.
- Symbolic posterior: `tau` is a per-coefficient scale; the expected RMS discrepancy is about sqrt(K-1) tau, and the
  thresholds (0.03 and 2e-3) were set at K = 8. Edge bands are those of the displacement orthogonal to the gauge orbit.
- Laplace posterior and symbolic posterior: local to one solution, conditional on the other edges, limited to the
  form library; a label means "indistinguishable from this form on the data range".
