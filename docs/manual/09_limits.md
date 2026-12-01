# 9. Limits and common mistakes

## Noisy data: use the regularisation

A KAN has enough freedom to fit the noise. `fit` has two options against this:

- `smooth=` penalises edges that wiggle (a penalty on their curvature);
- `val=(X_val, y_val)` keeps the parameters that were best on data not used for training.

Example: a standard test function with ten inputs (five of them irrelevant) and strong noise on the training
data. We train once without regularisation, then with three values of `smooth`, and keep the model with the
lowest validation error. The test error is measured against the clean function.

**Standardise the target first.** The penalty `smooth` is added to the squared error, so its effect depends on
the scale of `y`. With `y` rescaled to unit spread, values between 0.001 and 0.1 are a sensible range.

```python
import torch
import kanscope as ks

torch.set_default_dtype(torch.float64)

task = ks.benchmarks.TASKS["friedman1_noisy"]
X, y = task.sample(2000, 1000)                             # noisy training data
X_test, _ = task.sample(2000, 2000)
y_test = task.fn(X_test)                                   # clean target for the test
box = (torch.as_tensor(task.lo), torch.as_tensor(task.hi))

mean, spread = float(y.mean()), float(y.std())
ys = (y - mean) / spread                                   # standardised target

def nrmse(m):
    with torch.no_grad():
        prediction = m(X_test).squeeze(-1) * spread + mean
        return float(((prediction - y_test) ** 2).mean().sqrt() / y_test.std())

plain = ks.KAN([10, 5, 1], K=8, seed=0, domain=box)
ks.fit(plain, X, ys, steps=3000, support=box)
print(f"no regularisation:            test nRMSE {nrmse(plain):.3f}")

order = torch.randperm(2000, generator=torch.Generator().manual_seed(500))
train, val = order[:1600], order[1600:]                    # 20% of the data kept for validation
best = None
for smooth in (0.0, 0.01, 0.1):
    m = ks.KAN([10, 5, 1], K=8, seed=0, domain=box)
    h = ks.fit(m, X[train], ys[train], steps=3000, support=box, smooth=smooth, val=(X[val], ys[val]))
    print(f"smooth = {smooth:<5}  validation error {h.best_val:.4f}  test nRMSE {nrmse(m):.3f}")
    if best is None or h.best_val < best[0]:
        best = (h.best_val, smooth, m)
print(f"chosen by validation: smooth = {best[1]}, test nRMSE {nrmse(best[2]):.3f}")
```

Output:

```text
no regularisation:            test nRMSE 0.147
smooth = 0.0    validation error 0.0758  test nRMSE 0.188
smooth = 0.01   validation error 0.0491  test nRMSE 0.073
smooth = 0.1    validation error 0.0481  test nRMSE 0.060
chosen by validation: smooth = 0.1, test nRMSE 0.060
```

The choice is made with the validation error only; the test set is never used to choose. Note the line with
`smooth = 0.0`: validation alone, without the penalty, does not help here.

## Check that the training worked

Now and then one seed converges badly. `fit` does not warn you. Always compare the error of each seed with the
others before interpreting it; chapter 5 shows the test error of every model.

## What each tool can and cannot say

| Tool | You can trust | You cannot conclude |
|---|---|---|
| Canonical form | two gauge copies become identical | that two seeds give the same model |
| `local_identifiability` | excess 0: no hidden freedom *near* this model | that the solution is unique |
| `architecture_certificate` | exact count of the hidden freedom of an architecture (polynomial edges) | anything about one trained model |
| `sobol` (exact) | indices of the *model*, for independent inputs | indices of nature: they are only as good as the fit |
| `sobol_dependent` | ranking of inputs on correlated data | exact values: they depend on `k` |
| `basins` | how many different solutions the seeds found | which one is "right" |
| `symbolic_posterior` | which formulas the data cannot rule out | that an edge *is* a formula |
| Units tools | a model that respects units keeps its accuracy when scales change | that the groups you chose are the best ones |

## Where the exact results hold

- **Closed-form Sobol indices**: independent inputs, polynomial edges, at most one hidden layer, and
  `fit(..., support=box)`. Otherwise the result is a numerical integration or a Monte Carlo estimate.
- **Exact gauge tools**: polynomial edges, no clipping of hidden nodes on the data. With B-splines only part of
  the gauge is exact.
- **Size of the problems tested**: up to about ten inputs and a few thousand data points.

## Mistakes we made, so you do not have to

- **Reading importance from one seed.** Parameter-level importances changed from 0.55 to 0.91 across models with
  the same accuracy in one of our tests. Use Sobol indices, or report every basin.
- **Using `K=3`.** With quadratic edges and a hidden layer that feeds one node, the model is never identifiable.
- **Trusting classical Sobol indices on correlated data.** On real materials data they were not reproducible
  across seeds. Use `sobol_dependent`.
- **Too many hidden nodes.** The fit gets a little better, but the edges are no longer constrained and the
  symbolic labels become `undetermined`.
- **Trusting a formula label for look-alike functions.** `erf` and `tanh`, or a Bessel function and a sine, got
  the wrong label in our tests.
- **Calling a tiny number zero.** A value printed as `0.0` after rounding may be `5e-17`. Print it in full
  before writing "exactly zero".

The numbers behind these statements are in [validation.md](../validation.md).

Back to the [index](README.md).
