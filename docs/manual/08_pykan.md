# 8. Models trained with pykan

[pykan](https://github.com/KindXiaoming/pykan) is the original KAN package. If you already have a model trained
with it, `from_pykan` converts it into a kanscope model, and all the tools of the previous chapters apply.

This chapter needs pykan (`pip install pykan`); the rest of the manual does not.

## Convert a model

We build a small pykan model. In real use you would take your trained model instead.

```python
import contextlib, io
import torch
import kan                                       # pykan
import kanscope as ks

torch.set_default_dtype(torch.float64)
torch.manual_seed(0)
X = torch.rand(800, 2) * 2 - 1

def make_pykan(**options):
    with contextlib.redirect_stdout(io.StringIO()):          # pykan prints messages when it creates a model
        pk = kan.KAN(width=[2, 3, 1], grid=5, k=3, seed=0, auto_save=False, symbolic_enabled=False, **options)
        pk(X)
        pk.update_grid(X)                                    # the grids follow the data, as in pykan training
    return pk

# uniform grids (grid_eps=1) and no residual "base" function: the case that converts exactly
pk = make_pykan(grid_eps=1.0, scale_base_mu=0.0, scale_base_sigma=0.0)
model, report = ks.from_pykan(pk, X)
print(report.summary())
```

Output:

```text
exact basis: True   residual b(x) active: False
max edge relative error on the grid domain: 7.04e-14
max |f_pykan - f_kanscope| on X: 2.08e-17 (fraction of X outside a grid: 0)
  - outside the grid domains pykan decays to zero and kanscope extrapolates constants
```

The report tells you whether the conversion is exact. Here it is: `exact basis: True`, and the two models agree
to rounding error on the data.

## When the conversion is only approximate

With the default pykan settings two things differ from kanscope:

- pykan edges have a spline part and a "base" function (SiLU); kanscope edges have no base function;
- pykan grids adapt to the data and are not uniform; kanscope uses uniform grids.

`from_pykan` then fits every pykan edge with a kanscope edge and reports the error of that fit.
A finer grid makes the error smaller.

```python
pk_default = make_pykan()                        # default pykan settings
for grid in (5, 20, 80):
    _, rep = ks.from_pykan(pk_default, X, grid=grid)
    print(f"grid = {grid:3d}   exact: {rep.exact_basis}   base active: {rep.base_active}   "
          f"largest relative error of an edge: {rep.max_rel_err:.1e}   "
          f"largest difference on the data: {rep.data_max_abs_err:.1e}")
```

Output:

```text
grid =   5   exact: False   base active: True   largest relative error of an edge: 1.9e-02   largest difference on the data: 1.9e-04
grid =  20   exact: False   base active: True   largest relative error of an edge: 9.7e-04   largest difference on the data: 7.2e-06
grid =  80   exact: False   base active: True   largest relative error of an edge: 3.4e-05   largest difference on the data: 1.4e-07
```

Read these errors before using the converted model: every later result inherits them.

## Then use any tool

```python
canonical, creport = ks.canonicalize(model, X)
print(creport.summary())
print()
r = ks.sobol(model)
print(r.summary(["x1", "x2"]))
```

Output:

```text
min |Corr(x_j,f)|=0.345  min sign statistic=0.345  min order gap=0.583  min importance=0.0191  min Var ratio=0.968  clean=True

Sobol indices, output 0: method=mc (estimate), measure=uniform, Var f=2.23801e-06
   input     first     total
      x1   0.66886   0.66892
      x2   0.33105   0.33109
sum of first-order = 0.99992 (1 - this = interaction share)
! Monte Carlo estimate (n=16384, bootstrap 95% intervals in .ci); second order not computed
```

The Sobol indices are computed with a fallback method (see `method` in the first line), because the converted
model has B-spline edges.

## Limits

- Tested with pykan 0.2.8.
- Not supported: multiplication nodes and edges that pykan has already replaced by symbolic functions.
- Converted models have B-spline edges. For those, the closed Sobol formula of chapter 4 is not available
  (`sobol` uses its fallback). `local_identifiability` also works differently: for B-splines the rescaling of a
  hidden node is only an approximate symmetry, and the report says so. Polynomial edges give cleaner answers.

Next: [9. Limits and common mistakes](09_limits.md)
