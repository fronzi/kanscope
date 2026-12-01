# 7. Units of measure

A physical law does not change when you change the units. A network trained on raw numbers does not know this:
multiply every length by 1000 (metres to millimetres) and its predictions are usually wrong.

kanscope has three tools for this:

- `pi_groups` finds the dimensionless combinations of your variables (Buckingham Pi theorem), in exact arithmetic;
- `DimensionalKAN` is a KAN that takes those combinations as inputs, so it respects the units by construction;
- `homogeneity_residual` checks whether *any* model respects the units on your data.

## Dimensionless groups

Example: the drag force `F` on a body of size `L` moving at speed `v` in a fluid of density `rho` and
viscosity `mu`. Units are written in SI, without prefixes.

```python
import torch
import kanscope as ks

torch.set_default_dtype(torch.float64)

variables = {"rho": "kg m^-3", "v": "m/s", "L": "m", "mu": "Pa s"}
basis = ks.pi_groups(variables, "N")            # the output is a force, in newton
print(basis.summary())
```

Output:

```text
4 variables, rank 3, 1 dimensionless groups (repeating: rho, v, L)
  pi_1 = mu / (rho v L)
  y / (rho v^2 L^2) is dimensionless
```

The program found one dimensionless group (the inverse of the Reynolds number, or the Reynolds number itself,
depending on the choice of repeating variables) and the combination that carries the units of the force.
Any valid law must have the form `F = reference * g(group)`.

The choice of groups is not unique. You can ask for other repeating variables with
`pi_groups(variables, "N", repeating=[...])`. Always say which basis you used when you report a result.

## A model that respects the units

We generate data from a synthetic drag law and fit a `DimensionalKAN`.

```python
def law(Z):                                     # synthetic law: F = rho v^2 L^2 (24/Re + 0.4)
    rho, v, L, mu = Z.T
    return rho * v ** 2 * L ** 2 * (24 * mu / (rho * v * L) + 0.4)

g = torch.Generator().manual_seed(2)
X = torch.exp(-1 + 2 * torch.rand(1500, 4, generator=g))     # every variable between 0.37 and 2.7
y = law(X)

model = ks.DimensionalKAN(basis, hidden=(2,), log_output=True, K=6, seed=0)
ks.fit_dimensional(model, X, y, steps=1500, lr=1e-2)

def median_rel_error(m, Z):
    with torch.no_grad():
        return float(((m(Z)[:, 0] - law(Z)) / law(Z)).abs().median())

print(f"median relative error on the training range: {median_rel_error(model, X):.2e}")
```

Output:

```text
median relative error on the training range: 1.63e-03
```

`log_output=True` is for outputs that are always positive: the model then learns the logarithm of the law.

## The test that matters: change the scale

Multiply the size `L` and the viscosity `mu` by 10. The Reynolds numbers stay the same, but the raw inputs are now
far outside the range seen in training. A model that respects the units must keep the same accuracy.
We compare with an ordinary KAN trained on the raw variables.

```python
X_big = X.clone()
X_big[:, 2] *= 10
X_big[:, 3] *= 10

raw = ks.KAN([4, 3, 1], K=6, seed=0, domain=(X.min(0).values, X.max(0).values))
ks.fit(raw, X, torch.log(y), steps=1500)        # same information: learns log F from the raw inputs

def median_rel_error_raw(Z):
    with torch.no_grad():
        return float(((torch.exp(raw(Z)[:, 0]) - law(Z)) / law(Z)).abs().median())

print("                         training range   L and mu x 10")
print(f"DimensionalKAN            {median_rel_error(model, X):.2e}        {median_rel_error(model, X_big):.2e}")
print(f"ordinary KAN, raw inputs  {median_rel_error_raw(X):.2e}        {median_rel_error_raw(X_big):.2e}")
```

Output:

```text
                         training range   L and mu x 10
DimensionalKAN            1.63e-03        1.63e-03
ordinary KAN, raw inputs  1.12e-02        9.33e-01
```

The units-aware model has the same error in both columns. The ordinary model is only valid where it was trained.

## Check any model

`homogeneity_residual` measures how badly a model breaks the rule "changing the units must not change the law".
It is 0 (up to rounding) for a model that respects the units, and it works on the data points themselves.

```python
for name, fn in (("true law", law), ("DimensionalKAN", model),
                 ("ordinary KAN", lambda Z: torch.exp(raw(Z)[:, 0]))):
    res = ks.homogeneity_residual(fn, X, variables, "N")
    print(f"{name:16s} overall residual = {res['overall']:.1e}")
```

Output:

```text
true law         overall residual = 7.4e-17
DimensionalKAN   overall residual = 4.7e-17
ordinary KAN     overall residual = 2.0e-02
```

## Limits

- Units are parsed in coherent SI without prefixes: write `m`, not `km` or `mm`.
- Using dimensionless groups as inputs of a model is a known idea; kanscope makes it convenient for KANs and
  exact in the arithmetic.
- The groups are fixed before training. Learning the exponents of the groups is not implemented.
- Importance values on the groups depend on which groups you chose.

Next: [8. Models trained with pykan](08_pykan.md)
