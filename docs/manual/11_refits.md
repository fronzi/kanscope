# 11. Which inputs matter? A check over many refits

A model can give a non-zero edge to an input that has nothing to do with the target. How large must an edge be
before you believe it?

`refit_study` answers with a reference made from your own data. It adds a shuffled copy of every input (a
"shadow": same values, no relation with the target), trains the model many times on resampled data, and counts
how often each real input matters more than every shadow.

The score is computed from the function (how much the output changes when one input is shuffled), so it does not
depend on how the network is written, and the same idea works for any kind of model.

## Example

```python
import numpy as np
import torch
import kanscope as ks

torch.set_default_dtype(torch.float64)
torch.manual_seed(0)
X = torch.rand(600, 4) * 2 - 1
y = torch.sin(np.pi * X[:, 0]) + X[:, 1] ** 2 + 0.5 * torch.randn(600)     # x3 and x4 do nothing; strong noise

study = ks.refit_study([4, 1], X, y, n_refits=10, steps=500, smooth=1e-3)
print(study.summary())
print("labels:", study.labels())
```

Output:

```text
input 0: above shuffled inputs in 100 % of 10 refits -> above null
input 1: above shuffled inputs in 100 % of 10 refits -> above null
input 2: above shuffled inputs in 70 % of 10 refits -> unclear
input 3: above shuffled inputs in 30 % of 10 refits -> at null
labels: ['above null', 'above null', 'unclear', 'at null']
```

How to read it:

- **above null**: the input beat every shuffled input in at least 90% of the refits. It matters.
- **at null**: it did so in fewer than half of the refits. No evidence that it matters.
- **unclear**: in between. More data or more refits are needed.

An input that does nothing beats all the shadows by chance about once in `d + 1` refits (here 1 in 5).

In this example the third input does nothing and is still labelled "unclear". This is a real limit of the
method, not an accident of the example. The refits use the same dataset. If an input that does nothing happens to
be slightly correlated with the noise of this dataset, it keeps that luck in every refit, while the shadows are
reshuffled each time. We repeated this example on 8 datasets: the two relevant inputs were labelled "above null"
in 16 cases of 16; the two inputs that do nothing were labelled "at null" in 11 cases of 16, "unclear" in 4,
and wrongly "above null" in 1. So "above null" is good evidence but not proof, and "unclear" should be read as
"probably nothing".

## Score of one trained model

`input_scores` gives the same function-level score for a single model.

```python
model = ks.KAN([4, 2, 1], K=6, seed=0)
ks.fit(model, X, y, steps=800, smooth=1e-3)
print("scores:", np.round(ks.input_scores(model, X), 3))
```

Output:

```text
scores: [0.731 0.27  0.077 0.046]
```

## Options and limits

- **Time-ordered data**: pass `block=` (a number of rows) so that the resampling keeps neighbouring rows together.
- **Correlated inputs**: pass `conditional=True`. Each input is then compared with its own shadow, which keeps the
  linear relation with the other inputs. Only the label "above null" is meaningful in that mode.
- A real input that does nothing but is correlated with a relevant one can still score above ordinary shadows.
- The thresholds 0.9 and 0.5 are conventions.
- The answer is about an input, not about a single edge.
- It costs `n_refits` trainings.

Next: [12. Experimental tools](12_experimental.md)
