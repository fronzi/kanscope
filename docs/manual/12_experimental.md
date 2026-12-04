# 12. Experimental tools

`kanscope.experimental` holds tools whose code is tested but whose benefit is not established. They are kept apart
on purpose: nothing else in the library uses them, and they may change or disappear.

```python
import torch
import kanscope as ks
from kanscope import experimental as kx

torch.set_default_dtype(torch.float64)
print(", ".join(kx.__all__))
try:
    ks.shape_tests
except AttributeError as error:
    print(error)
```

Output:

```text
losses, AnchoredKAN, fit_anchored, EdgeTest, edge_test, shape_tests, Pursuit, StartReport, StuckReport, clipped_predictor, fit_curriculum, fit_started, pursuit, pursuit_directions, set_directions, stuck_check
kanscope.shape_tests is experimental: use kanscope.experimental.shape_tests (see kanscope.experimental for the measured status of each tool)
```

## What we measured (synthetic data, December 2026)

| Tool | What it does | Measured | Verdict |
|---|---|---|---|
| `shape_tests`, `edge_test` | says if an edge is absent, a straight line, or curved | 109 of 120 linear and 280 of 280 curved edges right; but 13.7% false edges on pure noise, against 5% nominal | not reliable yet |
| `pursuit`, `stuck_check` | warns when a simpler one-direction model predicts better than the trained network | 0 false alarms in 88; sees only 5 to 8 of 32 stuck trainings | silence is not evidence |
| `set_directions`, `pursuit_directions`, `fit_curriculum`, `fit_started`, `clipped_predictor` | other starting points for training | a confirmation study on 168 datasets supported none of its five hypotheses; no dataset got worse by more than 0.10 | no shown benefit |
| `fit_anchored`, `AnchoredKAN` | a linear model plus a KAN on what is left | correct on known answers; not tested on real data | untested benefit |
| `losses` | quantile and probabilistic losses for `fit(loss=...)` | work as designed | outside the main scope |

Two arguments of `fit` are also experimental: `slope=` and `curvature=` (penalties on the function that do not
depend on how the network is written). Their default is 0, which leaves training unchanged; their benefit has not
been tested.

## If you use them

- Say in your report that the tool is experimental and quote the line of the table above.
- Do not base a conclusion on one of them alone.
- Tell us what you find: these tools move to the main library only with evidence.

Back to the [index](README.md).
