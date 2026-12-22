# kanscope user manual

A practical guide, with examples you can run. Every code block on these pages was executed to build the page, and
every output block is the real output (see "How this manual is built" below).

**Before you start**

```bash
pip install kanscope
```

All examples start with the same three lines:

```python
import torch
import kanscope as ks
torch.set_default_dtype(torch.float64)
```

## Chapters

| | Chapter | You learn to |
|---|---|---|
| 1 | [First steps](01_first_steps.md) | train a KAN, check its accuracy, draw it |
| 2 | [Canonical form](02_canonical_form.md) | tell whether two networks are the same model |
| 3 | [Identifiability](03_identifiability.md) | check whether the data pin the model down |
| 4 | [Importance of the inputs](04_sobol.md) | compute Sobol indices, also for correlated inputs |
| 5 | [Several seeds](05_basins.md) | find the different solutions that training can reach |
| 6 | [Formulas for the edges](06_symbolic.md) | get a formula for each edge, with its probability |
| 7 | [Units of measure](07_units.md) | build models that respect physical units |
| 8 | [Models trained with pykan](08_pykan.md) | import a pykan model |
| 9 | [Limits and common mistakes](09_limits.md) | handle noise, check that training converged, know what each tool cannot say |
| 10 | [Uncertainty bands of an edge](10_edge_bands.md) | put a band around an edge, and know where it can be trusted |
| 11 | [Pruning](11_pruning.md) (pre-release only) | make a network smaller in two ways, and read what each step cost |

**All in one notebook.** The chapters, with two more on the uniqueness tools and on the remaining functions, are also
in one Jupyter notebook with its outputs and figures: [`examples/kanscope_tutorial.ipynb`](../../examples/kanscope_tutorial.ipynb).

## A suggested workflow

1. Train a small model and check its test error (chapter 1).
2. Check the architecture and the trained model for hidden freedom (chapter 3).
3. Train several seeds and look at the basins (chapter 5).
4. Report quantities of the *function* first: Sobol indices (chapter 4).
5. Only then read the edges: canonical form (chapter 2) and formulas with their probabilities (chapter 6).
6. Say what you could not determine. The reports are written to make that easy.

## The one idea behind the library

A trained KAN can be written in many equivalent ways. Some numbers you can read from it depend on the way it is
written; others do not. kanscope separates the two. Whenever you can, report the numbers that do not depend on the
writing.

## Figures

Every figure is produced in two visual themes, `editorial` and `modern`, from the same data. The pages show the
editorial one and link the other. `viz.render` also writes, next to each image, the plotted data (`.json`) and a
caveats file.

## How this manual is built

The source of each chapter is a Python script in [`src/`](src/). The script `tools/build_manual.py` runs them and
writes these pages, so the outputs cannot drift from the code. The test suite runs the same scripts.

```bash
python tools/build_manual.py
```

The outputs shown were produced with kanscope 0.1.2, Python 3.10, PyTorch 2.2 and NumPy 1.26 on an Apple M1 Pro
(chapter 11 and the notebook: kanscope 0.2.0b1, Python 3.10, PyTorch 2.14 and NumPy 2.2).
Other versions can change the last digits.
