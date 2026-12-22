# Install

kanscope needs Python 3.10 or later. It installs PyTorch, NumPy, SciPy, matplotlib and SymPy if they are missing.

## The stable version

```bash
pip install kanscope
```

This gives version 0.1.3.

## The pre-release

Version 0.2.0b1 is a pre-release (beta). It has functions that are not in 0.1.3; several are experimental.

```bash
pip install --pre kanscope
```

Both versions are archived on Zenodo. The development branch, which can be ahead of the pre-release:

```bash
pip install "kanscope @ git+https://github.com/fronzi/kanscope"
```

## For development

From a clone of the repository:

```bash
pip install -e .[dev]
```

Then run the tests:

```bash
pytest -q
```

## Optional extras

| extra | what it adds | needed for |
|---|---|---|
| `pykan` | pykan 0.2.8 or later | importing a model trained with pykan ([guide](manual/08_pykan.md)) |
| `bench` | scikit-learn | the comparison scripts of the repository |
| (none) | `pip install -r tools/site_requirements.txt` | building these pages (MkDocs; torch is not needed) |

## Check the installation

```python
import kanscope as ks
print(ks.__version__)
```

All examples in these pages start with:

```python
import torch
import kanscope as ks
torch.set_default_dtype(torch.float64)
```

Double precision matters: the identifiability and Sobol computations are tested in double precision only.
