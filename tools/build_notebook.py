"""Build the tutorial notebook, examples/kanscope_tutorial.ipynb, by running its cells.

Usage (from the repository root): python tools/build_notebook.py [--check]

The notebook is not written by hand. Its cells come from the chapters of the manual (docs/manual/src) and from
two more sources that exist only for the notebook (examples/tutorial). This script runs every code cell, in order
and in one namespace, as "Run all" does in Jupyter, and stores what each cell printed and the figures it drew.
It needs neither Jupyter nor nbformat: the cells are executed here and the file is written as JSON.

The chapter on pykan is placed last, as an appendix. It is executed only when pykan is installed; otherwise its
cells are stored without output, and a note says so.

--check: do not run anything; exit with an error when the cells of the notebook differ from the sources.
"""
from __future__ import annotations

import argparse
import base64
import contextlib
import importlib.util
import json
import os
import re
import sys
import tempfile
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_manual import parse  # noqa: E402

MANUAL = ROOT / "docs" / "manual" / "src"
EXTRA = ROOT / "examples" / "tutorial"
OUT = ROOT / "examples" / "kanscope_tutorial.ipynb"
SITE = "https://fronzi.github.io/kanscope"
PYKAN = "08_pykan"
IMAGE_WIDTH = 900

INTRO = """# kanscope: the whole library in one notebook

[kanscope](https://github.com/fronzi/kanscope) reads trained Kolmogorov–Arnold networks (KANs) in a way that does
not depend on how the network happens to be written.

This notebook goes through every tool of the library on small examples with a known answer, and draws every kind
of figure. It is the manual ({site}/manual/) in one file, plus two chapters that exist only here.

| | Chapter | You learn to |
|---|---|---|
{rows}

**Before you start.** Chapters 11 to 13 use functions of the development version (beta), which are experimental:

```bash
pip install "kanscope @ git+https://github.com/fronzi/kanscope"
```

The other chapters also run with the released version (`pip install kanscope`).

**How this notebook is made.** It is built by `tools/build_notebook.py`, which runs every cell from top to bottom
and stores the real output. Nothing in an output is typed by hand. The whole notebook takes a few minutes on a laptop.

**Read the limits.** These are small synthetic examples: one function, a few seeds, mostly no noise. They show how
the tools work. They do not show how well they work on your data. What is validated, and what is not, is in
{site}/validation/.
"""

SETUP_MD = """## Setup: show the figures in the notebook

`viz.render` writes every figure to files, in two visual themes (`editorial` and `modern`), with the plotted data
and a file of caveats next to each image. The cell below makes it also show the figure here, with its caveats.
Change `THEME` to see the other theme. The files go to a folder `figures/` next to the notebook; existing files
are never overwritten.
"""

SETUP_CODE = '''import kanscope as ks
from kanscope import viz
from IPython.display import Image, display

THEME = "editorial"                      # or "modern"

if not hasattr(viz, "render_to_files"):
    viz.render_to_files = viz.render     # the original function, kept under another name

def render_and_show(*args, **kwargs):
    """viz.render, then show the figure of the chosen theme and print its caveats."""
    out = viz.render_to_files(*args, **kwargs)
    display(Image(filename=str(out[THEME]["png"]), width=%d))
    for line in open(out[THEME]["caveats"]).read().split("## Provenance")[0].splitlines():
        if line.startswith("- "):
            print("Caveat:", line[2:])
    return out

viz.render = render_and_show
print("kanscope", ks.__version__)''' % IMAGE_WIDTH

APPENDIX_NOTE = ("> **Appendix.** This chapter needs pykan (`pip install pykan`). {state}\n\n")


def chapters():
    """[(stem, path, title, is_appendix)] in the order of the notebook: manual chapters, notebook-only chapters, pykan."""
    files = sorted(MANUAL.glob("[0-9]*.py")) + sorted(EXTRA.glob("[0-9]*.py"))
    files = [f for f in files if f.stem != PYKAN] + [f for f in files if f.stem == PYKAN]
    out = []
    for f in files:
        first = next(text for kind, text in parse(f) if kind == "md")
        out.append((f.stem, f, first.splitlines()[0].lstrip("# ").strip(), f.stem == PYKAN))
    return out


def clean_markdown(text: str) -> str:
    """Links between manual pages become links to the web site; 'Next' and 'Back to the index' lines are dropped."""
    lines = [ln for ln in text.splitlines() if not re.match(r"\s*(Next: \[|Back to the \[index\])", ln)]
    text = "\n".join(lines).rstrip()
    text = re.sub(r"\]\((\d\d_[a-z_]+)\.md\)", lambda m: f"]({SITE}/manual/{m.group(1)}/)", text)
    text = text.replace("](../validation.md)", f"]({SITE}/validation/)").replace("](README.md)", f"]({SITE}/manual/)")
    return text


def cells(pykan_runs: bool):
    """The cells of the notebook, without outputs: [(kind, text, run)]."""
    ch = chapters()
    learn = {}
    for line in (ROOT / "docs" / "manual" / "README.md").read_text().splitlines():
        m = re.match(r"\| (\d+) \| \[.*?\]\(.*?\).*? \| (.*) \|$", line)
        if m:
            learn[int(m.group(1))] = m.group(2)
    learn.update({12: "read what is proved about uniqueness, and check a network against it",
                  13: "use the remaining tools: gauge moves, seeds, relevance of inputs, tests on edges, starts, losses"})
    rows = []
    for stem, _, title, appendix in ch:
        n = int(stem[:2])
        name = title.split(". ", 1)[1] if ". " in title else title
        rows.append(f"| {'A' if appendix else n} | {name}{' (appendix, needs pykan)' if appendix else ''} | {learn.get(n, '')} |")
    out = [("md", INTRO.format(site=SITE, rows="\n".join(rows)), False), ("md", SETUP_MD, False), ("code", SETUP_CODE, True)]
    for stem, path, _, appendix in ch:
        first = True
        for kind, text in parse(path):
            if kind == "md":
                text = clean_markdown(text)
                if appendix and first:
                    state = "It was executed when this notebook was built." if pykan_runs else \
                        "pykan was not installed when this notebook was built, so the cells below have no output."
                    head, _, rest = text.partition("\n")
                    text = re.sub(r"^# \d+\. ", "# Appendix. ", head) + "\n\n" + APPENDIX_NOTE.format(state=state) + rest.lstrip("\n")
                first = False
                if text.strip():
                    out.append(("md", text, False))
            else:
                out.append(("code", text, pykan_runs or not appendix))
    return out


class _Stream:
    """Collects printed text into the ordered output list of the running cell."""

    def __init__(self, outputs):
        self.outputs = outputs

    def write(self, s):
        if not s:
            return 0
        if self.outputs and self.outputs[-1]["output_type"] == "stream":
            self.outputs[-1]["text"] += s
        else:
            self.outputs.append({"output_type": "stream", "name": "stdout", "text": s})
        return len(s)

    def flush(self):
        pass


def _fake_ipython(sink):
    """A stand-in for IPython.display, so that the notebook's own cells run here without Jupyter: display(Image(...))
    stores the image as a cell output, as Jupyter does."""
    class Image:
        def __init__(self, filename=None, width=None, **_):
            self.filename, self.width = filename, width

    def display(*objects):
        for o in objects:
            if isinstance(o, Image):
                data = base64.b64encode(Path(o.filename).read_bytes()).decode()
                meta = {"image/png": {"width": o.width}} if o.width else {}
                sink().append({"output_type": "display_data", "data": {"image/png": data, "text/plain": ["<IPython.core.display.Image object>"]},
                               "metadata": meta})
            else:
                print(repr(o))

    pkg, mod = types.ModuleType("IPython"), types.ModuleType("IPython.display")
    mod.Image, mod.display = Image, display
    pkg.display = mod
    pkg.get_ipython = lambda: None              # matplotlib asks, when a module called IPython is loaded
    pkg.version_info = (99, 0)
    return {"IPython": pkg, "IPython.display": mod}


def run(cell_list, workdir: Path):
    """Execute the code cells in one namespace, in order. Returns [(kind, text, outputs or None)]."""
    import matplotlib
    matplotlib.use("Agg")
    current = []
    fakes = _fake_ipython(lambda: current[0])
    ns = {"__name__": "__main__"}
    results, old = [], os.getcwd()
    os.chdir(workdir)
    try:
        for n, (kind, text, do_run) in enumerate(cell_list):
            if kind == "md" or not do_run:
                results.append((kind, text, None if kind == "md" else []))
                continue
            outputs = []
            current[:] = [outputs]
            t0 = time.time()
            # the stand-in is in place only while a cell that imports IPython runs (always the stand-in, also when
            # IPython is installed, so that outputs are stored the same way everywhere)
            saved = {k: sys.modules.get(k) for k in fakes} if "IPython" in text else {}
            sys.modules.update(fakes if saved else {})
            try:
                with contextlib.redirect_stdout(_Stream(outputs)):
                    exec(compile(text, f"cell {n}", "exec"), ns)
            finally:
                for k, v in saved.items():
                    if v is None:
                        sys.modules.pop(k, None)
                    else:
                        sys.modules[k] = v
            results.append((kind, text, outputs))
            print(f"cell {n:3d}: {time.time() - t0:5.1f} s", file=sys.stderr)
    finally:
        os.chdir(old)
        import matplotlib.pyplot as plt
        plt.close("all")
    return results


def _lines(text: str) -> list:
    parts = text.split("\n")
    return [p + "\n" for p in parts[:-1]] + ([parts[-1]] if parts[-1] else [])


def notebook(results) -> dict:
    out, count = [], 0
    for n, (kind, text, outputs) in enumerate(results):
        if kind == "md":
            out.append({"cell_type": "markdown", "id": f"cell-{n:04d}", "metadata": {}, "source": _lines(text)})
            continue
        count += 1
        outs = []
        for o in outputs:
            o = dict(o)
            if o["output_type"] == "stream":
                o["text"] = _lines(o["text"])
            outs.append(o)
        out.append({"cell_type": "code", "id": f"cell-{n:04d}", "metadata": {}, "execution_count": count if outputs else None,
                    "outputs": outs, "source": _lines(text)})
    return {"cells": out, "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}}}


def sources_of(nb: dict) -> list:
    return [(c["cell_type"] == "code" and "code" or "md", "".join(c["source"])) for c in nb["cells"]]


def in_sync() -> list:
    """Differences between the cells of the stored notebook and the sources (empty list: in sync)."""
    if not OUT.exists():
        return [f"{OUT.relative_to(ROOT)} does not exist"]
    have = sources_of(json.loads(OUT.read_text()))
    problems = []
    for pykan_runs in (False, True):             # the appendix note depends on whether pykan was installed
        want = [(k, t) for k, t, _ in cells(pykan_runs)]
        if have == want:
            return []
        if not problems:
            problems = [f"cell {i}: differs from the sources" for i, (a, b) in enumerate(zip(have, want)) if a != b][:5]
            if len(have) != len(want):
                problems.append(f"{len(have)} cells in the notebook, {len(want)} in the sources")
    return problems


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="only compare the notebook with its sources")
    args = ap.parse_args(argv)
    if args.check:
        problems = in_sync()
        print("\n".join(problems) or "in sync")
        return 1 if problems else 0
    sys.path.insert(0, str(ROOT / "src"))
    pykan_runs = importlib.util.find_spec("kan") is not None
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        results = run(cells(pykan_runs), Path(tmp))
    OUT.write_text(json.dumps(notebook(results), indent=1, ensure_ascii=False) + "\n")
    n_code = sum(k == "code" for k, *_ in results)
    n_fig = sum(o["output_type"] == "display_data" for _, _, outs in results for o in (outs or []))
    print(f"{OUT.relative_to(ROOT)}: {len(results)} cells ({n_code} code), {n_fig} figures, {OUT.stat().st_size / 1e6:.1f} MB, "
          f"{time.time() - t0:.0f} s; pykan appendix executed: {pykan_runs}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
