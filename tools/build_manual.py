"""Build the user manual by running its examples.

Usage (from the repository root): python tools/build_manual.py [chapter-stem ...]

Every chapter is a Python script in docs/manual/src/. A script is a sequence of cells:

    # %% md
    # Markdown text (each line starts with "# ").
    # %%
    python code

The builder runs the code cells of a chapter in one namespace, captures what they print, collects the figures they
save in figures/<theme>/, and writes docs/manual/<chapter>.md with the code, the real output and the figures.
Nothing in the output blocks is typed by hand. The same runner is used by tests/test_manual.py.
"""
from __future__ import annotations

import contextlib
import io
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "docs" / "manual" / "src"
OUT = ROOT / "docs" / "manual"
MAX_OUTPUT_LINES = 60


def parse(path: Path):
    """Return a list of (kind, text) cells, kind in {'md', 'code'}."""
    cells, kind, buf = [], None, []
    for line in path.read_text().splitlines():
        s = line.strip()
        if s.startswith("# %%"):
            if kind is not None:
                cells.append((kind, buf))
            kind, buf = ("md" if s[4:].strip() == "md" else "code"), []
        elif kind is not None:
            buf.append(line)
    if kind is not None:
        cells.append((kind, buf))
    out = []
    for kind, buf in cells:
        if kind == "md":
            text = "\n".join(b[2:] if b.startswith("# ") else b.lstrip("#") for b in buf).strip()
        else:
            text = "\n".join(buf).strip("\n")
        if text.strip():
            out.append((kind, text))
    return out


def run_chapter(path: Path, workdir: Path):
    """Execute the code cells of a chapter in ``workdir``. Returns a list of
    (kind, text, output, new_figures) with output and figures filled for code cells."""
    import matplotlib
    matplotlib.use("Agg")
    cells = parse(path)
    ns = {"__name__": "__manual__"}
    results, seen = [], set()
    old = os.getcwd()
    os.chdir(workdir)
    try:
        for kind, text in cells:
            if kind == "md":
                results.append((kind, text, "", []))
                continue
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                exec(compile(text, f"{path.name}", "exec"), ns)
            figs = sorted(p for p in Path("figures/editorial").glob("*.png") if p.name not in seen) \
                if Path("figures/editorial").exists() else []
            seen.update(p.name for p in figs)
            results.append((kind, text, buf.getvalue().rstrip(), [p.name for p in figs]))
    finally:
        os.chdir(old)
        import matplotlib.pyplot as plt
        plt.close("all")
    return results


def _caveats(workdir: Path, png: str):
    f = workdir / "figures" / "editorial" / png.replace(".png", "_caveats.md")
    if not f.exists():
        return []
    out = []
    for line in f.read_text().splitlines():
        if line.startswith("## Provenance"):
            break
        if line.startswith("- "):
            out.append(line[2:])
    return out


def write_markdown(stem: str, results, workdir: Path):
    lines = []
    for kind, text, output, figs in results:
        if kind == "md":
            lines += [text, ""]
            continue
        lines += ["```python", text, "```", ""]
        if output:
            ol = output.splitlines()
            if len(ol) > MAX_OUTPUT_LINES:
                ol = ol[:MAX_OUTPUT_LINES] + [f"... ({len(ol) - MAX_OUTPUT_LINES} more lines)"]
            lines += ["Output:", "", "```text", *ol, "```", ""]
        for png in figs:
            lines += [f"![{png[:-4]}](figures/editorial/{png})", "",
                      f"*Same figure in the other theme: [modern](figures/modern/{png}).*", ""]
            cav = _caveats(workdir, png)
            if cav:
                lines += ["Caveats of this figure:", ""] + [f"- {c}" for c in cav] + [""]
    (OUT / f"{stem}.md").write_text("\n".join(lines).rstrip() + "\n")


def build(stems=None):
    sys.path.insert(0, str(ROOT / "src"))
    chapters = sorted(SRC.glob("[0-9]*.py"))
    if stems:
        chapters = [c for c in chapters if c.stem in stems]
    for ch in chapters:
        t0 = time.time()
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            results = run_chapter(ch, tmp)
            for theme in ("editorial", "modern"):
                src = tmp / "figures" / theme
                if src.exists():
                    dst = OUT / "figures" / theme
                    dst.mkdir(parents=True, exist_ok=True)
                    for f in src.glob("*.png"):
                        shutil.copyfile(f, dst / f.name)
            write_markdown(ch.stem, results, tmp)
        print(f"{ch.stem}: {time.time() - t0:.0f} s")


if __name__ == "__main__":
    build(sys.argv[1:] or None)
