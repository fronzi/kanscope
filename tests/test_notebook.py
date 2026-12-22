"""The tutorial notebook (examples/kanscope_tutorial.ipynb) is built from sources by tools/build_notebook.py.
The fast tests check that the stored file matches its sources and is complete; the slow one runs the two chapters
that exist only for the notebook (the others are run by tests/test_manual.py)."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
build_notebook = pytest.importorskip("build_notebook")              # not in the source package: these tests need the repository

EXTRA = sorted((ROOT / "examples" / "tutorial").glob("[0-9]*.py"))


@pytest.fixture(scope="module")
def nb():
    return json.loads(build_notebook.OUT.read_text())


def test_notebook_matches_its_sources():
    assert build_notebook.in_sync() == []


def test_every_chapter_is_in_the_notebook(nb):
    heads = ["".join(c["source"]).splitlines()[0] for c in nb["cells"] if c["cell_type"] == "markdown"]
    stems = [stem for stem, *_ in build_notebook.chapters()]
    assert len(stems) == len(set(stems)) and stems[-1] == build_notebook.PYKAN       # the pykan chapter is the appendix
    assert sum(h.startswith("# ") for h in heads) == len(stems) + 1                   # the chapters and the title
    assert any(h.startswith("# 11. Pruning") for h in heads) and any(h.startswith("# 12. Uniqueness") for h in heads)


def test_stored_outputs_are_complete(nb):
    assert nb["nbformat"] == 4 and len({c["id"] for c in nb["cells"]}) == len(nb["cells"])
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    start = next(i for i, c in enumerate(nb["cells"]) if "".join(c["source"]).startswith("# Appendix."))
    main = [c for c in nb["cells"][:start] if c["cell_type"] == "code"]
    silent = [c for c in main if not c["outputs"]]
    assert silent == []                                                               # every executed cell shows something
    outputs = [o for c in code for o in c["outputs"]]
    assert not any(o["output_type"] == "error" for o in outputs)
    assert sum(o["output_type"] == "display_data" for o in outputs) >= 20             # every kind of figure is drawn


def test_links_between_pages_point_to_the_site():
    text = build_notebook.clean_markdown("See [2. Canonical form](02_canonical_form.md) and [v](../validation.md).\n"
                                         "Next: [3. Identifiability](03_identifiability.md)")
    assert text == (f"See [2. Canonical form]({build_notebook.SITE}/manual/02_canonical_form/) and "
                    f"[v]({build_notebook.SITE}/validation/).")


@pytest.mark.slow
@pytest.mark.parametrize("chapter", EXTRA, ids=lambda p: p.stem)
def test_notebook_only_chapter_runs(chapter, tmp_path):
    from build_manual import run_chapter
    results = run_chapter(chapter, tmp_path)
    assert any(kind == "code" for kind, *_ in results)
