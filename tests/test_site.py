"""The web site is collected from files of the repository by tools/build_site.py. These tests need only Python:
they check the collection, the links and the navigation, not the HTML (that needs MkDocs: `build_site.py --build`)."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
build_site = pytest.importorskip("build_site")


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    out = tmp_path_factory.mktemp("site_src")
    return out, build_site.collect(out)


def test_no_broken_link_and_every_page_is_in_the_navigation(site):
    out, _ = site
    assert build_site.problems(out, ROOT / "mkdocs.yml") == []


def test_every_module_has_a_reference_page_and_beta_modules_are_marked(site):
    out, pages = site
    mods = build_site.modules()
    assert "sobol" in mods and "viz.plots" in mods and not any(m.split(".")[-1].startswith("_") for m in mods)
    assert set(build_site.BETA_ONLY) <= set(mods)                    # a module removed or renamed is noticed
    for m in mods:
        text = (out / "reference" / f"{m}.md").read_text()
        assert ("Only in the beta" in text) == (m in build_site.BETA_ONLY)
    index = (out / "reference" / "index.md").read_text()
    released, beta = index.split("## Only in the beta")
    assert "kanscope.sobol`" in released and "kanscope.starts`" in beta and "kanscope.starts`" not in released


def test_reference_shows_signatures_and_docstrings_as_written(site):
    out, _ = site
    text = (out / "reference" / "sobol.md").read_text()
    assert "## `sobol`" in text and "```python\nsobol(" in text
    assert "S^clo_u = Var(E[f | x_u]) / Var(f)" in text              # the layout of a formula is kept
    assert "_" not in [h[4:5] for h in text.splitlines() if h.startswith("## `")]   # no private name


def test_links_are_moved_to_their_new_places():
    mapping = build_site.sources()
    r = lambda text, src, dst: build_site.rewrite(text, src, dst, mapping)
    assert r("[v](../validation.md)", "docs/manual/09_limits.md", "manual/09_limits.md") == "[v](../validation.md)"
    assert r("[m](docs/manual/README.md)", "README.md", "limits.md") == "[m](manual.md)"
    assert r("[t](tests/test_sobol.py)", "README.md", "limits.md") == \
        "[t](https://github.com/fronzi/kanscope/blob/main/tests/test_sobol.py)"
    assert r('<img src="docs/gallery/modern/network.png">', "README.md", "gallery/index.md") == '<img src="modern/network.png">'
    assert r("```\n[a](b.md)\n```", "README.md", "limits.md") == "```\n[a](b.md)\n```"      # code is left alone
    assert r("[x](https://example.org)", "README.md", "limits.md") == "[x](https://example.org)"


def test_github_math_is_converted_for_the_site():
    assert build_site.site_math("a $`x_j`$ b") == "a $x_j$ b"
    assert build_site.site_math("```math\nE=mc^2\n```\n") == "$$\nE=mc^2\n$$\n"
    assert build_site.site_math("```python\nx = 1\n```\n") == "```python\nx = 1\n```\n"
    assert build_site.quote_lists("> **Errata.**\n> 1. one\n> 2. two\n") == "> **Errata.**\n>\n> 1. one\n> 2. two\n"


def test_long_signatures_are_wrapped_one_argument_per_line():
    s = build_site.wrapped("f(" + ", ".join(f"argument_{i}=(1, 2)" for i in range(12)) + ") -> int")
    assert s.startswith("f(\n    argument_0=(1, 2),\n") and s.endswith(") -> int") and s.count("\n") == 13
    assert build_site.wrapped("f(a, b)") == "f(a, b)"


def test_gallery_pages_show_each_theme(site):
    out, _ = site
    assert 'src="modern/network.png"' in (out / "gallery" / "index.md").read_text()
    editorial = (out / "gallery" / "editorial.md").read_text()
    assert 'src="editorial/network.png"' in editorial and 'src="modern/' not in editorial
    assert (out / "gallery" / "editorial" / "network.png").is_file()
