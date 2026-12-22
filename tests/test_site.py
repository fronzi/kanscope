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
    # a page that is not an index is served one folder deeper, and MkDocs does not change addresses written in HTML
    assert r('<img src="docs/gallery/editorial/network.png">', "README.md", "gallery/editorial.md") == \
        '<img src="../editorial/network.png">'
    assert r("![n](docs/gallery/editorial/network.png)", "README.md", "gallery/editorial.md") == "![n](editorial/network.png)"
    # the README writes its images in full (they must show on PyPI); the site uses its own copy
    full = "https://raw.githubusercontent.com/fronzi/kanscope/main/docs/gallery/modern/network.png"
    assert r(f'<img src="{full}">', "README.md", "gallery/index.md") == '<img src="modern/network.png">'
    other = "https://raw.githubusercontent.com/fronzi/kanscope/v0.1.0/docs/assets/kanscope_logo_800.png"
    assert r(f'<img src="{other}">', "README.md", "gallery/index.md") == f'<img src="{other}">'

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
    assert 'src="../editorial/network.png"' in editorial and 'modern/network.png' not in editorial   # served as gallery/editorial/
    assert (out / "gallery" / "editorial" / "network.png").is_file()
    assert "`editorial`, shown here" in editorial and "`modern`, shown here" in (out / "gallery" / "index.md").read_text()


def test_every_image_written_in_html_exists_where_the_page_is_served(site):
    """<img src> is not touched by MkDocs: its address must be right for the folder the page is served from."""
    import posixpath
    import re
    out, _ = site
    seen = 0
    for page in out.rglob("*.md"):
        rel = page.relative_to(out).as_posix()
        served = posixpath.dirname(rel) if posixpath.basename(rel) == "index.md" else rel[:-3]
        for src in re.findall(r'<img[^>]*\ssrc="([^"]+)"', page.read_text()):
            if re.match(r"[a-z][a-z0-9+.-]*:", src):
                continue
            seen += 1
            assert (out / posixpath.normpath(posixpath.join(served, src))).is_file(), f"{rel}: {src}"
    assert seen >= 10                                                # the two gallery pages


def test_readme_has_no_relative_address():
    """The README is also the page of the package on PyPI, where a relative link or image leads nowhere."""
    import re
    text = (ROOT / "README.md").read_text()
    urls = re.findall(r"\]\(([^)]+)\)", text) + re.findall(r'(?:src|href)="([^"]+)"', text)
    assert urls and [u for u in urls if not re.match(r"(https?:|#)", u)] == []
