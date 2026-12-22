"""Collect the pages of the web site in one folder, check their links, and optionally build the site with MkDocs.

The site is made of files that already exist in the repository, so that nothing is written twice:

    docs/site/*.md            -> the same names (home, install, quickstart)
    docs/manual/README.md     -> manual.md; docs/manual/NN_*.md and their figures -> manual/
    README.md, "Gallery"      -> gallery/index.md (modern theme) and gallery/editorial.md; the PNG files -> gallery/
    docs/gallery/*_caveats.md -> gallery/caveats.md (one page)
    docs/validation.md        -> validation.md
    README.md, "What it does not do" -> limits.md
    docs/theory/gauge-identifiability.md -> theory.md; docs/related-work.md -> related-work.md; CHANGELOG.md -> changelog.md
    one page per module       -> reference/<module>.md (signatures and docstrings, read from the source without importing)

Links between these files are rewritten to the new places; links to other files of the repository become links to GitHub.

    python tools/build_site.py            # collect and check (needs nothing but Python)
    python tools/build_site.py --build    # then run `mkdocs build --strict` (needs tools/site_requirements.txt)
    python tools/build_site.py --serve    # a local preview
"""
from __future__ import annotations

import argparse, ast, os, posixpath, re, shutil, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = "https://github.com/fronzi/kanscope"
BRANCH = "main"
PACKAGE = "kanscope"
RELEASED = "0.1.3"
# Modules that are not in the released version (RELEASED). The reference lists them apart. tests/test_site.py checks
# that every module is either here or in the released list of the reference page, so a new module cannot be forgotten.
BETA_ONLY = ("alignment", "anchor", "curvature", "losses", "prune", "regularise", "resample", "starts", "uniqueness",
             "viz.prune_plots")
RENAMED = {"docs/manual/README.md": "manual.md", "docs/validation.md": "validation.md",
           "docs/theory/gauge-identifiability.md": "theory.md", "docs/related-work.md": "related-work.md",
           "CHANGELOG.md": "changelog.md"}
ASSETS = ("logo.png", "logo-dark.png", "favicon.png")
STYLES = ("modern", "editorial")
LIMITS = "limits.md"
LINK = re.compile(r"(\]\()([^)\s]+)(\))")
FENCE = re.compile(r"(^```.*?^```[^\n]*$)", re.M | re.S)


def modules(root: Path = ROOT) -> list[str]:
    """Public modules of the package, as dotted names below it ("sobol", "viz.plots"), read from the file names."""
    base = root / "src" / PACKAGE
    names = [p.relative_to(base).with_suffix("").as_posix().replace("/", ".") for p in sorted(base.rglob("*.py"))]
    return [n for n in names if not n.split(".")[-1].startswith("_")]


def first_line(module: str, root: Path = ROOT) -> str:
    """The first paragraph of the module docstring, on one line (read with `ast`: the package is not imported)."""
    doc = ast.get_docstring(ast.parse((root / "src" / PACKAGE / (module.replace(".", "/") + ".py")).read_text())) or ""
    return " ".join(line.strip() for line in doc.strip().split("\n\n")[0].splitlines())


def sources(root: Path = ROOT) -> dict[str, str]:
    """Repository path -> site path, for every file that is copied."""
    out = dict(RENAMED)
    for p in sorted((root / "docs" / "site").glob("*.md")):
        out[p.relative_to(root).as_posix()] = p.name
    for p in sorted((root / "docs" / "manual").glob("[0-9][0-9]_*.md")):
        out[p.relative_to(root).as_posix()] = f"manual/{p.name}"
    for p in sorted((root / "docs" / "manual" / "figures").rglob("*.png")):
        out[p.relative_to(root).as_posix()] = p.relative_to(root / "docs").as_posix()
    for style in STYLES:
        for p in sorted((root / "docs" / "gallery" / style).glob("*.png")):
            out[p.relative_to(root).as_posix()] = p.relative_to(root / "docs").as_posix()
    for name in ASSETS:
        out[f"docs/assets/{name}"] = f"assets/{name}"
    return out


def rewrite(text: str, source: str, target: str, mapping: dict[str, str], root: Path = ROOT, limits: str = LIMITS) -> str:
    """The text of repository file `source`, with its links changed for its new place `target` in the site."""
    prefix = f"{REPOSITORY}/blob/{BRANCH}/"
    raw = REPOSITORY.replace("https://github.com/", "https://raw.githubusercontent.com/") + f"/{BRANCH}/"
    here = posixpath.dirname(target) or "."

    def place(url: str) -> str | None:
        """The new address of a link, or None to leave it as it is."""
        url, _, anchor = url.partition("#")
        anchor = "#" + anchor if anchor else ""
        if url.startswith(prefix):
            path = url[len(prefix):]
        elif url.startswith(raw):                                   # an image of this repository, written in full so that
            path = url[len(raw):]                                   # it also shows on PyPI: use the copy in the site
            if path not in mapping:
                return None
        elif not url or re.match(r"[a-z][a-z0-9+.-]*:", url):
            return None                                             # an anchor of the same page, or another site
        elif source.startswith("docs/site/"):                       # written for the site: addresses are site addresses
            return None
        else:
            path = posixpath.normpath(posixpath.join(posixpath.dirname(source), url))
        if path in mapping:
            return posixpath.relpath(mapping[path], here) + anchor
        if path == "README.md":
            return posixpath.relpath("index.md", here)
        if (root / path).is_dir():
            return f"{REPOSITORY}/tree/{BRANCH}/{path}"
        return prefix + path + anchor                               # checked by `problems`

    def link(m: re.Match) -> str:
        new = place(m.group(2))
        return m.group(0) if new is None else m.group(1) + new + m.group(3)

    def attribute(m: re.Match) -> str:
        """An address inside HTML (<img src>, <a href>). MkDocs changes the addresses of Markdown links for the folder
        a page is served from (page a/b.md is served as a/b/), but it leaves HTML as it is: that step is done here."""
        new = place(m.group(2))
        if new is None:
            return m.group(0)
        if not re.match(r"[a-z][a-z0-9+.-]*:", new) and posixpath.basename(target) != "index.md":
            new = "../" + new
        return m.group(1) + new + m.group(3)

    parts = FENCE.split(quote_lists(site_math(text)))               # code blocks are left alone
    return "".join(p if i % 2 else re.sub(r'((?:src|href)=")([^"]+)(")', attribute, LINK.sub(link, p))
                   for i, p in enumerate(parts))


def site_math(text: str) -> str:
    """GitHub writes formulas as $`x`$ and as blocks fenced with ```math; the site (arithmatex) reads $x$ and $$ blocks."""
    text = re.sub(r"^```math\n(.*?)^```[ \t]*$", lambda m: "$$\n" + m.group(1) + "$$", text, flags=re.M | re.S)
    return re.sub(r"\$`([^`\n]+)`\$", lambda m: "$" + m.group(1) + "$", text)


def quote_lists(text: str) -> str:
    """Inside a quotation, a numbered list needs an empty quoted line before it, or the site joins it to the paragraph."""
    return re.sub(r"^(> (?!\d+\. )[^\n]+\n)(?=> 1\. )", lambda m: m.group(1) + ">\n", text, flags=re.M)


def signature(node: ast.AST) -> str:
    """`name(arguments) -> result` of a function, as written in the source."""
    returns = f" -> {ast.unparse(node.returns)}" if node.returns is not None else ""
    return f"{node.name}({ast.unparse(node.args)}){returns}"


def wrapped(sig: str, width: int = 110) -> str:
    """A long signature on several lines, one argument per line."""
    if len(sig) <= width:
        return sig
    name, _, rest = sig.partition("(")
    args, _, tail = rest.rpartition(")")
    parts, depth, current = [], 0, ""
    for ch in args:
        depth += ch in "([{"
        depth -= ch in ")]}"
        if ch == "," and depth == 0:
            parts.append(current.strip())
            current = ""
        else:
            current += ch
    parts.append(current.strip())
    return name + "(\n" + "".join(f"    {a},\n" for a in parts if a) + ")" + tail


def reference_page(module: str, root: Path = ROOT) -> str:
    """The page of one module: its docstring, then every public function and class with its signature and docstring.

    The docstrings are shown as they are written (fixed-width text): they hold formulas laid out with spaces.
    The source is read with `ast`, so the package and its dependencies are not needed.
    """
    tree = ast.parse((root / "src" / PACKAGE / (module.replace(".", "/") + ".py")).read_text())

    def text(node) -> str:
        doc = ast.get_docstring(node)
        return f"```text\n{doc}\n```\n" if doc else ""

    def public(nodes):
        return [n for n in nodes if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and not n.name.startswith("_")]

    beta = (f'!!! warning "Only in the beta"\n    This module is not in the stable version ({RELEASED}). It is in the pre-release: `pip install --pre {PACKAGE}`.\n\n'
            if module in BETA_ONLY else "")
    parts = [f"# `{PACKAGE}.{module}`\n\n{beta}{text(tree)}"]
    for node in public(tree.body):
        if isinstance(node, ast.FunctionDef):
            parts.append(f"## `{node.name}`\n\n```python\n{wrapped(signature(node))}\n```\n\n{text(node)}")
            continue
        bases = f"({', '.join(ast.unparse(b) for b in node.bases)})" if node.bases else ""
        parts.append(f"## `{node.name}`\n\n```python\nclass {node.name}{bases}\n```\n\n{text(node)}")
        fields = [ast.unparse(n) for n in node.body if isinstance(n, ast.AnnAssign) and not ast.unparse(n.target).startswith("_")]
        if fields:
            parts.append("Fields:\n\n```python\n" + "\n".join(fields) + "\n```\n")
        init = [n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"]
        for m in init + public(node.body):
            parts.append(f"### `{node.name}.{m.name}`\n\n```python\n{wrapped(signature(m))}\n```\n\n"
                         + text(m))
    return "\n".join(parts)


def section(text: str, title: str) -> str:
    """The body of the level-2 section `title` of a Markdown text."""
    m = re.search(rf"^## {re.escape(title)}\n(.*?)(?=^## |\Z)", text, re.M | re.S)
    if m is None:
        raise ValueError(f'no section "## {title}"')
    return m.group(1)


def limits_page(root: Path = ROOT) -> str:
    """The section "What it does not do" of README.md, as a page of its own."""
    return ("# Limits\n\nWhat the library does not do. The measured limits of each tool are in the validation page and in "
            "chapter 9 of the manual.\n" + section((root / "README.md").read_text(), "What it does not do"))


def gallery_page(style: str, mapping: dict[str, str], root: Path = ROOT) -> str:
    """The section "Gallery" of README.md, as a page, for one of the two themes."""
    body = section((root / "README.md").read_text(), "Gallery")
    other = [s for s in STYLES if s != style][0]
    target = "index.md" if other == STYLES[0] else f"{other}.md"
    if style != STYLES[0]:
        body = body.replace(f"docs/gallery/{STYLES[0]}/", f"docs/gallery/{style}/")
        body = body.replace(f"(`{STYLES[0]}`, shown here, and `{style}`)", f"(`{style}`, shown here, and `{STYLES[0]}`)")
    name = "index.md" if style == STYLES[0] else f"{style}.md"
    return (f"# Gallery ({style} theme)\n\nThe same figures in the other theme: [{other}]({target}). "
            f"What each figure does not show: [caveats](caveats.md).\n"
            + rewrite(body, "README.md", f"gallery/{name}", mapping, root))


def caveats_page(root: Path = ROOT) -> str:
    """The caveats of the gallery figures on one page (the two themes have the same caveats: the first theme is read)."""
    parts = ["# Caveats of the gallery figures\n\nEvery figure of the library is saved with a file of caveats. These are the "
             "files of the gallery figures, as written when the figures were made.\n"]
    for p in sorted((root / "docs" / "gallery" / STYLES[0]).glob("*_caveats.md")):
        text = p.read_text().strip()
        parts.append(re.sub(r"^(#+) ", lambda m: "#" + m.group(1) + " ", text, flags=re.M))    # one heading level down
    return "\n\n".join(parts) + "\n"


def reference_index(root: Path = ROOT) -> str:
    """The first page of the reference: the modules, with what is in the released version and what is only in the beta."""
    mods = modules(root)

    def table(names):
        rows = [f"| [`{PACKAGE}.{n}`]({n}.md) | {first_line(n, root)} |" for n in names]
        return "\n".join(["| module | what it holds |", "|---|---|"] + rows)

    return (f"# Reference\n\nEvery public function and class, by module, with its docstring. The names used most are also "
            f"available as `{PACKAGE}.<name>` (for example `ks.sobol`).\n\n## In the stable version ({RELEASED})\n\n"
            f"These modules exist in {RELEASED}. Some of their functions gained options in the beta: the "
            f"[changelog](../changelog.md) says which.\n\n{table([m for m in mods if m not in BETA_ONLY])}\n\n"
            f"## Only in the beta (pre-release)\n\nNot in `pip install {PACKAGE}`: they need `pip install --pre {PACKAGE}`. Several are experimental: their measured "
            f"limits are in the [changelog](../changelog.md).\n\n{table([m for m in mods if m in BETA_ONLY])}\n")


def collect(out: Path, root: Path = ROOT) -> dict[str, str]:
    """Write the site sources to `out` (emptied first). Returns site path -> repository path."""
    if out.exists():
        shutil.rmtree(out)
    mapping = sources(root)
    for src, dst in mapping.items():
        (out / dst).parent.mkdir(parents=True, exist_ok=True)
        if src.endswith(".md"):
            (out / dst).write_text(rewrite((root / src).read_text(), src, dst, mapping, root))
        else:
            shutil.copyfile(root / src, out / dst)
    made = {}

    def page(dst: str, text: str, src: str) -> None:
        (out / dst).parent.mkdir(parents=True, exist_ok=True)
        (out / dst).write_text(rewrite(text, src, dst, mapping, root))
        made[dst] = src

    page(LIMITS, limits_page(root), "README.md")
    (out / "gallery").mkdir(parents=True, exist_ok=True)
    for style, name in zip(STYLES, ("index.md", f"{STYLES[1]}.md")):
        (out / "gallery" / name).write_text(gallery_page(style, mapping, root))
        made[f"gallery/{name}"] = "README.md"
    (out / "gallery" / "caveats.md").write_text(caveats_page(root))
    made["gallery/caveats.md"] = "docs/gallery"
    (out / "reference").mkdir(parents=True, exist_ok=True)
    (out / "reference" / "index.md").write_text(reference_index(root))
    made["reference/index.md"] = f"src/{PACKAGE}"
    for m in modules(root):
        (out / "reference" / f"{m}.md").write_text(reference_page(m, root))
        made[f"reference/{m}.md"] = f"src/{PACKAGE}/{m.replace('.', '/')}.py"
    return {**{dst: src for src, dst in mapping.items()}, **made}


def navigation(config: Path) -> list[str]:
    """The pages named in the `nav` of mkdocs.yml (read as text: no YAML library needed)."""
    nav = re.search(r"^nav:\n(.*?)(?=^\S|\Z)", config.read_text(), re.M | re.S).group(1)
    return re.findall(r"([\w/.-]+\.md)\s*$", nav, re.M)


def problems(out: Path, config: Path, root: Path = ROOT) -> list[str]:
    """Broken links between the pages, links to repository files that do not exist, and pages missing from the navigation."""
    bad = []
    pages = sorted(p.relative_to(out).as_posix() for p in out.rglob("*.md"))
    prefix = re.compile(re.escape(REPOSITORY) + r"/(?:blob|tree)/" + BRANCH + r"/([^#]*)")
    for page in pages:
        text = "".join(p for i, p in enumerate(FENCE.split((out / page).read_text())) if not i % 2)
        # a Markdown link is relative to the folder of the file; an address written in HTML is used as it is by the
        # browser, so it is relative to the folder the page is served from (a/b.md is served as a/b/)
        folder = posixpath.dirname(page)
        served = folder if posixpath.basename(page) == "index.md" else page[:-3]
        links = [(m.group(2), folder) for m in LINK.finditer(text)]
        links += [(u, served) for u in re.findall(r'(?:src|href)="([^"]+)"', text)]
        for url, base in links:
            url = url.partition("#")[0]
            m = prefix.match(url)
            if m:
                if not (root / m.group(1)).exists():
                    bad.append(f"{page}: {url} is not in the repository")
            elif url and not re.match(r"[a-z][a-z0-9+.-]*:", url):
                if not (out / posixpath.normpath(posixpath.join(base, url))).is_file():
                    bad.append(f"{page}: {url} is not in the site")
    nav = navigation(config)
    bad += [f"mkdocs.yml: {p} does not exist" for p in nav if p not in pages]
    bad += [f"mkdocs.yml: {p} is not in the navigation" for p in pages if p not in nav]
    return bad


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--build", action="store_true", help="run `mkdocs build --strict` afterwards")
    parser.add_argument("--serve", action="store_true", help="run `mkdocs serve` afterwards (a local preview)")
    parser.add_argument("--address", default="127.0.0.1:8001", help="address of the local preview")
    args = parser.parse_args(argv)
    config = ROOT / "mkdocs.yml"
    out = ROOT / "build" / "site_src"
    pages = collect(out)
    bad = problems(out, config)
    print(f"{len(pages)} files in {out.relative_to(ROOT)}")
    for b in bad:
        print("PROBLEM", b)
    if bad:
        return 1
    if args.build or args.serve:
        action = ["serve", "-a", args.address] if args.serve else ["build", "--strict"]
        return subprocess.call([sys.executable, "-m", "mkdocs"] + action + ["-f", str(config)], cwd=ROOT,
                               env={**os.environ, "PYTHONPATH": str(ROOT / "src")})
    return 0


if __name__ == "__main__":
    sys.exit(main())
