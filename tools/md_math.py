"""Convert LaTeX math in Markdown between the pandoc form ($x$, $$x$$) and the form that GitHub renders
reliably ($`x`$ and ```math blocks). GitHub's Markdown parser otherwise consumes _, \\, and \\{ inside formulas.

  python tools/md_math.py to-github FILE.md      # in place
  python tools/md_math.py to-pandoc FILE.md OUT  # for PDF builds
"""
import re
import sys

FENCE = re.compile(r"(```.*?```)", re.S)


def _table_safe(line, m):
    """Inside a table row a literal | ends the cell, even in code: use \\vert / \\Vert."""
    if line.lstrip().startswith("|"):
        m = m.replace(r"\|", r"\Vert ").replace("|", r"\vert ")
    return _angle(m)


def _angle(m):
    """GitHub HTML-escapes < and > inside formulas; \\lt and \\gt are unambiguous for MathJax."""
    return m.replace("<", r"\lt ").replace(">", r"\gt ")


def to_github(text):
    out = []
    for part in FENCE.split(text):
        if part.startswith("```"):
            out.append(part)
            continue
        part = re.sub(r"\$\$(.+?)\$\$", lambda m: "\n```math\n" + _angle(m.group(1).strip()) + "\n```\n", part, flags=re.S)
        lines = []
        for line in part.split("\n"):
            lines.append(re.sub(r"(?<![\\`$])\$(?!`)([^$\n]+?)(?<![\\`])\$(?!\$)",
                                lambda m, line=line: "$`" + _table_safe(line, m.group(1)) + "`$", line))
        out.append("\n".join(lines))
    return "".join(out)


def to_pandoc(text):
    text = re.sub(r"\n```math\n(.+?)\n```\n", lambda m: "\n$$" + m.group(1) + "$$\n", text, flags=re.S)
    back = lambda t: t.replace(r"\lt ", "<").replace(r"\gt ", ">")
    text = re.sub(r"\$\$(.+?)\$\$", lambda m: "$$" + back(m.group(1)) + "$$", text, flags=re.S)
    return re.sub(r"\$`(.+?)`\$", lambda m: "$" + back(m.group(1)) + "$", text)


if __name__ == "__main__":
    mode, path = sys.argv[1], sys.argv[2]
    src = open(path, encoding="utf-8").read()
    if mode == "to-github":
        open(path, "w", encoding="utf-8").write(to_github(src))
    else:
        open(sys.argv[3], "w", encoding="utf-8").write(to_pandoc(src))
