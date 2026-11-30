"""Build PDF versions of the main documents into docs/pdf/ (pandoc + xelatex, STIX Two fonts).

  python tools/build_pdfs.py
"""
import subprocess
import tempfile
from pathlib import Path

from md_math import to_pandoc

ROOT = Path(__file__).resolve().parents[1]
ENGINE = next((p for p in ("/Library/TeX/texbin/xelatex",) if Path(p).exists()), "xelatex")
DOCS = {"README.md": "kanscope_README.pdf", "docs/validation.md": "validation.pdf",
        "docs/related-work.md": "related-work.pdf",
        "docs/theory/gauge-identifiability.md": "theory_gauge-identifiability.pdf"}

if __name__ == "__main__":
    out = ROOT / "docs" / "pdf"
    out.mkdir(parents=True, exist_ok=True)
    for src, name in DOCS.items():
        text = to_pandoc((ROOT / src).read_text(encoding="utf-8"))
        with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False, encoding="utf-8") as f:
            f.write(text)
        cmd = ["pandoc", f.name, "-o", str(out / name), f"--pdf-engine={ENGINE}", "-f", "gfm+tex_math_dollars", "-H", str(Path(__file__).with_name("pdf_header.tex")),
               "-V", "mainfont=STIX Two Text", "-V", "mathfont=STIX Two Math", "-V", "monofont=Menlo",
               "-V", "fontsize=10pt", "-V", "geometry:margin=22mm", "-V", "colorlinks=true",
               "-V", "monofontoptions=Scale=0.8"]
        r = subprocess.run(cmd, capture_output=True, text=True)
        print(name, "OK" if r.returncode == 0 else "FAILED\n" + r.stderr[-1500:])
