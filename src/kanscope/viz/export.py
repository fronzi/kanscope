"""Append-only figure export with provenance, plotted data and caveats."""

from __future__ import annotations

import datetime as _dt
import json
import platform
import subprocess
from pathlib import Path

import matplotlib
import numpy as np

from .. import __version__
from .qa import FigureQAError, check_figure


def _git():
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout.strip())
        return sha + ("+dirty" if dirty else "")
    except Exception:
        return "unknown"


def provenance(extra: dict | None = None) -> dict:
    prov = {
        "kanscope": __version__,
        "git": _git(),
        "created_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "matplotlib": matplotlib.__version__,
        "numpy": np.__version__,
    }
    prov.update(extra or {})
    return prov


def _free_stem(stem: Path, suffixes) -> Path:
    """Never overwrite: return stem, stem_v2, stem_v3, ... whichever is free for all suffixes."""
    def taken(s):
        return any(s.with_name(s.name + sfx).exists() for sfx in suffixes)
    if not taken(stem):
        return stem
    k = 2
    while taken(stem.with_name(f"{stem.name}_v{k}")):
        k += 1
    return stem.with_name(f"{stem.name}_v{k}")


def _jsonable(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    return x


def save(fig, stem, *, data: dict | None = None, caveats: list[str] | None = None,
         meta: dict | None = None, title: str = "", formats=("pdf", "svg", "png"),
         dpi: int = 600, check: bool = True) -> dict:
    """Save ``fig`` without changing its physical size (no tight bbox).

    Writes <stem>.{pdf,svg,png}, <stem>.json (plotted data + provenance) and
    <stem>_caveats.md. Existing files are never overwritten: a _vN suffix is added.
    Raises FigureQAError if the automatic text checks fail (unless check=False).
    """
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    sfx = [f".{f}" for f in formats] + [".json", "_caveats.md"]
    stem = _free_stem(stem, sfx)
    if check:
        issues = check_figure(fig)
        if issues:
            raise FigureQAError("; ".join(issues))
    prov = provenance(meta)
    desc = json.dumps(prov, sort_keys=True)
    md = {
        "pdf": {"Title": title, "Subject": desc, "Creator": f"kanscope {__version__}"},
        "svg": {"Title": title, "Description": desc, "Creator": f"kanscope {__version__}"},
        "png": {"Title": title, "Description": desc, "Software": f"kanscope {__version__}"},
    }
    paths = {}
    for f in formats:
        p = stem.with_name(stem.name + f".{f}")
        fig.savefig(p, dpi=dpi, metadata=md.get(f))
        paths[f] = p
    pj = stem.with_name(stem.name + ".json")
    pj.write_text(json.dumps({"provenance": prov, "data": _jsonable(data or {})}, indent=1))
    paths["json"] = pj
    pc = stem.with_name(stem.name + "_caveats.md")
    lines = [f"# Caveats — {title or stem.name}", ""] + [f"- {c}" for c in (caveats or ["none stated"])]
    lines += ["", "## Provenance", ""] + [f"- {k}: {v}" for k, v in prov.items()]
    pc.write_text("\n".join(lines) + "\n")
    paths["caveats"] = pc
    return paths


def render(plot_fn, *args, stem, themes=("editorial", "modern"), plot_kwargs=None, meta=None, **save_kwargs):
    """Render the same figure in every theme, on equal footing, and save each one.

    Files go to <stem.parent>/<theme>/<stem.name>.*; the scientific content is identical,
    only the style differs. Returns {theme: paths}.
    """
    import matplotlib.pyplot as plt
    from .style import theme as _theme

    stem = Path(stem)
    out = {}
    for th in themes:
        with _theme(th):
            fig = plot_fn(*args, **(plot_kwargs or {}))
            try:
                out[th] = save(fig, stem.parent / th / stem.name, meta={**(meta or {}), "theme": th}, **save_kwargs)
            finally:
                plt.close(fig)
    return out
