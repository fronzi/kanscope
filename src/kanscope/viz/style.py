"""Themes, palette and physical figure sizes.

Colour semantics are fixed across the library and across themes:
data = grey, KAN model = blue, symbolic fit = vermillion, accent = bluish green.
Signed importances use blue (s > 0) and vermillion (s < 0, cancellation).
The categorical palette is Okabe-Ito (colour-blind safe).
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass

import matplotlib as mpl

OKABE_ITO = {
    "black": "#000000", "orange": "#E69F00", "skyblue": "#56B4E9", "green": "#009E73",
    "yellow": "#F0E442", "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7",
}

COLORS = {
    "ink": "#1B1B1B",
    "muted": "#6E6E6E",
    "faint": "#C4C4C4",
    "data": "#9E9E9E",
    "model": OKABE_ITO["blue"],
    "symbolic": OKABE_ITO["vermillion"],
    "accent": OKABE_ITO["green"],
    "positive": OKABE_ITO["blue"],
    "negative": OKABE_ITO["vermillion"],
    "extrapolation": "#F0F0F0",
}

WIDTHS_MM = {"single": 86.0, "onehalf": 120.0, "double": 178.0}


def width_in(width: str | float) -> float:
    """Journal width ('single', 'onehalf', 'double') or millimetres -> inches."""
    mm = WIDTHS_MM[width] if isinstance(width, str) else float(width)
    return mm / 25.4


def mm_to_in(mm: float) -> float:
    return mm / 25.4


_COMMON = {
    "figure.dpi": 150,
    "savefig.dpi": 600,
    "figure.constrained_layout.use": True,
    "figure.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "axes.unicode_minus": True,
    "axes.labelcolor": COLORS["ink"],
    "text.color": COLORS["ink"],
    "legend.frameon": False,
    "legend.handlelength": 1.6,
    "lines.solid_capstyle": "round",
    "axes.prop_cycle": mpl.cycler(color=[OKABE_ITO[k] for k in
                                         ("blue", "vermillion", "green", "orange", "purple", "skyblue", "yellow", "black")]),
}

_EDITORIAL = {
    **_COMMON,
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "STIX Two Text", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.0,
    "axes.labelsize": 8.0,
    "axes.titlesize": 7.5,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 7.0,
    "axes.linewidth": 0.6,
    "axes.edgecolor": COLORS["ink"],
    "axes.grid": False,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "xtick.minor.size": 1.6,
    "ytick.minor.size": 1.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.width": 0.45,
    "ytick.minor.width": 0.45,
    "lines.linewidth": 1.1,
}

_SANS = ["Helvetica Neue", "Helvetica", "Avenir Next", "Arial", "DejaVu Sans"]

_MODERN = {
    **_COMMON,
    "font.family": "sans-serif",
    "font.sans-serif": _SANS,
    "mathtext.fontset": "stixsans",   # italic sans maths (macOS .ttc italics are not indexed)
    "font.size": 7.5,
    "axes.labelsize": 7.5,
    "axes.titlesize": 7.0,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "legend.fontsize": 6.5,
    "axes.linewidth": 0.5,
    "axes.edgecolor": "#5A5A5A",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "#E8E8E8",
    "grid.linewidth": 0.5,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.color": "#5A5A5A",
    "ytick.color": "#5A5A5A",
    "xtick.labelcolor": COLORS["muted"],
    "ytick.labelcolor": COLORS["muted"],
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "lines.linewidth": 1.3,
}


@dataclass(frozen=True)
class Theme:
    name: str
    rc: dict
    panel_label: str          # format string for panel letters
    title_weight: str
    box_style: str            # FancyBboxPatch boxstyle for activation boxes
    box_face: str
    box_edge: str
    box_edge_width: float
    node_face: str
    node_edge: str


THEMES = {
    "editorial": Theme("editorial", _EDITORIAL, "({})", "normal",
                       "square,pad=0", "white", COLORS["ink"], 0.5, "white", COLORS["ink"]),
    "modern": Theme("modern", _MODERN, "{}", "bold",
                    "round,pad=0,rounding_size=0.02", "#F3F5F8", "none", 0.0, COLORS["ink"], COLORS["ink"]),
}

_current = "editorial"


def get_theme(name: str | None = None) -> Theme:
    return THEMES[name or _current]


def use(name: str) -> None:
    """Set the global theme."""
    global _current
    _current = name
    mpl.rcParams.update(THEMES[name].rc)


@contextlib.contextmanager
def theme(name: str):
    """Temporarily switch theme (rcParams and library defaults)."""
    global _current
    prev = _current
    _current = name
    try:
        with mpl.rc_context(THEMES[name].rc):
            yield THEMES[name]
    finally:
        _current = prev
