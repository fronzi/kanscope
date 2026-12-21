"""Publication-quality figures for KAN models.

Two themes, on equal footing, render the same scientific content: ``"editorial"``
(classic journal) and ``"modern"`` (contemporary). ``render`` always produces both;
``use``/``theme`` only select the style for interactive work. Every figure is saved with ``save``: vector PDF and
SVG, 600 dpi PNG, the plotted data as JSON, a caveats file and provenance metadata.
"""

from .style import COLORS, OKABE_ITO, THEMES, Theme, get_theme, theme, use, width_in
from .qa import FigureQAError, check_figure
from .export import render, save
from .plots import LayerEdges, plot_basins, plot_edge_forms, plot_edges, plot_network, plot_sobol
from .model import layer_edges
from .prune_plots import parameters_markdown, plot_prune_costs, plot_prune_path, render_prune

__all__ = [
    "COLORS", "OKABE_ITO", "THEMES", "Theme", "get_theme", "theme", "use", "width_in",
    "FigureQAError", "check_figure", "render", "save", "LayerEdges", "layer_edges", "plot_basins", "plot_edge_forms", "plot_edges", "plot_network", "plot_sobol", "plot_prune_path", "plot_prune_costs", "render_prune", "parameters_markdown",
]
