"""Automatic figure checks: overlapping text and text outside the canvas."""

from __future__ import annotations

from matplotlib.text import Text


class FigureQAError(RuntimeError):
    pass


def _drawn_ticklabels(axis):
    lo, hi = sorted(axis.get_view_interval())
    eps = 1e-9 * max(1.0, abs(hi - lo))
    out = []
    for loc, lab in zip(axis.get_majorticklocs(), axis.get_majorticklabels()):
        if lo - eps <= loc <= hi + eps and lab.get_visible() and lab.get_text().strip():
            out.append(lab)
    return out


def _texts(fig):
    tick_ids, drawn = set(), []
    for ax in fig.get_axes():
        for axis in (ax.xaxis, ax.yaxis):
            for t in axis.get_majorticklabels() + axis.get_minorticklabels():
                tick_ids.add(id(t))
            if ax.get_visible() and ax.axison and axis.get_visible():
                drawn += _drawn_ticklabels(axis)
    others = [t for t in fig.findobj(Text)
              if id(t) not in tick_ids and t.get_visible() and t.get_text().strip()
              and (t.axes is None or t.axes.get_visible())]
    return drawn + others


def check_figure(fig, tol_px: float = 0.75):
    """Return a list of human-readable problems; empty list means the figure passed."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    texts = _texts(fig)
    boxes = [t.get_window_extent(renderer) for t in texts]
    fb = fig.bbox
    issues = []
    for t, b in zip(texts, boxes):
        if b.x0 < fb.x0 - 1 or b.y0 < fb.y0 - 1 or b.x1 > fb.x1 + 1 or b.y1 > fb.y1 + 1:
            issues.append(f"text outside canvas: {t.get_text()!r}")
    for a in range(len(texts)):
        for c in range(a + 1, len(texts)):
            ba, bc = boxes[a], boxes[c]
            w = min(ba.x1, bc.x1) - max(ba.x0, bc.x0)
            h = min(ba.y1, bc.y1) - max(ba.y0, bc.y0)
            if w > tol_px and h > tol_px:
                issues.append(f"overlap: {texts[a].get_text()!r} / {texts[c].get_text()!r}")
    return issues
