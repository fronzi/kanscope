"""KAN-specific figures: edge-function grids and network diagrams."""

from __future__ import annotations

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, PathPatch, Patch
from matplotlib.path import Path as MPath

from .style import COLORS, get_theme, mm_to_in, width_in


@dataclass
class LayerEdges:
    """Everything needed to draw one KAN layer; independent of the model class.

    grid  : (G, d_in)        evaluation points for each input variable
    phi   : (G, d_out, d_in) phi_{j,i}(grid[:, i])
    data  : (N, d_in)        inputs actually seen by the layer (training data)
    share : (d_out, d_in)    gauge-invariant variance share s_{j,i}
    """
    in_names: list
    out_names: list
    grid: np.ndarray
    phi: np.ndarray
    data: np.ndarray
    share: np.ndarray
    label: str = ""
    present: np.ndarray | None = None      # (d_out, d_in) bool; False = edge removed by pruning (None: all present)

    def has(self, j, i) -> bool:
        return True if self.present is None else bool(self.present[j, i])

    @property
    def d_in(self):
        return self.grid.shape[1]

    @property
    def d_out(self):
        return self.phi.shape[1]


def _fmt_share(s, eps=0.005):
    return r"$s\approx 0$" if abs(s) < eps else f"$s={s:+.2f}$"


def _support(x):
    return float(np.min(x)), float(np.max(x))


def plot_edges(layers, *, theme=None, width="double", panel_h_mm=25.0, negligible=0.02, bins=36):
    """Small multiples of every edge function phi_{j,i}, one block per layer.

    Rows share the y axis (same target node), so amplitudes are comparable along a row.
    Shaded regions are outside the data support (extrapolation, dashed curve).
    The grey histogram at the bottom of each panel is the data density of the input.
    Panel header: source -> target and the variance share s_{j,i}.
    """
    th = get_theme(theme)
    ncols = max(L.d_in for L in layers)
    rows = [L.d_out for L in layers]
    height = mm_to_in(sum(r * panel_h_mm + 9.0 for r in rows) + 8.0)
    fig = plt.figure(figsize=(width_in(width), height))
    subfigs = fig.subfigures(len(layers), 1, height_ratios=[r * panel_h_mm + 9.0 for r in rows], squeeze=False)[:, 0]
    letters = "abcdefghijklmnopqrstuvwxyz"
    for b, (L, sf) in enumerate(zip(layers, subfigs)):
        axs = sf.subplots(L.d_out, ncols, squeeze=False, sharey="row", sharex="col")
        hdr = th.panel_label.format(letters[b])
        sf.suptitle(f"{hdr}  {L.label}", x=0.0, ha="left", fontsize=plt.rcParams["axes.labelsize"],
                    fontweight=th.title_weight)
        for j in range(L.d_out):
            vals = L.phi[:, j, :]
            lo_y, hi_y = float(vals.min()), float(vals.max())
            span = max(hi_y - lo_y, 1e-12)
            ylim = (lo_y - 0.30 * span, hi_y + 0.10 * span)
            strip = 0.16 * (ylim[1] - ylim[0])
            for i in range(ncols):
                ax = axs[j, i]
                if i >= L.d_in:
                    ax.set_visible(False)
                    continue
                x, y = L.grid[:, i], L.phi[:, j, i]
                s = float(L.share[j, i])
                lo, hi = _support(L.data[:, i])
                if not L.has(j, i):                             # removed by pruning: an empty panel that says so
                    ax.set_xlim(x[0], x[-1])
                    ax.set_ylim(*ylim)
                    ax.text(0.5, 0.5, "removed", transform=ax.transAxes, ha="center", va="center", color=COLORS["muted"])
                    ax.set_title(f"{L.in_names[i]}$\\,\\rightarrow\\,${L.out_names[j]}", loc="left", pad=2.5,
                                 color=COLORS["muted"])
                    continue
                inside = (x >= lo) & (x <= hi)
                weak = abs(s) < negligible
                c = COLORS["faint"] if weak else COLORS["model"]
                ax.axvspan(x[0], lo, color=COLORS["extrapolation"], lw=0, zorder=0)
                ax.axvspan(hi, x[-1], color=COLORS["extrapolation"], lw=0, zorder=0)
                counts, edges = np.histogram(L.data[:, i], bins=bins, range=(lo, hi))
                h = counts / max(counts.max(), 1) * strip
                ax.fill_between(np.repeat(edges, 2)[1:-1], ylim[0], ylim[0] + np.repeat(h, 2),
                                color=COLORS["data"], alpha=0.35, lw=0, zorder=1)
                ax.plot(np.where(inside, x, np.nan), np.where(inside, y, np.nan), color=c, zorder=3)
                ax.plot(np.where(~inside, x, np.nan), np.where(~inside, y, np.nan), color=c,
                        ls=(0, (2.2, 1.6)), lw=0.8 * plt.rcParams["lines.linewidth"], zorder=3)
                ax.set_xlim(x[0], x[-1])
                ax.set_ylim(*ylim)
                ax.set_title(f"{L.in_names[i]}$\\,\\rightarrow\\,${L.out_names[j]}", loc="left", pad=2.5)
                ax.set_title(_fmt_share(s), loc="right", pad=2.5,
                             color=COLORS["muted"] if weak else COLORS["ink"])
                if j == L.d_out - 1:
                    ax.set_xlabel(L.in_names[i])
                if i == 0:
                    ax.set_ylabel(r"$\phi$")
                ax.locator_params(axis="x", nbins=4)
                ax.locator_params(axis="y", nbins=4)
    handles = [Line2D([], [], color=COLORS["model"], label="edge function (data support)"),
               Line2D([], [], color=COLORS["model"], ls=(0, (2.2, 1.6)), lw=0.9, label="extrapolation"),
               Patch(color=COLORS["data"], alpha=0.35, lw=0, label="input density"),
               Line2D([], [], color=COLORS["faint"], label=f"$|s|<{negligible}$")]
    fig.legend(handles=handles, loc="outside lower center", ncol=4)
    return fig


def _bezier(p0, p1):
    dx = 0.45 * (p1[0] - p0[0])
    verts = [p0, (p0[0] + dx, p0[1]), (p1[0] - dx, p1[1]), p1]
    return MPath(verts, [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4])


def plot_network(layers, *, theme=None, width="double", height_mm=80.0, negligible=0.02,
                 layer_names=None):
    """KAN diagram: nodes, one activation box per edge with its learned phi, connections
    whose width and opacity scale with |s_{j,i}| and whose colour gives the sign of s.

    Box curves are drawn over the data support only and on a common vertical scale
    within each layer, so their amplitudes are comparable across boxes of a layer.
    Edges with |s| < negligible are grey: their sign is not meaningful."""
    th = get_theme(theme)
    fig, ax = plt.subplots(figsize=(width_in(width), mm_to_in(height_mm)))
    ax.set_axis_off()
    n_nodes = [layers[0].d_in] + [L.d_out for L in layers]
    H = 1.0
    xs = np.arange(len(n_nodes), dtype=float)
    smax = max(float(np.abs(L.share).max()) for L in layers) or 1.0

    def node_y(n):
        if n == 1:
            return np.array([0.0])
        gap = min(H / (n - 1), 0.32)
        return (np.arange(n) - (n - 1) / 2) * gap * -1

    ys = [node_y(n) for n in n_nodes]
    nb_max = max(L.d_in * L.d_out for L in layers)
    bh = min(0.8 * (H / max(nb_max - 1, 1)), 0.17)
    bw = 0.15
    for l, L in enumerate(layers):
        in_support = [(L.grid[:, i] >= L.data[:, i].min()) & (L.grid[:, i] <= L.data[:, i].max())
                      for i in range(L.d_in)]
        amp_max = max(float(np.ptp(L.phi[in_support[i], j, i]))
                      for j in range(L.d_out) for i in range(L.d_in)) or 1.0
        nb = L.d_in * L.d_out
        xb = xs[l] + 0.5
        yb = np.linspace(H / 2, -H / 2, nb) if nb > 1 else np.array([0.0])
        for k in range(nb):
            j, i = divmod(k, L.d_in)
            if not L.has(j, i):                                 # removed by pruning: nothing is drawn
                continue
            s = float(L.share[j, i])
            a = abs(s) / smax
            weak = abs(s) < negligible
            col = COLORS["faint"] if weak else (COLORS["positive"] if s >= 0 else COLORS["negative"])
            lw = 0.25 + 2.4 * a
            alpha = 0.6 if weak else 0.18 + 0.82 * a
            for p0, p1 in (((xs[l], ys[l][i]), (xb - bw / 2, yb[k])),
                           ((xb + bw / 2, yb[k]), (xs[l + 1], ys[l + 1][j]))):
                ax.add_patch(PathPatch(_bezier(p0, p1), fc="none", ec=col, lw=lw, alpha=alpha,
                                       capstyle="round", zorder=1))
            ax.add_patch(FancyBboxPatch((xb - bw / 2, yb[k] - bh / 2), bw, bh, boxstyle=th.box_style,
                                        fc=th.box_face, ec=th.box_edge, lw=th.box_edge_width,
                                        alpha=1.0 if not weak else 0.6, zorder=2))
            lo, hi = _support(L.data[:, i])
            m = in_support[i]
            gx, gy = L.grid[m, i], L.phi[m, j, i]
            # common vertical scale within a layer: amplitudes are comparable across boxes
            yy = (gy - 0.5 * (gy.max() + gy.min())) / amp_max
            px = xb - 0.42 * bw + 0.84 * bw * (gx - lo) / max(hi - lo, 1e-12)
            py = yb[k] + 0.70 * bh * yy
            ax.plot(px, py, color=COLORS["faint"] if weak else COLORS["model"],
                    lw=0.9 * plt.rcParams["lines.linewidth"], zorder=3, solid_capstyle="round")
        ax.text(xb, H / 2 + 0.11, f"$\\phi^{{({l + 1})}}_{{ji}}$", ha="center", va="bottom",
                color=COLORS["muted"], fontsize=plt.rcParams["xtick.labelsize"])
    names = [layers[0].in_names] + [L.out_names for L in layers]
    for l, (x, y) in enumerate(zip(xs, ys)):
        ax.scatter(np.full_like(y, x), y, s=34, fc=th.node_face, ec=th.node_edge, lw=0.8, zorder=4)
        for k, yy in enumerate(y):
            if l == 0:
                ax.text(x - 0.05, yy, names[l][k], ha="right", va="center")
            elif l == len(xs) - 1:
                ax.text(x + 0.05, yy, names[l][k], ha="left", va="center")
            else:
                ax.text(x, yy + 0.055, names[l][k], ha="center", va="bottom",
                        fontsize=plt.rcParams["xtick.labelsize"])
    if layer_names:
        for x, nm in zip(xs, layer_names):
            ax.text(x, -H / 2 - 0.10, nm, ha="center", va="top", color=COLORS["muted"],
                    fontsize=plt.rcParams["xtick.labelsize"])
    ax.set_xlim(xs[0] - 0.35, xs[-1] + 0.35)
    ax.set_ylim(-H / 2 - 0.20, H / 2 + 0.20)
    handles = [Line2D([], [], color=COLORS["positive"], lw=2.4, label="$s_{ji}>0$"),
               Line2D([], [], color=COLORS["negative"], lw=2.4, label="$s_{ji}<0$ (cancellation)"),
               Line2D([], [], color=COLORS["positive"], lw=0.4, alpha=0.3, label="width, opacity $\\propto |s_{ji}|$"),
               Line2D([], [], color=COLORS["faint"], lw=1.0, label=f"$|s_{{ji}}|<{negligible}$")]
    fig.legend(handles=handles, loc="outside lower center", ncol=4)
    return fig


# ------------------------------------------------------------------------------------------------
# Solution basins of a seed ensemble (kanscope.basins)
# ------------------------------------------------------------------------------------------------

_BASIN_COLORS = ["#E69F00", "#56B4E9", "#009E73", "#CC79A7", "#000000"]   # Okabe-Ito without blue/vermillion
# (fixed meanings elsewhere: model, symbolic) and without yellow (too little contrast on white).
# Only reproduced basins (>= 2 models) get a colour; single-model basins are grey.


def _basin_colors(report):
    cols, k = [], 0
    for b in report.basins:
        if b.size >= 2 and k < len(_BASIN_COLORS):
            cols.append(_BASIN_COLORS[k])
            k += 1
        else:
            cols.append(COLORS["data"])
    return cols


def plot_basins(report, *, input_names=None, output=0, theme=None, width="double", height_mm=62.0,
                title=None):
    """Three panels: (a) pairwise explanation distance d, models ordered by basin; (b) input importance per
    basin (mean, and within-basin std as whiskers); (c) test RMSE of every model, grouped by basin
    (omitted when the report has no test errors). Basin letters are A, B, ... in decreasing size."""
    th = get_theme(theme)
    col = _basin_colors(report)
    has_err = report.errors is not None
    fig = plt.figure(figsize=(width_in(width), mm_to_in(height_mm)))
    ratios = [1.15, 0.05, 1.25] + ([0.8] if has_err else [])
    gs = fig.add_gridspec(1, len(ratios), width_ratios=ratios)
    o = report.order
    n = len(o)
    D = report.distance[np.ix_(o, o)]
    lab = report.labels[o]

    ax = fig.add_subplot(gs[0])
    im = ax.imshow(D, cmap="cividis", vmin=0, vmax=max(float(D.max()), 1e-12), interpolation="nearest")
    edges = [i + 0.5 for i in range(n - 1) if lab[i] != lab[i + 1]]
    for e in edges:
        ax.axhline(e, color="white", lw=0.8)
        ax.axvline(e, color="white", lw=0.8)
    names = [str(report.names[i]) for i in o]
    ax.set_xticks(range(n), names)
    ax.set_yticks(range(n), names)
    ax.tick_params(length=0, which="both")
    ax.minorticks_off()
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    starts = [0] + [int(e + 0.5) for e in edges] + [n]
    for k in range(len(starts) - 1):
        mid = 0.5 * (starts[k] + starts[k + 1] - 1)
        ax.annotate(chr(65 + int(lab[starts[k]])), (mid, 1.0), xycoords=("data", "axes fraction"),
                    xytext=(0, 1.5), textcoords="offset points", ha="center", va="bottom",
                    color=col[int(lab[starts[k]])], fontweight="bold", annotation_clip=False)
    ax.set_xlabel("model")
    ax.set_ylabel("model")
    ax.set_title(th.panel_label.format("a") + "  pairwise distance $d$", loc="left",
                 fontweight=th.title_weight, pad=14)
    cax = fig.add_subplot(gs[1])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label(r"$d = 1-$ matched $|\mathrm{corr}|$")
    cb.outline.set_visible(False)

    bx = fig.add_subplot(gs[2])
    nb = report.n_basins
    n_in = report.basins[0].importance_mean.shape[1]
    inames = input_names or [f"$x_{{{i + 1}}}$" for i in range(n_in)]
    w = 0.8 / max(nb, 1)
    single_done = False
    for k, b in enumerate(report.basins):
        xs = np.arange(n_in) - 0.4 + w * (k + 0.5)
        m, s_ = b.importance_mean[output], b.importance_std[output]
        if b.size >= 2:
            label = f"{chr(65 + k)} ({b.size})"
        else:
            n1 = sum(bb.size == 1 for bb in report.basins)
            label = None if single_done else f"single models ({n1})"
            single_done = True
        bx.errorbar(xs, m, yerr=s_ if b.size > 1 else None, fmt="o", ms=3.2, mfc=col[k], mec=col[k],
                    ecolor=col[k], elinewidth=0.8, capsize=1.5, label=label, zorder=3 if b.size > 1 else 2)
    bx.set_xticks(range(n_in), inames)
    bx.minorticks_off()
    bx.set_xlim(-0.6, n_in - 0.4)
    bx.set_ylim(bottom=min(0.0, bx.get_ylim()[0]))
    bx.set_ylabel("input importance (path product of $|s|$)")
    bx.set_title(th.panel_label.format("b") + "  explanation per basin", loc="left",
                 fontweight=th.title_weight, pad=14)
    bx.legend(title="basin (models)", title_fontsize="small", loc="upper right", handletextpad=0.2)

    if has_err:
        cx = fig.add_subplot(gs[3])
        for k, b in enumerate(report.basins):
            jitter = (np.arange(b.size) - (b.size - 1) / 2) * 0.06
            cx.scatter(k + jitter, b.errors, s=12, facecolor="none", edgecolor=col[k], lw=0.8, zorder=3)
        cx.set_xticks(range(nb), [chr(65 + k) for k in range(nb)])
        cx.minorticks_off()
        cx.set_xlim(-0.6, nb - 0.4)
        cx.set_xlabel("basin")
        cx.set_ylabel("test RMSE (units of $f$)")
        cx.set_title(th.panel_label.format("c") + "  fit quality", loc="left", fontweight=th.title_weight,
                     pad=14)
    if title:
        fig.suptitle(title)
    return fig


# ------------------------------------------------------------------------------------------------
# Sobol indices (kanscope.sobol)
# ------------------------------------------------------------------------------------------------

def plot_sobol(report, *, input_names=None, output=0, reference=None, theme=None, width="onehalf",
               height_mm=55.0):
    """(a) first-order (filled) and total (open) Sobol index per input, joined by a bar whose length is the
    interaction share of that input; (b) second-order interaction indices S_ij (when available).
    reference: optional dict {'first': array, 'total': array, 'label': str} drawn as grey diamonds
    (e.g. indices of a known target). Exact results are drawn as points; MC estimates get 95% whiskers."""
    th = get_theme(theme)
    n = report.first.shape[1]
    names = input_names or [f"$x_{{{i + 1}}}$" for i in range(n)]
    has2 = report.second is not None and n > 1
    fig = plt.figure(figsize=(width_in(width), mm_to_in(height_mm)))
    gs = fig.add_gridspec(1, 3 if has2 else 1, width_ratios=[1.3, 1.0, 0.06] if has2 else [1])
    ax = fig.add_subplot(gs[0])
    y = np.arange(n)[::-1]
    S1, ST = report.first[output], report.total[output]
    c = COLORS["model"]
    ax.hlines(y, S1, ST, color=c, lw=2.2, alpha=0.35, zorder=2)
    if report.ci is not None:
        lo1, hi1 = report.ci["first"][0][output], report.ci["first"][1][output]
        loT, hiT = report.ci["total"][0][output], report.ci["total"][1][output]
        ax.errorbar(S1, y, xerr=[S1 - lo1, hi1 - S1], fmt="none", ecolor=c, elinewidth=0.7, capsize=1.5)
        ax.errorbar(ST, y, xerr=[ST - loT, hiT - ST], fmt="none", ecolor=c, elinewidth=0.7, capsize=1.5)
    ax.scatter(S1, y, s=22, color=c, zorder=3, label="first order $S_i$")
    ax.scatter(ST, y, s=22, facecolor="white", edgecolor=c, lw=1.0, zorder=3, label=r"total $S_{T_i}$")
    if reference is not None:
        ax.scatter(reference["first"], y + 0.22, marker="D", s=10, color=COLORS["muted"], zorder=3,
                   label=reference.get("label", "reference"))
        ax.scatter(reference["total"], y + 0.22, marker="D", s=10, facecolor="white",
                   edgecolor=COLORS["muted"], lw=0.8, zorder=3)
    ax.set_yticks(y, names)
    ax.minorticks_off()
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlabel("Sobol index")
    tag = "exact" if report.exact else "estimate"
    ax.set_title(th.panel_label.format("a") + f"  main and total effects ({tag})", loc="left",
                 fontweight=th.title_weight)
    ax.legend(loc="lower right", handletextpad=0.3)
    if has2:
        bx = fig.add_subplot(gs[1])
        S2 = np.array(report.second[output], dtype=float)[:-1, 1:]      # rows x_1..x_{n-1}, cols x_2..x_n
        mask = np.tril(np.ones_like(S2, dtype=bool), -1)                # keep i < j only
        S2m = np.ma.array(S2, mask=mask)
        vmax = max(float(np.abs(S2[~mask]).max()) if (~mask).any() else 0.0, 1e-12)
        im = bx.imshow(S2m, cmap="Blues", vmin=0, vmax=vmax, interpolation="nearest")
        for i in range(n - 1):
            for j in range(i, n - 1):
                v = S2[i, j]
                bx.text(j, i, f"{v:.3f}" if abs(v) >= 5e-4 else "0", ha="center", va="center",
                        color="white" if v > 0.6 * vmax else COLORS["ink"], fontsize="small")
                # outline every shown cell: cells near zero are almost white and would not stand out from the page
                bx.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor=COLORS["faint"],
                                           linewidth=0.6, zorder=3, clip_on=False))
        bx.set_xticks(range(n - 1), names[1:])
        bx.set_yticks(range(n - 1), names[:-1])
        bx.tick_params(length=0, which="both")
        bx.minorticks_off()
        bx.grid(False)
        for sp in bx.spines.values():
            sp.set_visible(False)
        bx.set_title(th.panel_label.format("b") + r"  interactions $S_{ij}$", loc="left",
                     fontweight=th.title_weight)
        cax = fig.add_subplot(gs[2])
        cb = fig.colorbar(im, cax=cax)
        cb.outline.set_visible(False)
    return fig


# ------------------------------------------------------------------------------------------------
# Symbolic-form posterior of one edge (kanscope.symbolic)
# ------------------------------------------------------------------------------------------------

_FORM_COLORS = ["#D55E00", "#CC79A7", "#E69F00"]   # symbolic = vermillion first (library convention)


def plot_edge_forms(lp, ef, *, top: int = 3, x_label=None, y_label=None, theme=None, width="onehalf",
                    height_mm=55.0, n_show: int = 6):
    """(a) canonical edge: Laplace posterior mean and 95% band (blue), training-input density (grey rug), and the
    `top` most probable symbolic forms (each shifted by its best constant); (b) posterior over forms (top n_show)."""
    from ..symbolic import FORMS
    th = get_theme(theme)
    l, j, i = ef.edge
    x = lp.edge_inputs(l)[:, i].detach().cpu().numpy()
    lo, hi = float(x.min()), float(x.max())
    xs = np.linspace(lo, hi, 300)
    mean, sd = lp.edge(l, j, i, xs)
    mean_d, _ = lp.edge(l, j, i, x)
    fig = plt.figure(figsize=(width_in(width), mm_to_in(height_mm)))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.5, 1.0])
    ax = fig.add_subplot(gs[0])
    ax.fill_between(xs, mean - 2 * sd, mean + 2 * sd, color=COLORS["model"], alpha=0.18, lw=0, zorder=1)
    ax.plot(xs, mean, color=COLORS["model"], lw=1.6, label="KAN edge (Laplace 95%)", zorder=2)
    us, ud = (xs - ef.u_mean) / ef.u_sd, (x - ef.u_mean) / ef.u_sd
    umin = float(ud.min())
    for k, (name, p) in enumerate(ef.ranked()[:top]):
        if name in ("zero", "unknown") or not np.all(np.isfinite(ef.theta[name][0])):
            continue
        _, g, _, _ = FORMS[name]
        t = ef.theta[name][0]
        off = float(np.mean(mean_d - t[0] * g(ud, t[1:], umin)))
        ax.plot(xs, t[0] * g(us, t[1:], umin) + off, color=_FORM_COLORS[k % 3], lw=1.0, ls=(0, (4, 2)),
                label=f"{name} (P = {p:.2f})", zorder=3)
    ylo, yhi = ax.get_ylim()
    ax.plot(x[:400], np.full(min(len(x), 400), ylo + 0.02 * (yhi - ylo)), "|", color=COLORS["data"], ms=3,
            alpha=0.4, zorder=0)
    ax.set_xlabel(x_label or f"edge input (layer {l}, input {i})")
    ax.set_ylabel(y_label or r"$\varphi(x)$ (canonical gauge)")
    ax.legend(loc="best")
    ax.set_title(th.panel_label.format("a") + "  edge and candidate forms", loc="left", fontweight=th.title_weight)
    bx = fig.add_subplot(gs[1])
    ranked = ef.ranked()[:n_show]
    yy = np.arange(len(ranked))[::-1]
    cols = [COLORS["symbolic"] if k == 0 else COLORS["faint"] for k in range(len(ranked))]
    bx.barh(yy, [p for _, p in ranked], color=cols, height=0.6)
    for yv, (name, p) in zip(yy, ranked):
        bx.text(min(p + 0.03, 0.98), yv, f"{p:.3f}" if p >= 0.001 else "< 0.001", va="center",
                ha="left" if p < 0.8 else "right", color=COLORS["ink"] if p < 0.8 else "white", fontsize="small")
    bx.set_yticks(yy, [n for n, _ in ranked])
    bx.tick_params(axis="y", which="both", length=0, left=False, right=False)
    bx.set_xlim(0, 1)
    bx.minorticks_off()
    bx.set_xlabel("posterior probability")
    bx.set_title(th.panel_label.format("b") + "  form posterior", loc="left", fontweight=th.title_weight)
    return fig
