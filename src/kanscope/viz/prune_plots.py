"""Figures for pruning runs (kanscope.prune): the path, the costs, the networks before and after, the numbers."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from .style import COLORS, get_theme, mm_to_in, width_in


def _accepted(path):
    return np.array([s.extra.get("accepted", True) for s in path.steps])


def plot_prune_path(path, *, theme=None, width="double", height_mm=58.0):
    """The pruning path against the step number. (a) change of the function: measured total (filled), the triangle
    bound (dashed) and the change of each step (bars), all relative to the standard deviation of the starting
    function; the tolerance is drawn when the run had one. (b) error on the data (omitted without data), with the
    starting error as a line. (c) size: edges, hidden nodes and inputs as fractions of the starting network.
    Steps that were tried and rejected (widths in prune_to_unique) are drawn with open markers."""
    th = get_theme(theme)
    st = path.steps
    k = np.arange(len(st))
    ok = _accepted(path)
    has_err = st[0].error is not None
    fig, axes = plt.subplots(1, 3 if has_err else 2, figsize=(width_in(width), mm_to_in(height_mm)), constrained_layout=True)
    c, c2 = COLORS["model"], COLORS["symbolic"]

    ax = axes[0]
    tot = np.array([s.total_change for s in st])
    ax.bar(k[1:], [s.step_change for s in st[1:]], width=0.55, color=COLORS["faint"], label="this step", zorder=1)
    ax.plot(k[ok], np.array([s.bound for s in st])[ok], "--", color=COLORS["muted"], lw=1.0, label="bound (sum of steps)", zorder=2)
    ax.plot(k[ok], tot[ok], "-", color=c, zorder=3)
    ax.scatter(k[ok], tot[ok], s=16, color=c, zorder=4, label="total (measured)")
    if (~ok).any():
        ax.scatter(k[~ok], tot[~ok], s=18, facecolor="white", edgecolor=c, lw=1.0, zorder=4, label="tried, rejected")
    tol = path.settings.get("tol")
    top = max(float(tot.max()), max((s.bound for s in st), default=0.0))
    if tol is not None and tol <= 3 * max(top, 1e-300):
        ax.axhline(tol, color=c2, lw=0.8, ls=":", label=f"tolerance {tol:g}")
    ax.set_xlabel("pruning step")
    ax.set_ylabel(r"change of $f$ / sd($f_0$)")
    ax.set_title(th.panel_label.format("a") + "  cost of the pruning", loc="left", fontweight=th.title_weight)
    ax.legend(loc="best", handletextpad=0.4, fontsize="small")

    i = 1
    if has_err:
        ax = axes[1]
        err = np.array([s.error for s in st])
        ax.axhline(err[0], color=COLORS["muted"], lw=0.8, ls="--", label="starting network")
        ax.plot(k[ok], err[ok], "-", color=c2, zorder=3)
        ax.scatter(k[ok], err[ok], s=16, color=c2, zorder=4, label="after the step")
        if (~ok).any():
            ax.scatter(k[~ok], err[~ok], s=18, facecolor="white", edgecolor=c2, lw=1.0, zorder=4, label="tried, rejected")
        ax.set_xlabel("pruning step")
        ax.set_ylabel("RMSE on the data / sd($y$)")
        ax.set_title(th.panel_label.format("b") + "  accuracy", loc="left", fontweight=th.title_weight)
        ax.legend(loc="best", handletextpad=0.4, fontsize="small")
        i = 2

    ax = axes[i]
    e0, n0, i0 = st[0].n_edges, max(sum(st[0].n_nodes), 1), st[0].n_inputs
    for vals, lab, col, mk in (([s.n_edges / e0 for s in st], f"edges (start {e0})", c, "o"),
                               ([sum(s.n_nodes) / n0 for s in st], f"hidden nodes (start {sum(st[0].n_nodes)})", COLORS["accent"], "s"),
                               ([s.n_inputs / i0 for s in st], f"inputs (start {i0})", "#E69F00", "^")):
        v = np.array(vals)
        ax.plot(k[ok], v[ok], "-", color=col, lw=1.1, zorder=2)
        ax.scatter(k[ok], v[ok], s=14, color=col, marker=mk, zorder=3, label=lab)
        if (~ok).any():
            ax.scatter(k[~ok], v[~ok], s=16, facecolor="white", edgecolor=col, marker=mk, lw=0.9, zorder=3)
    ax.set_ylim(-0.05, 1.08)
    ax.set_xlabel("pruning step")
    ax.set_ylabel("fraction of the starting network")
    ax.set_title(th.panel_label.format("c" if has_err else "b") + "  size", loc="left", fontweight=th.title_weight)
    ax.legend(loc="lower left", handletextpad=0.4, fontsize="small")
    for ax in axes:
        ax.set_xticks(k if len(k) <= 12 else k[:: int(np.ceil(len(k) / 10))])
        ax.minorticks_off()
    return fig


def plot_prune_costs(path, X, *, input_names=None, theme=None, width="double", height_mm=62.0):
    """Cost of removing each edge of the STARTING network (change of the output when the edge is replaced by its
    mean, relative to sd(f)), one panel per layer, logarithmic colour scale. Rows are the nodes an edge enters,
    columns the inputs or nodes it leaves. A cross marks the edges that the run removed (for prune_to_unique: the
    edges of the removed inputs; the distilled network has new edges and is not shown here)."""
    from matplotlib.colors import LogNorm
    from ..prune import edge_costs
    th = get_theme(theme)
    m0 = path.model_at(0)
    C = edge_costs(m0, X)
    acc = [k for k, s in enumerate(path.steps) if s.extra.get("accepted", True)]
    final = path.states[acc[-1]]
    same = [tuple(L.mask.shape) for L in final.layers] == [tuple(L.mask.shape) for L in m0.layers]
    if same:
        removed = [(~L.mask.bool()).numpy() for L in final.layers]
    else:                                                   # prune_to_unique: only the removed inputs are known
        kept = set(path.result.get("kept_inputs", range(m0.layers[0].d_in)))
        removed = [np.zeros_like(c, dtype=bool) for c in C]
        removed[0][:, [i for i in range(m0.layers[0].d_in) if i not in kept]] = True
    pos = np.concatenate([c[np.isfinite(c) & (c > 0)] for c in C])
    vmax = float(pos.max()) if len(pos) else 1.0
    vmin = max(float(pos.min()) if len(pos) else 1e-6, vmax * 1e-6)
    fig = plt.figure(figsize=(width_in(width), mm_to_in(height_mm)), constrained_layout=True)
    gs = fig.add_gridspec(1, len(C) + 1, width_ratios=[max(c.shape[1], 2) for c in C] + [0.25])
    im = None
    for l, c in enumerate(C):
        ax = fig.add_subplot(gs[l])
        im = ax.imshow(np.clip(np.nan_to_num(c, nan=vmin), vmin, vmax), cmap="Blues", norm=LogNorm(vmin, vmax),
                       aspect="auto", interpolation="nearest")
        for j in range(c.shape[0]):
            for i in range(c.shape[1]):
                ax.add_patch(plt.Rectangle((i - 0.5, j - 0.5), 1, 1, fill=False, edgecolor=COLORS["faint"], lw=0.5))
                if removed[l][j, i]:
                    ax.plot(i, j, marker="x", ms=7, mew=1.6, color=COLORS["symbolic"], zorder=4)
        cols = ([input_names[i] if input_names is not None else f"$x_{{{i + 1}}}$" for i in range(c.shape[1])]
                if l == 0 else [f"$h_{{{i + 1}}}$" for i in range(c.shape[1])])
        rows = ["out" if c.shape[0] == 1 else f"out {j + 1}" for j in range(c.shape[0])] if l == len(C) - 1 \
            else [f"$h_{{{j + 1}}}$" for j in range(c.shape[0])]
        ax.set_xticks(range(c.shape[1]), cols if c.shape[1] <= 14 else [""] * c.shape[1])
        ax.set_yticks(range(c.shape[0]), rows if c.shape[0] <= 14 else [""] * c.shape[0])
        ax.tick_params(length=0, which="both")
        ax.minorticks_off()
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_xlabel("from")
        if l == 0:
            ax.set_ylabel("to")
        ax.set_title(th.panel_label.format("abcdefgh"[l]) + f"  layer {l + 1}", loc="left", fontweight=th.title_weight)
    cax = fig.add_subplot(gs[-1])
    cb = fig.colorbar(im, cax=cax)
    cb.outline.set_visible(False)
    cb.set_label("cost of removal / sd($f$)")
    fig.legend(handles=[Line2D([], [], marker="x", ls="", ms=7, mew=1.6, color=COLORS["symbolic"], label="removed by the run")],
               loc="outside lower center", frameon=False)
    return fig


def _final(path, X, input_names):
    """(start model, X, names), (final compact model, its X, its names)."""
    from ..prune import compact
    n = path.states[0].layers[0].d_in
    names = list(input_names) if input_names is not None else [f"x{i + 1}" for i in range(n)]
    acc = [k for k, s in enumerate(path.steps) if s.extra.get("accepted", True)]
    fin = path.model_at(acc[-1])
    if "kept_inputs" in path.result and fin.layers[0].d_in != n:
        kept = list(path.result["kept_inputs"])
    else:
        fin, kk = compact(fin)
        kept = kk[0]
    return (path.model_at(0), X, names), (fin, X[:, kept], [names[i] for i in kept])


def parameters_markdown(path) -> str:
    """The descriptive numbers of a pruning run (``PrunePath.parameters``) as a markdown table and lists."""
    d = path.parameters()
    f = lambda v: "–" if v is None else (f"{v:.4g}" if isinstance(v, float) else str(v))
    a, b = d["before"], d["after"]
    rows = [("widths", a["widths"], b["widths"]), ("edges", a["edges"], b["edges"]),
            ("hidden nodes in use", a["hidden_nodes"], b["hidden_nodes"]), ("inputs in use", a["inputs"], b["inputs"]),
            ("coefficients of present edges", a["coefficients"], b["coefficients"]), ("biases", a["biases"], b["biases"]),
            ("RMSE on the data / sd(y)", a["error"], b["error"])]
    out = ["# Pruning run: descriptive parameters", "", "| | before | after |", "|---|---|---|"]
    out += [f"| {n} | {f(x)} | {f(y)} |" for n, x, y in rows]
    out += ["", "| quantity | value |", "|---|---|",
            f"| change of the function, measured: RMS(f - f0) / sd(f0) | {f(d['total_change'])} |",
            f"| bound on the change (sum of the accepted steps) | {f(d['bound'])} |",
            f"| largest single step | {f(d['largest_step_change'])} |",
            f"| error after / error before | {f(d['error_ratio'])} |",
            f"| steps (accepted) | {d['steps']} ({d['accepted_steps']}) |",
            f"| edges removed | {d['removed_edges']} |",
            f"| fraction of edges kept | {f(d['edges_kept_fraction'])} |",
            f"| fraction of coefficients kept | {f(d['coefficients_kept_fraction'])} |",
            f"| stopped because | {d['stop']} |"]
    out += ["", "Settings: " + ", ".join(f"{k} = {v}" for k, v in d["settings"].items())]
    if d["result"]:
        out += ["", "Result: " + "; ".join(f"{k} = {f(v) if not isinstance(v, (list, dict)) else v}" for k, v in d["result"].items())]
    if d["hypotheses"]:
        out += ["", "Hypothesis distances of the final network (gauge invariant, see check_hypotheses): " +
                "; ".join(f"{k} = {[round(x, 4) for x in v] if isinstance(v, list) else v}" for k, v in d["hypotheses"].items())]
    out += [""] + [f"- note: {n}" for n in d["notes"]]
    out += ["", "| step | action | edges | nodes | inputs | step change | total | bound | error |", "|---|---|---|---|---|---|---|---|---|"]
    out += [f"| {r['step']} | {r['action']}: {r['detail']} | {r['n_edges']} | {r['n_nodes']} | {r['n_inputs']} | {f(r['step_change'])} | "
            f"{f(r['total_change'])} | {f(r['bound'])} | {f(r['error'])} |" for r in path.table()]
    return "\n".join(out) + "\n"


def render_prune(path, X, stem, *, input_names=None, caveats=None, themes=("editorial", "modern"), canonical: bool = True,
                 **save_kwargs) -> dict:
    """Write every figure of a pruning run, in every theme, with data and caveat files, plus the parameters:
      <stem>_path            cost, accuracy and size against the step (plot_prune_path)
      <stem>_costs           cost of every edge of the starting network, removed edges marked (plot_prune_costs)
      <stem>_network_before, <stem>_network_after    network diagrams (plot_network)
      <stem>_edges_before,   <stem>_edges_after      all edge functions (plot_edges)
      <stem>_parameters.md / .json                   descriptive numbers before and after, settings, every step
    canonical: draw the networks in the canonical gauge (recommended: raw edges depend on the gauge).
    Returns {name: paths}. Existing files are never overwritten (see ``save``)."""
    import json

    from ..gauge import canonicalize
    from .export import render
    from .model import layer_edges
    from .plots import plot_edges, plot_network
    stem = Path(stem)
    cav = list(caveats or [])
    cav += ["Changes are relative RMS differences on the sample given to the run, divided by the standard deviation of the "
            "starting function; they are not errors on unseen data.", f"The run stopped because: {path.stop}."] + list(path.notes)
    out = {}
    out["path"] = render(plot_prune_path, path, stem=stem.with_name(stem.name + "_path"), themes=themes, title="plot_prune_path",
                         data={"table": path.table()}, caveats=cav, **save_kwargs)
    out["costs"] = render(plot_prune_costs, path, X, stem=stem.with_name(stem.name + "_costs"), themes=themes, title="plot_prune_costs",
                          plot_kwargs={"input_names": input_names}, caveats=cav, **save_kwargs)
    for tag, (mm, Xm, names) in zip(("before", "after"), _final(path, X, input_names)):
        c = canonicalize(mm, Xm)[0] if canonical else mm
        specs = layer_edges(c, Xm, in_names=names, out_names=["y"] if mm.layers[-1].d_out == 1 else None)
        ln = ["input"] + ["hidden"] * (mm.depth - 1) + ["output"]
        out[f"network_{tag}"] = render(plot_network, specs, stem=stem.with_name(f"{stem.name}_network_{tag}"), themes=themes,
                                       title=f"network {tag} pruning", plot_kwargs={"layer_names": ln}, caveats=cav, **save_kwargs)
        out[f"edges_{tag}"] = render(plot_edges, specs, stem=stem.with_name(f"{stem.name}_edges_{tag}"), themes=themes,
                                     title=f"edges {tag} pruning", caveats=cav, **save_kwargs)
    stem.parent.mkdir(parents=True, exist_ok=True)
    pm, pj = stem.with_name(stem.name + "_parameters.md"), stem.with_name(stem.name + "_parameters.json")
    n = 1
    while pm.exists() or pj.exists():                           # never overwrite
        n += 1
        pm, pj = stem.with_name(f"{stem.name}_parameters_v{n}.md"), stem.with_name(f"{stem.name}_parameters_v{n}.json")
    pm.write_text(parameters_markdown(path))
    pj.write_text(json.dumps({"parameters": path.parameters(), "steps": path.table()}, indent=1, default=float))
    out["parameters"] = {"md": pm, "json": pj}
    return out
