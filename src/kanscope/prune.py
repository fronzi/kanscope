"""Pruning with a recorded path (EXPERIMENTAL).

Every pruning function returns the pruned network and a ``PrunePath``: the list of steps taken, each with the
change of the function it caused. Distances are relative root-mean-square differences on the sample X,
d(f, g) = RMS(f - g) / std(f_0), with f_0 the function of the starting network. Per step the path records
  step_change  : d(f_k, f_{k-1})        what this step did (removal, plus refit when y is given);
  total_change : d(f_k, f_0)            measured, the number to read;
  bound        : sum of step_change     an upper bound on total_change (triangle inequality), for information;
  error        : RMSE on the validation rows / std(y), when data are given.
The path keeps the parameters after every step, so any point of the curve "error against size" can be recovered
with ``path.model_at(k)``; no single threshold has to be trusted.

``prune`` (this file) is the practical kind: it removes edges, and with them hidden nodes and inputs, in the order of
the measured cost of removing them. The cost of an edge is the change of the output when the edge is replaced by its
mean on X. It is a property of the function, so it is the same in every gauge. It gives no uniqueness guarantee: a
function has many representations with more nodes than needed, and which one remains depends on the path.
Removed edges are recorded in ``KANLayer.mask`` and have zero coefficients; ``fit`` keeps them at zero.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np
import torch

from .model import KAN, fit

__all__ = ["PruneStep", "PrunePath", "edge_costs", "prune", "compact", "active_structure", "prune_to_unique"]


@dataclass
class PruneStep:
    action: str                    # 'start' | 'edge' | 'refit' | 'distill' | ...
    detail: str                    # e.g. 'layer 0: x3 -> node 1'
    step_change: float
    total_change: float
    bound: float
    error: float | None            # validation RMSE / std(y), None without data
    n_edges: int
    n_nodes: list                  # active hidden nodes per hidden layer
    n_inputs: int
    extra: dict = field(default_factory=dict)


@dataclass
class PrunePath:
    """Steps of a pruning run; ``steps[0]`` is the starting network. ``stop`` says why the run ended."""
    steps: list = field(default_factory=list)
    states: list = field(default_factory=list, repr=False)     # models after each step (deep copies)
    stop: str = ""
    notes: list = field(default_factory=list)
    result: dict = field(default_factory=dict)                 # prune_to_unique: label, width, agreement, hypotheses
    settings: dict = field(default_factory=dict)               # the arguments of the run (tol, batch, ...)

    def parameters(self) -> dict:
        """Descriptive numbers of the run, before and after: sizes, coefficients, changes, errors, settings."""
        def size(k):
            s, mm = self.steps[k], self.states[k]
            coef = int(sum(int(L.mask.sum()) * L.basis.K for L in mm.layers))
            return dict(widths=list(mm.widths), edges=s.n_edges, hidden_nodes=s.n_nodes, inputs=s.n_inputs,
                        coefficients=coef, biases=int(sum(L.d_out for L in mm.layers)), error=s.error)
        acc = [k for k, s in enumerate(self.steps) if s.extra.get("accepted", True)]
        last = acc[-1]
        a, b = size(0), size(last)
        e0, e1 = a["error"], b["error"]
        return dict(before=a, after=b, steps=len(self.steps) - 1, accepted_steps=len(acc) - 1,
                    removed_edges=a["edges"] - b["edges"], edges_kept_fraction=b["edges"] / max(a["edges"], 1),
                    coefficients_kept_fraction=b["coefficients"] / max(a["coefficients"], 1),
                    total_change=self.steps[last].total_change, bound=self.steps[last].bound,
                    largest_step_change=max((self.steps[k].step_change for k in acc), default=0.0),
                    error_ratio=None if e0 is None or e0 == 0 else e1 / e0, stop=self.stop, settings=dict(self.settings),
                    result={k: v for k, v in self.result.items() if k != "hypotheses"},
                    hypotheses=self.result.get("hypotheses"), notes=list(self.notes))

    def add(self, model, **kw):
        self.steps.append(PruneStep(**kw))
        self.states.append(copy.deepcopy(model))

    def model_at(self, k: int):
        """A copy of the network after step k (0 = start, -1 = last)."""
        return copy.deepcopy(self.states[k])

    def table(self) -> list:
        return [dict(step=k, action=s.action, detail=s.detail, step_change=s.step_change, total_change=s.total_change,
                     bound=s.bound, error=s.error, n_edges=s.n_edges, n_nodes=s.n_nodes, n_inputs=s.n_inputs)
                for k, s in enumerate(self.steps)]

    def summary(self) -> str:
        e = lambda v: "      -" if v is None else f"{v:7.4f}"
        lines = ["step  edges nodes inputs   step    total    bound    error  action"]
        for k, s in enumerate(self.steps):
            lines.append(f"{k:4d}  {s.n_edges:5d} {str(s.n_nodes):>5s} {s.n_inputs:6d}  {s.step_change:6.4f}  {s.total_change:7.4f}"
                         f"  {s.bound:7.4f}  {e(s.error)}  {s.action}: {s.detail}")
        lines.append(f"stopped: {self.stop}")
        return "\n".join(lines + [f"  ! {n}" for n in self.notes])


# ------------------------------------------------------------------------------------------------ structure

@torch.no_grad()
def active_structure(model: KAN):
    """(number of present edges, active hidden nodes per hidden layer, active inputs). A hidden node is active when it
    has at least one incoming and one outgoing edge; an input when it has an outgoing edge."""
    masks = [L.mask.bool() for L in model.layers]
    n_edges = int(sum(int(m.sum()) for m in masks))
    nodes = [int((masks[l].any(1) & masks[l + 1].any(0)).sum()) for l in range(len(masks) - 1)]
    return n_edges, nodes, int(masks[0].any(0).sum())


def _forward_from(model: KAN, l: int, h):
    for L in model.layers[l:]:
        h = L(h)
    return h


@torch.no_grad()
def edge_costs(model: KAN, X, scale: float | None = None) -> list:
    """Cost of removing each present edge: RMS change of the outputs when the edge is replaced by its mean on X,
    divided by the standard deviation of the outputs (pooled over outputs). List over layers of (d_out, d_in)
    arrays, NaN for edges already removed. Gauge invariant; exact (one forward pass per edge).
    scale: divide by this number instead (``prune`` passes the standard deviation of the starting function, so
    that costs and step changes are in the same unit along the path)."""
    hs = model.activations(X)
    f = hs[-1]
    sd = float(f.std(0).pow(2).mean().sqrt().clamp_min(1e-300)) if scale is None else float(scale)
    out = []
    for l, L in enumerate(model.layers):
        E = L.edges(hs[l])                                         # (N, d_out, d_in)
        pre = hs[l + 1]
        C = np.full((L.d_out, L.d_in), np.nan)
        for j in range(L.d_out):
            for i in range(L.d_in):
                if not bool(L.mask[j, i]):
                    continue
                h = pre.clone()
                h[:, j] -= E[:, j, i] - E[:, j, i].mean()
                g = h if l == model.depth - 1 else _forward_from(model, l + 1, h)
                C[j, i] = float((g - f).pow(2).mean().sqrt()) / sd
        out.append(C)
    return out


@torch.no_grad()
def _remove_edge(model: KAN, l: int, j: int, i: int, X):
    """Replace edge (j, i) of layer l by its mean on X (moved to the bias) and mark it removed."""
    L = model.layers[l]
    h = X if l == 0 else model.activations(X)[l]
    L.bias[j] += L.edges(h)[:, j, i].mean()
    L.coef[j, i].zero_()
    L.mask[j, i] = 0.0


@torch.no_grad()
def _propagate(model: KAN) -> list:
    """Remove what has become useless, without changing the function: a hidden node with no incoming edge is a
    constant, which is moved to the biases of the next layer; a hidden node with no outgoing edge loses its
    incoming edges. Returns a description of what was done."""
    done, changed = [], True
    while changed:
        changed = False
        for l in range(model.depth - 1):
            L, N = model.layers[l], model.layers[l + 1]
            for j in range(L.d_out):
                has_in, has_out = bool(L.mask[j].any()), bool(N.mask[:, j].any())
                if has_out and not has_in:                          # constant node: fold into the next biases
                    h = torch.zeros(1, N.d_in, dtype=L.coef.dtype)
                    h[0, j] = L.bias[j]
                    N.bias += N.edges(h)[0, :, j]
                    N.coef[:, j].zero_()
                    N.mask[:, j] = 0.0
                    done.append(f"hidden node {j} of layer {l + 1} is constant: folded into the next layer")
                    changed = True
                elif has_in and not has_out:                        # dead node
                    L.coef[j].zero_()
                    L.mask[j] = 0.0
                    done.append(f"hidden node {j} of layer {l + 1} has no outgoing edge: removed")
                    changed = True
    return done


def _names(model, l, j, i, input_names):
    src = (input_names[i] if input_names is not None else f"x{i + 1}") if l == 0 else f"node {i} of layer {l}"
    dst = "output" + (f" {j}" if model.layers[-1].d_out > 1 else "") if l == model.depth - 1 else f"node {j} of layer {l + 1}"
    return f"layer {l}: {src} -> {dst}"


def _rel(a, b, sd):
    return float((a - b).pow(2).mean().sqrt()) / sd


def prune(model: KAN, X, y=None, *, tol: float = 0.02, val=None, max_error_increase: float | None = None,
          refit_steps: int = 0, lr: float = 1e-3, max_steps: int | None = None, input_names=None, fit_kwargs=None,
          batch: int = 1):
    """Practical pruning: remove edges one at a time, cheapest first, and record the path.

    At every step the cost of every present edge is measured (``edge_costs``), the cheapest edge is replaced by its
    mean, and nodes or inputs that became useless are removed (exactly, no change of the function). With y given
    and refit_steps > 0 the network is then trained for that many Adam steps on (X, y), removed edges staying zero.

    Stops, keeping the last accepted network, when the next step would make
      total_change > tol                  (relative RMS distance from the starting function on X; default 0.02), or
      error > (1 + max_error_increase) x starting error      (validation rows ``val=(Xv, yv)``, or (X, y) if val is None),
    or after max_steps removals, or when one edge per output is left.
    batch: remove up to this many edges per step (the cheapest ones, costs measured once per step), followed by one
    refit. Faster on large networks. The costs of the edges of a group are measured one at a time, so their joint
    effect can exceed the sum; the step change recorded is the measured joint one. When a group would break a stopping
    rule it is halved and tried again, down to a single edge, so the run ends at the same kind of limit as batch = 1
    (the networks reached can differ, because the order of removal differs).
    Returns (pruned copy, PrunePath); the input model is not modified. Use ``compact`` to get a smaller network
    when whole nodes or inputs were removed.

    What this does and does not give: the smallest set of edges reached by this greedy order within the tolerance,
    with the measured change at every step. It is not the minimal network, and it carries no uniqueness statement.
    With refit, later steps act on a retrained function, so total_change includes what the refits did."""
    if max_error_increase is not None and y is None and val is None:
        raise ValueError("max_error_increase needs y or val")
    m = copy.deepcopy(model)
    with torch.no_grad():
        f0 = m(X).clone()
    sd0 = float(f0.std(0).pow(2).mean().sqrt().clamp_min(1e-300))
    Xv, yv = val if val is not None else (X, y)
    if yv is not None and yv.ndim == 1:
        yv = yv[:, None]

    def error(mm):
        if yv is None:
            return None
        with torch.no_grad():
            return float((mm(Xv) - yv).pow(2).mean().sqrt() / yv.std(0).pow(2).mean().sqrt().clamp_min(1e-300))

    def record(path, mm, action, detail, prev, bound, extra=None):
        with torch.no_grad():
            f = mm(X)
        step = _rel(f, prev, sd0)
        ne, nn, ni = active_structure(mm)
        path.add(mm, action=action, detail=detail, step_change=step, total_change=_rel(f, f0, sd0), bound=bound + step,
                 error=error(mm), n_edges=ne, n_nodes=nn, n_inputs=ni, extra=extra or {})
        return f

    if batch < 1:
        raise ValueError("batch must be >= 1")
    path = PrunePath(settings=dict(kind="prune", tol=tol, max_error_increase=max_error_increase, refit_steps=refit_steps,
                                   batch=batch, max_steps=max_steps, rows=len(X), data=y is not None))
    prev = record(path, m, "start", "starting network", f0, 0.0)
    e0 = path.steps[0].error
    n_out = m.layers[-1].d_out
    k, size = 0, batch
    while True:
        if max_steps is not None and k >= max_steps:
            path.stop = f"max_steps = {max_steps} reached"
            break
        costs = edge_costs(m, X, scale=sd0)
        cand = sorted((float(C[j, i]), l, int(j), int(i)) for l, C in enumerate(costs) for j, i in zip(*np.nonzero(~np.isnan(C))))
        room = active_structure(m)[0] - n_out
        if not cand or room <= 0:
            path.stop = "no removable edge left"
            break
        group = cand[:max(1, min(size, room))]
        trial = copy.deepcopy(m)
        for _, l, j, i in group:
            if bool(trial.layers[l].mask[j, i]):                    # may already be gone through a dead node
                _remove_edge(trial, l, j, i, X)
                _propagate(trial)
        extra = {"cost": group[0][0] if len(group) == 1 else None, "costs": [g[0] for g in group],
                 "edges": [(l, j, i) for _, l, j, i in group], "propagated": _propagate(trial)}
        if y is not None and refit_steps:
            fit(trial, X, y, steps=refit_steps, lr=lr, refresh_every=None, **(fit_kwargs or {}))
        with torch.no_grad():
            tot = _rel(trial(X), f0, sd0)
        err = error(trial)
        names = "; ".join(_names(model, l, j, i, input_names) for _, l, j, i in group)
        why = None
        if tot > tol:
            why = f"total_change {tot:.4f} > tol = {tol:g}"
        elif max_error_increase is not None and err > (1 + max_error_increase) * e0:
            why = f"error {err:.4f} > {1 + max_error_increase:g} x {e0:.4f}"
        if why is not None:
            if len(group) > 1:                                      # try a smaller group before stopping
                size = max(1, len(group) // 2)
                continue
            path.stop = f"next removal ({names}) gives {why}"
            break
        m = trial
        prev = record(path, m, "edge" if len(group) == 1 else "edges", names, prev, path.steps[-1].bound, extra)
        k += 1
    if y is None:
        path.notes.append("no data given: the path measures the distance from the starting network only")
    return m, path


@torch.no_grad()
def compact(model: KAN):
    """Smaller network with the same function: inputs and hidden nodes without edges are dropped. Constant nodes
    are folded first. Returns (network, kept) with kept = list over layers of the indices kept at the input of each
    layer (kept[0] = inputs to pass: new(X[:, kept[0]]) == model(X)). Edges removed inside kept nodes stay masked."""
    m = copy.deepcopy(model)
    _propagate(m)
    masks = [L.mask.bool() for L in m.layers]
    kept = [torch.nonzero(masks[0].any(0))[:, 0]]
    for l in range(m.depth - 1):
        kept.append(torch.nonzero(masks[l].any(1) & masks[l + 1].any(0))[:, 0])
    kept.append(torch.arange(m.layers[-1].d_out))
    if any(len(k) == 0 for k in kept[:-1]):
        raise ValueError("the network is constant: nothing to keep")
    new = copy.deepcopy(m)
    new.widths = [len(k) for k in kept]
    for l, (L, N) in enumerate(zip(m.layers, new.layers)):
        i_in, i_out = kept[l], kept[l + 1]
        N.d_in, N.d_out = len(i_in), len(i_out)
        N.coef = torch.nn.Parameter(L.coef[i_out][:, i_in].clone())
        N.bias = torch.nn.Parameter(L.bias[i_out].clone())
        N.mask = L.mask[i_out][:, i_in].clone()
        N.a, N.b = L.a[i_in].clone(), L.b[i_in].clone()
    return new, [k.tolist() for k in kept]


# ------------------------------------------------------------------------------------------------ uniqueness route

@torch.no_grad()
def _input_costs(model: KAN, X, scale: float) -> np.ndarray:
    """Change of the output when all edges leaving input i are replaced by their means (NaN: input already removed)."""
    L = model.layers[0]
    E, pre, f = L.edges(X), model.layers[0](X), model(X)
    out = np.full(L.d_in, np.nan)
    for i in range(L.d_in):
        if bool(L.mask[:, i].any()):
            h = pre - (E[:, :, i] - E[:, :, i].mean(0))
            out[i] = float((_forward_from(model, 1, h) - f).pow(2).mean().sqrt()) / scale
    return out


def prune_to_unique(model: KAN, X, y=None, *, tol: float = 0.02, input_tol: float | None = None, max_width: int | None = None,
                    seeds=(0, 1, 2), steps: int = 3000, agree_tol: float = 0.02, hypothesis_tol: float = 1e-2,
                    input_names=None, **distill_kwargs):
    """From any single-output network to a network [n, m, 1] in the regime of the uniqueness theorem, with the
    approximation made at every step recorded in a ``PrunePath``.

    Route (see kanscope.uniqueness for the theory and its limits):
      1. inputs: remove, cheapest first, the inputs whose removal keeps total_change <= input_tol (default tol / 4).
         The theorem needs every remaining input to enter every hidden node;
      2. width: distil the function to m = 1, 2, ... hidden nodes (values and gradients, ``distill``) and take the
         smallest m whose best restart has total_change <= tol. Every width tried is a step of the path (a rejected
         width is listed with its change from the last accepted network and does not enter later bounds). The rank of
         mixed derivatives (``detect_width``) is reported in ``path.result`` as a diagnostic; it does not decide,
         because on trained networks it missed weak nodes (docs of detect_width);
      3. regime: n >= 2m is needed for the theorem; the gauge-invariant hypothesis distances are reported;
      4. agreement: the restarts at the chosen width are compared after canonicalisation (``basins`` distance).
         The theorem says that exact representations of width m coincide; for approximate ones the known stability
         constants are too large to use, so the measured agreement between restarts is the practical evidence.

    Returns (student, PrunePath). ``path.result['label']`` is
      'unique regime, restarts agree'  : n >= 2m (or m = 1), analytic, no outer function within hypothesis_tol of a
                                         quadratic, and all restarts within agree_tol of each other;
      'not determined: <reason>'       : otherwise. The student is still returned, with its measured error.
    The student takes the kept inputs only: student(X[:, path.result['kept_inputs']]).

    Not covered: several outputs; a hidden node below about 1 % of the signal is not determined by these means and
    can be lost at step 2 within tol; 'unique regime' is evidence under the stated tolerances, not a proof."""
    from .basins import basins
    from .uniqueness import check_hypotheses, detect_width, distill, uniqueness_regime
    if model.layers[-1].d_out != 1 or model.depth < 2:
        raise ValueError("prune_to_unique needs a network with one output and at least one hidden layer")
    input_tol = tol / 4 if input_tol is None else input_tol
    m0 = copy.deepcopy(model)
    with torch.no_grad():
        f0 = m0(X).clone()
    sd0 = float(f0.std().clamp_min(1e-300))
    yy = None if y is None else (y[:, None] if y.ndim == 1 else y)
    path = PrunePath()

    path.settings = dict(kind="prune_to_unique", tol=tol, input_tol=input_tol, agree_tol=agree_tol, hypothesis_tol=hypothesis_tol,
                         seeds=[int(v) for v in seeds], steps=steps, max_width=max_width, rows=len(X), data=y is not None)
    acc = [0.0]                                                # bound along the accepted steps only

    def record(mm, fwd, action, detail, prev, extra=None, accepted=True):
        with torch.no_grad():
            f = fwd(X)
            err = None if yy is None else float((f - yy).pow(2).mean().sqrt() / yy.std().clamp_min(1e-300))
        step = _rel(f, prev, sd0)
        ne, nn, ni = active_structure(mm)
        path.add(mm, action=action, detail=detail, step_change=step, total_change=_rel(f, f0, sd0),
                 bound=acc[0] + step, error=err, n_edges=ne, n_nodes=nn, n_inputs=ni, extra=extra or {})
        if accepted:
            acc[0] += step
        return f

    prev = record(m0, m0, "start", "starting network", f0)
    # 1. inputs
    cur = m0
    while int(cur.layers[0].mask.any(0).sum()) > 1:
        c = _input_costs(cur, X, sd0)
        i = int(np.nanargmin(c))
        trial = copy.deepcopy(cur)
        for j in range(trial.layers[0].d_out):
            if bool(trial.layers[0].mask[j, i]):
                _remove_edge(trial, 0, j, i, X)
        _propagate(trial)
        with torch.no_grad():
            if _rel(trial(X), f0, sd0) > input_tol:
                break
        cur = trial
        prev = record(cur, cur, "input", f"removed input {input_names[i] if input_names is not None else f'x{i + 1}'}",
                      prev, {"cost": float(c[i])})
    teacher, kept = compact(cur)
    kin = kept[0]
    Xk = X[:, kin]
    n = len(kin)
    # 2. width
    hidden = max(L.d_out for L in model.layers[:-1])
    m_max = min(hidden, max_width) if max_width is not None else hidden
    rank = detect_width(teacher, Xk) if n >= 2 else None
    distill_kwargs.setdefault("support", (Xk.min(0).values, Xk.max(0).values))   # students without clamping on the data box
    chosen, rep, student = None, None, None
    for m in range(1, m_max + 1):
        st, r = distill(teacher, m, Xk, seeds=seeds, steps=steps, **distill_kwargs)
        with torch.no_grad():
            tot = _rel(st(Xk), f0, sd0)
        ok = tot <= tol
        record(st, lambda Z, st=st: st(Z[:, kin]), "distill", f"width {m}: " + ("accepted" if ok else f"total_change > tol = {tol:g}"),
               prev, {"value_error": r.value_error, "gradient_error": r.gradient_error, "seeds": r.seeds, "accepted": ok},
               accepted=ok)
        student, rep = st, r
        if ok:
            chosen = m
            break
    res = dict(kept_inputs=kin, n_inputs=n, width=chosen, rank_diagnostic=None if rank is None else
               dict(width=rank.width, saturated=rank.saturated, fraction=rank.fraction.tolist()))
    if chosen is None:
        res["label"] = f"not determined: no width up to {m_max} reproduces the function within tol = {tol:g}"
        path.stop = res["label"]
        path.result = res
        return student, path
    # 3. regime and hypotheses, 4. agreement between restarts
    reg = uniqueness_regime([n, chosen, 1])
    hyp = check_hypotheses(student, Xk, tol=hypothesis_tol)
    D = basins(rep.students, Xk).distance if len(rep.students) > 1 else np.zeros((1, 1))
    agree = float(D.max())
    res.update(regime=reg.regime, hypotheses=dict(analytic=hyp.analytic, not_quadratic=hyp.not_quadratic.tolist(),
                                                  not_affine=hyp.not_affine.tolist(), independence=hyp.independence.tolist(),
                                                  node_share=hyp.node_share.tolist()),
               agreement=agree, restart_errors=rep.value_error)
    why = []
    if not reg.unique:
        why.append(f"n = {n} inputs and m = {chosen} nodes are outside the proved regime ({reg.regime})")
    if not hyp.analytic:
        why.append("the student is not analytic on the data (clamping or B-splines)")
    if chosen >= 2 and not hyp.h2:
        why.append(f"an outer function is within {hypothesis_tol:g} of a quadratic")
    if chosen == 1 and not hyp.h2_weak:
        why.append("the outer function is affine: the function is additive and a hidden node is not needed")
    if len(rep.students) < 2:
        why.append("one restart only: agreement not measured")
    elif agree > agree_tol:
        why.append(f"restarts differ by {agree:.3g} > agree_tol = {agree_tol:g} after canonicalisation")
    res["label"] = "unique regime, restarts agree" if not why else "not determined: " + "; ".join(why)
    path.stop = res["label"]
    path.result = res
    if (hyp.node_share < 0.02).any():
        path.notes.append("a node of the student carries less than 2 % of the variance: poorly determined")
    path.notes.append("independence (H3) is reported, not used in the label: the measure did not decide H3 on trained networks")
    return student, path
