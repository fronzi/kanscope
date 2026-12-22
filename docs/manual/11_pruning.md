# 11. Pruning: make a network smaller and know what it cost

A trained KAN usually has more edges and nodes than the function needs. Pruning removes them. This chapter
shows the two kinds of pruning in the library, on small examples with a known answer:

| | `ks.prune` | `ks.prune_to_unique` |
|---|---|---|
| Aim | a smaller network, as accurate as you ask | a network whose shape can be compared with a uniqueness theorem |
| How | removes the cheapest edges, one group at a time | removes inputs, then rebuilds the network with 1, 2, ... hidden nodes |
| The result | the same network with fewer edges | a new, smaller network `[n, m, 1]` and a label |
| Guarantee | none on uniqueness | "unique regime" or "not determined", with the reason |

Both return the new network and a **path**: the list of steps, each with the change it made to the function.
You never have to trust one threshold: you can look at the whole path and pick another point.

**These functions are only in the development version (beta 0.2.0b1). They are experimental.** Install it with
`pip install "kanscope @ git+https://github.com/fronzi/kanscope"`.

All the code on this page runs in about one minute on a laptop.

## The data and the starting network

The target is `y = exp(sin(pi*x1) + x2**2) + 0.3*x3`. The fourth input does nothing. Two hidden nodes are enough
to write it: one for `sin(pi*x1) + x2**2`, one for `x3`. We train a network that is too large on purpose:
4 inputs, 4 hidden nodes, 20 edges.

```python
import numpy as np
import torch
import kanscope as ks
from kanscope import viz

torch.set_default_dtype(torch.float64)

def target(X):
    return torch.exp(torch.sin(np.pi * X[:, 0]) + X[:, 1] ** 2) + 0.3 * X[:, 2]

def nrmse(m, X, y):
    """Root-mean-square error divided by the standard deviation of the target."""
    with torch.no_grad():
        return float(((m(X).squeeze(-1) - y) ** 2).mean().sqrt() / y.std())

g = torch.Generator().manual_seed(0)
X = torch.rand(1500, 4, generator=g) * 2 - 1
y = target(X)
X_test = torch.rand(1500, 4, generator=g) * 2 - 1
y_test = target(X_test)
names = ["x1", "x2", "x3", "x4"]

box = (-torch.ones(4), torch.ones(4))
model = ks.KAN([4, 4, 1], K=8, seed=0, domain=box)
ks.fit(model, X, y, steps=2500, support=box)
print(f"edges: {sum(int(L.mask.sum()) for L in model.layers)}")
print(f"train nRMSE: {nrmse(model, X, y):.4f}    test nRMSE: {nrmse(model, X_test, y_test):.4f}")
```

Output:

```text
edges: 20
train nRMSE: 0.0118    test nRMSE: 0.0152
```

This is the network before pruning, in canonical form (chapter 2).

```python
note = ["Synthetic target exp(sin(pi x1) + x2^2) + 0.3 x3, x4 irrelevant; 1500 uniform points, no noise. One model, "
        "seed 0: an illustration, not a validation."]
layer_names = ["input", "hidden", "output"]

def draw(m, Xm, in_names, stem, caveats=None):
    """Network diagram and edge functions of m, in canonical form, in both themes."""
    edges = viz.layer_edges(ks.canonicalize(m, Xm)[0], Xm, in_names=in_names, out_names=["y"])
    viz.render(viz.plot_network, edges, stem=f"figures/{stem}_network", formats=("png",), dpi=200,
               plot_kwargs={"layer_names": layer_names}, caveats=caveats or note)
    viz.render(viz.plot_edges, edges, stem=f"figures/{stem}_xedges", formats=("png",), dpi=200, caveats=caveats or note)

draw(model, X, names, "prune_0_before")
```

![prune_0_before_network](figures/editorial/prune_0_before_network.png)

*Same figure in the other theme: [modern](figures/modern/prune_0_before_network.png).*

Caveats of this figure:

- Synthetic target exp(sin(pi x1) + x2^2) + 0.3 x3, x4 irrelevant; 1500 uniform points, no noise. One model, seed 0: an illustration, not a validation.

![prune_0_before_xedges](figures/editorial/prune_0_before_xedges.png)

*Same figure in the other theme: [modern](figures/modern/prune_0_before_xedges.png).*

Caveats of this figure:

- Synthetic target exp(sin(pi x1) + x2^2) + 0.3 x3, x4 irrelevant; 1500 uniform points, no noise. One model, seed 0: an illustration, not a validation.

All 20 edges are drawn, but many are grey: they carry little. `x4` enters four hidden nodes and does almost
nothing in each. The useful work is spread over several nodes, which is typical of a network that is too large.

## What "removing an edge" means

An edge is a function of one variable. To remove it, the library replaces it by its **mean value** on the data.
The mean is a constant, so it moves into the bias of the node and the edge disappears. The **cost** of the edge
is how much the output of the network changes when you do this:

    cost = RMS(output after - output before) / standard deviation of the output

A cost of 0.01 means that the output moves by 1% of its spread. The cost is a property of the function, not of
the way the network is written, so it is the same in every gauge.

`ks.edge_costs` measures the cost of every edge. Rows are the nodes an edge enters, columns the inputs it leaves.

```python
costs = ks.edge_costs(model, X)
np.set_printoptions(precision=4, suppress=True, linewidth=120)
print("layer 1 (rows: hidden nodes h1..h4, columns: x1..x4)")
print(costs[0])
print("layer 2 (row: output, columns: h1..h4)")
print(costs[1])
```

Output:

```text
layer 1 (rows: hidden nodes h1..h4, columns: x1..x4)
[[0.4078 0.2557 0.1068 0.0077]
 [0.2345 0.046  0.0292 0.0066]
 [0.1666 0.1286 0.0153 0.0028]
 [0.3125 0.2459 0.0149 0.0034]]
layer 2 (row: output, columns: h1..h4)
[[0.4916 0.2374 0.139  0.3328]]
```

The column of `x4` has the smallest numbers: those edges can go almost for free. The figure below shows what
happens for the cheapest edge and for the most expensive edge of the first layer.

```python
import matplotlib.pyplot as plt
from kanscope.viz.style import COLORS, get_theme, mm_to_in, width_in

def plot_removal(model, X, costs, names, *, theme=None):
    """For the cheapest and the most expensive edge of layer 1: the edge and its mean (left), and the output of the
    network after the replacement against the output before (right)."""
    th = get_theme(theme)
    c = np.asarray(costs[0])
    picks = [np.unravel_index(np.nanargmin(c), c.shape), np.unravel_index(np.nanargmax(c), c.shape)]
    with torch.no_grad():
        hs = model.activations(X)
        E = model.layers[0].edges(hs[0])                      # (rows, hidden nodes, inputs): every edge on the data
        f = hs[-1][:, 0]
    fig, axes = plt.subplots(2, 2, figsize=(width_in("double"), mm_to_in(95.0)), constrained_layout=True)
    for row, (j, i) in enumerate(picks):
        e = E[:, j, i]
        with torch.no_grad():
            h = hs[1].clone()
            h[:, j] -= e - e.mean()                           # the edge replaced by its mean
            f_new = model.layers[1](h)[:, 0]
        order = torch.argsort(X[:, i])
        ax = axes[row, 0]
        ax.plot(X[order, i], e[order], color=COLORS["model"], label="edge function")
        ax.axhline(float(e.mean()), color=COLORS["symbolic"], ls="--", label="its mean (what replaces it)")
        ax.set_xlabel(f"input {names[i]}")
        ax.set_ylabel("value of the edge")
        ax.set_title(th.panel_label.format("ac"[row]) + f"  edge {names[i]} $\\rightarrow$ $h_{j + 1}$", loc="left",
                     fontweight=th.title_weight)
        ax.legend(loc="best", fontsize="small")
        ax = axes[row, 1]
        lim = [float(f.min()), float(f.max())]
        ax.plot(lim, lim, color=COLORS["muted"], lw=0.8, ls="--", label="no change")
        ax.scatter(f, f_new, s=3, color=COLORS["model"], alpha=0.5, linewidths=0, rasterized=True)
        ax.set_xlabel("output before the removal")
        ax.set_ylabel("output after the removal")
        ax.set_title(th.panel_label.format("bd"[row]) + f"  cost = {c[j, i]:.4f}", loc="left", fontweight=th.title_weight)
        ax.legend(loc="upper left", fontsize="small")
    return fig

viz.render(plot_removal, model, X, costs, names, stem="figures/prune_1_removal", formats=("png",), dpi=200,
           caveats=note + ["Top row: the cheapest edge of the first layer. Bottom row: the most expensive one."])
```

![prune_1_removal](figures/editorial/prune_1_removal.png)

*Same figure in the other theme: [modern](figures/modern/prune_1_removal.png).*

Caveats of this figure:

- Synthetic target exp(sin(pi x1) + x2^2) + 0.3 x3, x4 irrelevant; 1500 uniform points, no noise. One model, seed 0: an illustration, not a validation.
- Top row: the cheapest edge of the first layer. Bottom row: the most expensive one.

How to read it:

- left: the blue curve is the edge, the dashed line is the constant that replaces it;
- right: every point is one row of the data. On the dashed diagonal nothing changed;
- top row (cheapest edge): the points stay on the diagonal, so removing the edge is harmless;
- bottom row (most expensive edge): the points leave the diagonal, so the function is damaged.

## Kind 1: practical pruning with `ks.prune`

`prune` repeats one simple step:

1. measure the cost of every edge that is still present;
2. remove the cheapest one (or the cheapest `batch` ones);
3. drop the nodes and inputs that became useless (this changes nothing in the function);
4. if you gave `y` and `refit_steps`, train the network a little, so that the other edges take up the slack;
5. stop **before** the step that would move the function by more than `tol` from the starting one.

Here `tol=0.05`: we accept a network whose output differs from the starting one by at most 5% of its spread.

```python
pruned, path = ks.prune(model, X, y, tol=0.05, refit_steps=100, input_names=names)
print(path.summary())
```

Output:

```text
step  edges nodes inputs   step    total    bound    error  action
   0     20   [4]      4  0.0000   0.0000   0.0000   0.0118  start: starting network
   1     19   [4]      4  0.0025   0.0025   0.0025   0.0112  edge: layer 0: x4 -> node 2 of layer 1
   2     18   [4]      4  0.0020   0.0035   0.0045   0.0105  edge: layer 0: x4 -> node 3 of layer 1
   3     17   [4]      4  0.0008   0.0040   0.0053   0.0100  edge: layer 0: x4 -> node 0 of layer 1
   4     16   [4]      3  0.0013   0.0045   0.0066   0.0095  edge: layer 0: x4 -> node 1 of layer 1
   5     15   [4]      3  0.0051   0.0068   0.0116   0.0103  edge: layer 0: x3 -> node 2 of layer 1
   6     14   [4]      3  0.0043   0.0065   0.0159   0.0093  edge: layer 0: x3 -> node 1 of layer 1
   7     13   [4]      3  0.0052   0.0079   0.0212   0.0102  edge: layer 0: x3 -> node 3 of layer 1
   8     12   [4]      3  0.0053   0.0090   0.0265   0.0115  edge: layer 0: x2 -> node 1 of layer 1
stopped: next removal (layer 0: x2 -> node 2 of layer 1) gives total_change 0.0768 > tol = 0.05
```

How to read the table, one row per step:

- `step`: the change made by this step alone;
- `total`: the distance from the starting network, measured. **This is the number to read**;
- `bound`: the sum of the steps. The total can never be larger than this. It is there as a safety check;
- `error`: the error on the data, divided by the spread of `y`;
- the last line says why the run stopped.

The table counts nodes and layers from 0, the figures from 1: `node 2 of layer 1` in the table is $h_3$ in the figures.

The four edges of `x4` go first, so `x4` leaves the network (`inputs` goes from 4 to 3). Then some edges of
`x3` and `x2` go. Eight edges are removed, and the total change is below 1%.

### The path as a figure

```python
viz.render(viz.plot_prune_path, path, stem="figures/prune_2_path", formats=("png",), dpi=200, caveats=note)
```

![prune_2_path](figures/editorial/prune_2_path.png)

*Same figure in the other theme: [modern](figures/modern/prune_2_path.png).*

Caveats of this figure:

- Synthetic target exp(sin(pi x1) + x2^2) + 0.3 x3, x4 irrelevant; 1500 uniform points, no noise. One model, seed 0: an illustration, not a validation.

- **(a) cost.** Bars: the change of each step. Blue line: the measured total. Grey dashed line: the bound.
  Red dotted line: the tolerance. The run ends when the next step would cross the tolerance.
- **(b) accuracy.** The error on the data after each step, and the error of the starting network (dashed).
  Here the error stays at or below the starting level, because every removal is followed by a short training.
  Look at the scale: the whole panel spans 0.009 to 0.012.
- **(c) size.** Edges, hidden nodes and inputs, as fractions of the starting network.

### Which edges were removed

```python
viz.render(viz.plot_prune_costs, path, X, stem="figures/prune_3_costs", formats=("png",), dpi=200,
           plot_kwargs={"input_names": names}, caveats=note)
```

![prune_3_costs](figures/editorial/prune_3_costs.png)

*Same figure in the other theme: [modern](figures/modern/prune_3_costs.png).*

Caveats of this figure:

- Synthetic target exp(sin(pi x1) + x2^2) + 0.3 x3, x4 irrelevant; 1500 uniform points, no noise. One model, seed 0: an illustration, not a validation.

Each square is one edge of the **starting** network. Dark means expensive to remove, light means cheap. The scale
is logarithmic. A cross marks the edges that the run removed: they are the lighter ones, as they should be.
The dark squares are the skeleton of the function, and they are all still there.

### The network after pruning

```python
draw(pruned, X, names, "prune_4_after")
print(f"edges: {sum(int(L.mask.sum()) for L in pruned.layers)}")
print(f"train nRMSE: {nrmse(pruned, X, y):.4f}    test nRMSE: {nrmse(pruned, X_test, y_test):.4f}")
```

Output:

```text
edges: 12
train nRMSE: 0.0115    test nRMSE: 0.0121
```

![prune_4_after_network](figures/editorial/prune_4_after_network.png)

*Same figure in the other theme: [modern](figures/modern/prune_4_after_network.png).*

Caveats of this figure:

- Synthetic target exp(sin(pi x1) + x2^2) + 0.3 x3, x4 irrelevant; 1500 uniform points, no noise. One model, seed 0: an illustration, not a validation.

![prune_4_after_xedges](figures/editorial/prune_4_after_xedges.png)

*Same figure in the other theme: [modern](figures/modern/prune_4_after_xedges.png).*

Caveats of this figure:

- Synthetic target exp(sin(pi x1) + x2^2) + 0.3 x3, x4 irrelevant; 1500 uniform points, no noise. One model, seed 0: an illustration, not a validation.

Compare with the first figure of this page. The removed edges are no longer drawn, and `x4` is not connected
any more. The test error did not get worse.

The pruned network still has four input slots. `ks.compact` gives a smaller network with the same function:

```python
small, kept = ks.compact(pruned)
print("widths:", small.widths, "   inputs to pass:", [names[i] for i in kept[0]])
with torch.no_grad():
    print("largest difference from the pruned network:", float((small(X[:, kept[0]]) - pruned(X)).abs().max()))
```

Output:

```text
widths: [3, 4, 1]    inputs to pass: ['x1', 'x2', 'x3']
largest difference from the pruned network: 0.0
```

### Choices you can make

- `refit_steps=0`, or no `y`: no training between the steps. Faster, and the path then measures only the
  distance from the starting network. Each removal costs more, because nothing repairs the damage.
- `batch=k`: remove the `k` cheapest edges per step, then train once. Faster on large networks.
- `max_error_increase=0.2`: stop when the error on the data grows by more than 20%. With `val=(Xv, yv)` the
  error is measured on rows that were not used for training.

The three variants on the same network:

```python
runs = {"one edge per step, refit": (pruned, path)}
runs["one edge per step, no refit"] = ks.prune(model, X, tol=0.05)
runs["two edges per step, refit"] = ks.prune(model, X, y, tol=0.05, refit_steps=100, batch=2)
print(f"{'variant':30s} steps  edges  total change  test nRMSE")
for label, (m, p) in runs.items():
    last = p.steps[-1]
    print(f"{label:30s} {len(p.steps) - 1:5d}  {last.n_edges:5d}  {last.total_change:12.4f}  {nrmse(m, X_test, y_test):10.4f}")
```

Output:

```text
variant                        steps  edges  total change  test nRMSE
one edge per step, refit           8     12        0.0090      0.0121
one edge per step, no refit        7     13        0.0301      0.0327
two edges per step, refit          4     12        0.0103      0.0149
```

The three runs do not end at the same network: the order of removal differs, and so does the result. This is the
main limit of this kind of pruning. It finds *a* small network, not *the* small network.

### Any point of the path

The path keeps the network after every step. If you want a different trade between size and accuracy, take
another step instead of running again:

```python
print("step  edges  test nRMSE")
for k in range(len(path.steps)):
    print(f"{k:4d}  {path.steps[k].n_edges:5d}  {nrmse(path.model_at(k), X_test, y_test):10.4f}")
```

Output:

```text
step  edges  test nRMSE
   0     20      0.0152
   1     19      0.0141
   2     18      0.0132
   3     17      0.0126
   4     16      0.0120
   5     15      0.0128
   6     14      0.0114
   7     13      0.0115
   8     12      0.0121
```

## Kind 2: pruning towards a unique network with `ks.prune_to_unique`

The practical pruning leaves a question open: is the network you see the only way to write the function?
In general it is not. A function has many networks with more nodes than needed, and their edges look different.

There is a theorem (Fronzi and Stampfl, manuscript not yet published) for networks with one hidden layer and one
output, `[n, m, 1]`. It says: if the number of inputs is at least twice the number of hidden nodes (`n >= 2m`),
and some conditions on the edges hold, then the network is the only one that writes its function, apart from
the known gauge freedom (chapter 2). With one hidden node (`m = 1`) no condition on `n` is needed.

`prune_to_unique` tries to bring a network into that regime, and it tells you whether it got there:

1. **inputs**: remove the inputs that do nothing (cheapest first, within `tol / 4`);
2. **width**: build a new network with 1 hidden node that copies the function (values and slopes). If the copy is
   not within `tol`, try 2 nodes, then 3, ... and take the smallest width that works;
3. **regime**: check `n >= 2m` and the conditions of the theorem on the new network;
4. **agreement**: repeat step 2 from several random starts and check that the copies are the same network.

The edges of the result are new: they are not a subset of the old ones. That is the difference from `ks.prune`.

```python
student, upath = ks.prune_to_unique(model, X, y, tol=0.05, seeds=(0, 1), steps=1500, input_names=names)
print(upath.summary())
```

Output:

```text
step  edges nodes inputs   step    total    bound    error  action
   0     20   [4]      4  0.0000   0.0000   0.0000   0.0118  start: starting network
   1     16   [4]      3  0.0032   0.0032   0.0032   0.0122  input: removed input x4
   2      4   [1]      3  0.0841   0.0841   0.0873   0.0840  distill: width 1: total_change > tol = 0.05
   3      8   [2]      3  0.0152   0.0154   0.0185   0.0163  distill: width 2: accepted
stopped: not determined: n = 3 inputs and m = 2 nodes are outside the proved regime (sharp-failure)
  ! independence (H3) is reported, not used in the label: the measure did not decide H3 on trained networks
```

Read it like the table before. Step 1 removes `x4`. Step 2 tries one hidden node: the change is 8%, more than
the tolerance, so this width is **rejected**. Step 3 tries two nodes: the change is 1.5%, **accepted**.

The result is a network `[3, 2, 1]`. And the label says **not determined**: with 3 inputs and 2 hidden nodes,
`n >= 2m` does not hold (3 < 4). The network is small and accurate, but the theorem does not cover it. This is
an honest "we cannot say", not a failure of the code.

```python
viz.render(viz.plot_prune_path, upath, stem="figures/prune_5_unique_path", formats=("png",), dpi=200, caveats=note)
```

![prune_5_unique_path](figures/editorial/prune_5_unique_path.png)

*Same figure in the other theme: [modern](figures/modern/prune_5_unique_path.png).*

Caveats of this figure:

- Synthetic target exp(sin(pi x1) + x2^2) + 0.3 x3, x4 irrelevant; 1500 uniform points, no noise. One model, seed 0: an illustration, not a validation.

The same three panels as before. The **open marker** is the width that was tried and rejected (one hidden node):
its cost is above the tolerance line and its error is far above the others. The line joins the accepted steps only.

```python
kept_inputs = upath.result["kept_inputs"]
kept_names = [names[i] for i in kept_inputs]
draw(student, X[:, kept_inputs], kept_names, "prune_6_unique_after")
print("widths:", student.widths, "   inputs:", kept_names)
print(f"train nRMSE: {nrmse(student, X[:, kept_inputs], y):.4f}    "
      f"test nRMSE: {nrmse(student, X_test[:, kept_inputs], y_test):.4f}")
```

Output:

```text
widths: [3, 2, 1]    inputs: ['x1', 'x2', 'x3']
train nRMSE: 0.0163    test nRMSE: 0.0171
```

![prune_6_unique_after_network](figures/editorial/prune_6_unique_after_network.png)

*Same figure in the other theme: [modern](figures/modern/prune_6_unique_after_network.png).*

Caveats of this figure:

- Synthetic target exp(sin(pi x1) + x2^2) + 0.3 x3, x4 irrelevant; 1500 uniform points, no noise. One model, seed 0: an illustration, not a validation.

![prune_6_unique_after_xedges](figures/editorial/prune_6_unique_after_xedges.png)

*Same figure in the other theme: [modern](figures/modern/prune_6_unique_after_xedges.png).*

Caveats of this figure:

- Synthetic target exp(sin(pi x1) + x2^2) + 0.3 x3, x4 irrelevant; 1500 uniform points, no noise. One model, seed 0: an illustration, not a validation.

The network has 8 edges instead of 20, and it is as accurate as the tolerance allows. But look at what it found.
We built the target with one node for `x1` and `x2` and one node for `x3`. The network did something else: both
hidden nodes mix `x1` and `x2`, and `x3` enters the first one. Within the accuracy of the copy (1.6%), the same
function is written in a different way. This is exactly what "not determined" warns about: outside the proved
regime, do not read the edges as *the* structure of the function.

The numbers behind the label are in `upath.result`:

```python
r = upath.result
print("label:           ", r["label"])
print("inputs, width:   ", r["n_inputs"], r["width"], f"  (regime: {r['regime']})")
print("agreement:       ", f"{r['agreement']:.4f}   (distance between the restarts; small means the same network)")
print("restart errors:  ", [round(e, 4) for e in r["restart_errors"]])
print("not quadratic:   ", [round(v, 3) for v in r["hypotheses"]["not_quadratic"]], "  (distance of each outer edge from a parabola)")
```

Output:

```text
label:            not determined: n = 3 inputs and m = 2 nodes are outside the proved regime (sharp-failure)
inputs, width:    3 2   (regime: sharp-failure)
agreement:        0.0006   (distance between the restarts; small means the same network)
restart errors:   [0.0164, 0.0156]
not quadratic:    [0.092, 0.015]   (distance of each outer edge from a parabola)
```

Note the agreement: the two restarts found the same network (distance 0.0006). Yet that network is not the one
we built the target with. So agreement between restarts alone does not show that a network is unique. This is
why the label also needs the regime `n >= 2m`.

### A case that reaches the unique regime

Take away the term in `x3`: the target `exp(sin(pi*x1) + x2**2)` needs one hidden node only. We again train a
network that is too large, `[3, 3, 1]`, with one input that does nothing.

```python
g = torch.Generator().manual_seed(1)
X2 = torch.rand(1500, 3, generator=g) * 2 - 1
y2 = torch.exp(torch.sin(np.pi * X2[:, 0]) + X2[:, 1] ** 2)
box2 = (-torch.ones(3), torch.ones(3))
model2 = ks.KAN([3, 3, 1], K=8, seed=0, domain=box2)
ks.fit(model2, X2, y2, steps=2500, support=box2)

student2, upath2 = ks.prune_to_unique(model2, X2, y2, tol=0.05, seeds=(0, 1), steps=1500)
print(upath2.summary())
print("agreement between the restarts:", f"{upath2.result['agreement']:.6f}")
```

Output:

```text
step  edges nodes inputs   step    total    bound    error  action
   0     12   [3]      3  0.0000   0.0000   0.0000   0.0130  start: starting network
   1      9   [3]      2  0.0016   0.0016   0.0016   0.0131  input: removed input x3
   2      3   [1]      2  0.0194   0.0195   0.0210   0.0184  distill: width 1: accepted
stopped: unique regime, restarts agree
  ! independence (H3) is reported, not used in the label: the measure did not decide H3 on trained networks
agreement between the restarts: 0.000001
```

One input is removed, one hidden node is enough, and the label is **unique regime, restarts agree**. The price:
the error on the data goes from 0.013 to 0.018, inside the tolerance we asked for. The network before and after:

```python
note2 = ["Synthetic target exp(sin(pi x1) + x2^2), x3 irrelevant; 1500 uniform points, no noise. One model, seed 0: "
         "an illustration, not a validation."]
names2 = ["x1", "x2", "x3"]
draw(model2, X2, names2, "prune_7_case2_before", note2)
kept2 = upath2.result["kept_inputs"]
draw(student2, X2[:, kept2], [names2[i] for i in kept2], "prune_8_case2_after", note2)
viz.render(viz.plot_prune_path, upath2, stem="figures/prune_9_case2_path", formats=("png",), dpi=200, caveats=note2)
```

![prune_7_case2_before_network](figures/editorial/prune_7_case2_before_network.png)

*Same figure in the other theme: [modern](figures/modern/prune_7_case2_before_network.png).*

Caveats of this figure:

- Synthetic target exp(sin(pi x1) + x2^2), x3 irrelevant; 1500 uniform points, no noise. One model, seed 0: an illustration, not a validation.

![prune_7_case2_before_xedges](figures/editorial/prune_7_case2_before_xedges.png)

*Same figure in the other theme: [modern](figures/modern/prune_7_case2_before_xedges.png).*

Caveats of this figure:

- Synthetic target exp(sin(pi x1) + x2^2), x3 irrelevant; 1500 uniform points, no noise. One model, seed 0: an illustration, not a validation.

![prune_8_case2_after_network](figures/editorial/prune_8_case2_after_network.png)

*Same figure in the other theme: [modern](figures/modern/prune_8_case2_after_network.png).*

Caveats of this figure:

- Synthetic target exp(sin(pi x1) + x2^2), x3 irrelevant; 1500 uniform points, no noise. One model, seed 0: an illustration, not a validation.

![prune_8_case2_after_xedges](figures/editorial/prune_8_case2_after_xedges.png)

*Same figure in the other theme: [modern](figures/modern/prune_8_case2_after_xedges.png).*

Caveats of this figure:

- Synthetic target exp(sin(pi x1) + x2^2), x3 irrelevant; 1500 uniform points, no noise. One model, seed 0: an illustration, not a validation.

![prune_9_case2_path](figures/editorial/prune_9_case2_path.png)

*Same figure in the other theme: [modern](figures/modern/prune_9_case2_path.png).*

Caveats of this figure:

- Synthetic target exp(sin(pi x1) + x2^2), x3 irrelevant; 1500 uniform points, no noise. One model, seed 0: an illustration, not a validation.

The figures are, in this order: the network and its edges before; the network and its edges after; the path.
After the pruning you can read the answer directly: a sine on `x1`, a parabola on `x2`, an exponential on top.
Twelve edges became three.

## All the figures and numbers in one call

`viz.render_prune` writes every figure of a run (path, costs, network and edges before and after) in both
themes, with data and caveats files, and a table of the descriptive numbers. `viz.parameters_markdown` gives
that table as text:

```python
print(viz.parameters_markdown(path).split("| step |")[0].strip())
```

Output:

```text
# Pruning run: descriptive parameters

| | before | after |
|---|---|---|
| widths | [4, 4, 1] | [4, 4, 1] |
| edges | 20 | 12 |
| hidden nodes in use | [4] | [4] |
| inputs in use | 4 | 3 |
| coefficients of present edges | 160 | 96 |
| biases | 5 | 5 |
| RMSE on the data / sd(y) | 0.01181 | 0.01153 |

| quantity | value |
|---|---|
| change of the function, measured: RMS(f - f0) / sd(f0) | 0.009014 |
| bound on the change (sum of the accepted steps) | 0.02646 |
| largest single step | 0.00529 |
| error after / error before | 0.976 |
| steps (accepted) | 8 (8) |
| edges removed | 8 |
| fraction of edges kept | 0.6 |
| fraction of coefficients kept | 0.6 |
| stopped because | next removal (layer 0: x2 -> node 2 of layer 1) gives total_change 0.0768 > tol = 0.05 |

Settings: kind = prune, tol = 0.05, max_error_increase = None, refit_steps = 100, batch = 1, max_steps = None, rows = 1500, data = True
```

## Which one should I use?

- You want a lighter network for prediction, or a cleaner picture: `ks.prune`. Check the error on rows that were
  not used for training.
- You want to interpret the edges and say that they are the only possible ones: `ks.prune_to_unique`, and
  report the label as it is.

## Limits

- Everything on this page is one function, one seed, no noise. It shows how the tools work. It does not show how
  well they work in general.
- The changes are measured on the rows you give. They are not errors on new data.
- `ks.prune` is greedy: the result depends on the order of removal and on the refits. It is not the smallest
  possible network.
- The tolerances (`tol`, `agree_tol`, `hypothesis_tol`) are not calibrated. Look at the path, not only at the label.
- `prune_to_unique` works for one output and one hidden layer in the result. A hidden node that carries less than
  about 1% of the signal can be lost within the tolerance.
- "Unique regime, restarts agree" is evidence under these tolerances. It is not a proof for your network: the
  theorem is about exact networks, and a trained network is approximate.
- The theorem is from a manuscript that is not yet published.

Back to the [index](README.md).
