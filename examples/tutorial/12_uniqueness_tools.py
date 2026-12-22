# %% md
# # 12. Uniqueness: what is proved, and how to check a network
#
# Chapter 11 used `prune_to_unique`, which does everything in one call. This chapter shows the tools it is made of,
# one at a time. They are in the pre-release only (`pip install --pre kanscope`), and they are experimental.
#
# The question is: **is this network the only way to write its function?** Chapter 2 removed the easy part of the
# freedom (the gauge). What is left is the hard part: two networks that are not gauge copies of each other and still
# compute the same function.
#
# ## What is proved, from the widths alone
#
# For networks with one hidden layer and one output, `[n, m, 1]`, there is a theorem (Fronzi and Stampfl, manuscript
# not yet published). `uniqueness_regime` reads the widths and says which case applies. It does not look at a model.
# %%
import numpy as np
import torch
import kanscope as ks

torch.set_default_dtype(torch.float64)

print(f"{'widths':12s} {'regime':16s} {'unique':7s} width determined")
for widths in ([2, 1, 1], [3, 1, 1], [4, 2, 1], [3, 2, 1], [6, 3, 1], [5, 3, 1]):
    r = ks.uniqueness_regime(widths)
    print(f"{str(widths):12s} {r.regime:16s} {str(r.unique):7s} {r.width_determined}")
print()
print(ks.uniqueness_regime([4, 2, 1]).statement)
# %% md
# The rule: with one hidden node the network is always in a unique regime. With `m` hidden nodes you need at least
# `2m` inputs. Below that number there are counterexamples, so nothing can be promised.
#
# "Unique" here means: unique apart from the gauge, **if the hypotheses of the theorem hold**. The next tool reads
# the hypotheses on a trained network.
#
# ## The hypotheses, on a trained network
#
# We train a network with one hidden node on a target that needs one: `exp(sin(pi*x1) + x2**2)`, with a third input
# that does nothing.
# %%
g = torch.Generator().manual_seed(0)
X = torch.rand(1500, 3, generator=g) * 2 - 1

def target(X):
    return torch.exp(torch.sin(np.pi * X[:, 0]) + X[:, 1] ** 2)

y = target(X)
box = (-torch.ones(3), torch.ones(3))
model = ks.KAN([3, 1, 1], K=8, seed=0, domain=box)
ks.fit(model, X, y, steps=1500, support=box)

hyp = ks.check_hypotheses(model, X)
print(hyp.summary())
# %% md
# How to read it. Every number is a distance: zero means that the hypothesis fails.
#
# - **analytic setting**: the theorem needs smooth edges and no clipped data. True here.
# - **H2**: no outer function may be a parabola. The number is the distance from the nearest parabola.
# - **H2'**: no outer function may be a straight line (a weaker condition, used for the width).
# - **H3**: the inner functions of each input must be independent. This measure did not decide H3 on trained
#   networks in our tests, so read it with care.
# - the last line puts the pieces together.
#
# The tolerance (0.001) is a convention. It is not calibrated: read the numbers, not only True and False.
#
# ## How many hidden nodes does a function need?
#
# `detect_width` answers from the function itself, without training anything. It looks at the mixed second
# derivatives: for a network with `m` hidden nodes, a certain table of these derivatives has rank at most `m`.
#
# First on a function we know exactly. It is the sum of two terms, so it needs two hidden nodes:
# %%
def two_nodes(A):
    return torch.exp(torch.sin(np.pi * A[:, 0]) + A[:, 1] ** 2) + torch.tanh(A[:, 2] + A[:, 3] ** 2)

X4 = torch.rand(200, 4, generator=g) * 2 - 1
width = ks.detect_width(two_nodes, X4)
print(width.summary())
# %% md
# It finds 2, and it adds a warning: with 4 inputs the tables are 2 by 2, so they could never show more than 2.
# The answer is a **lower bound**. To see a width `m` you need at least `2m` inputs, the same number as in the
# theorem.
#
# The table of derivatives is available too, if you want to look at it:
# %%
H = ks.mixed_hessian(two_nodes, X4[:3])
np.set_printoptions(precision=3, suppress=True, linewidth=120)
print("shape:", tuple(H.shape), "  (rows of X, inputs, inputs)")
print(H[0].numpy())
# %% md
# The entries that mix `x1` or `x2` with `x3` or `x4` are zero: the two terms of the function share no input.
#
# On a **trained** network the same tool is less reliable. In our tests it missed hidden nodes that carry little
# signal. This is why `prune_to_unique` reports the rank as a diagnostic and decides the width by trying it.
#
# ## Rebuild a network with a chosen width
#
# `distill` builds a new network `[n, m, 1]` that copies a function: its values and its slopes. The nodes of the old
# network are not reused. We train a network that is too wide (3 hidden nodes) and distil it to one node, from
# three random starts.
# %%
wide = ks.KAN([3, 3, 1], K=8, seed=0, domain=box)
ks.fit(wide, X, y, steps=1500, support=box)

student, report = ks.distill(wide, 1, X, seeds=(0, 1, 2), steps=1000, support=box)
print(report.summary())
# %% md
# The value error is the distance between the copy and the wide network, relative to the spread of the function.
#
# Now the check that matters. If the regime is unique, the three starts must give the **same** network after
# canonicalisation. `basins` (chapter 5) measures exactly this.
# %%
basin_report = ks.basins(report.students, X)
print(basin_report.summary())
# %% md
# One basin: the three starts agree. Together with the regime (`one-node`) and the hypotheses above, this is the
# evidence that `prune_to_unique` collects for you and turns into a label.
#
# ## Limits
#
# - The theorem is about exact networks. A trained network is approximate, and the known stability constants are
#   too large to use. Agreement between restarts is evidence, not a proof.
# - The theorem covers one hidden layer and one output.
# - Tolerances are conventions, not calibrated values.
# - The theorem is from a manuscript that is not yet published.
