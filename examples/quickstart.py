"""kanscope quick start: train a small KAN on a known function and inspect it."""
import numpy as np
import torch

import kanscope as ks

torch.set_default_dtype(torch.float64)
torch.manual_seed(0)

# data: y = exp(sin(pi x1) + x2^2), x3 is irrelevant
X = torch.rand(2000, 3) * 2 - 1
y = torch.exp(torch.sin(np.pi * X[:, 0]) + X[:, 1] ** 2)
box = (-torch.ones(3), torch.ones(3))

model = ks.KAN([3, 1, 1], K=8, seed=0, domain=box)
ks.fit(model, X, y, steps=3000, support=box)

# 1. is the explanation determined by the data?  (0 excess = locally identifiable up to gauge)
report = ks.local_identifiability(model, X)
print(report.summary())

# 2. exact Sobol indices of the model (uniform inputs on the box)
print(ks.sobol(model).summary(["x1", "x2", "x3"]))

# 3. symbolic form of every edge, with posterior probabilities
lp, forms = ks.symbolic_posterior(model, X, y)
for edge in forms.values():
    print(edge.summary(top=2))
