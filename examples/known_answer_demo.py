"""kanscope v0.1 demo: canonical gauge, seed stability and identifiability on a known target.

Target: f(x) = exp(g(x)), g = sin(pi x1) + x2^2, x3 irrelevant; x ~ U(-1,1)^3, noiseless.
Validation (nothing fitted to the answer): for the true-width model [3,1,1], the canonical
hidden node must equal the standardised g up to the fit error, i.e. Corr(h, g) -> 1.
Comparison: the over-wide model [3,3,1].

Usage: PYTHONPATH=src python3 src/examples/v01_demo.py OUTDIR
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import torch

import kanscope as kl
from kanscope import viz

torch.set_default_dtype(torch.float64)


def main(outdir, seeds=(0, 1, 2, 3, 4), steps=3000):
    outdir = Path(outdir)
    rng = np.random.default_rng(0)
    X = torch.tensor(rng.uniform(-1, 1, (3000, 3)))
    Xt = torch.tensor(rng.uniform(-1, 1, (2000, 3)))
    g = lambda Z: torch.sin(np.pi * Z[:, 0]) + Z[:, 1] ** 2
    y, yt = torch.exp(g(X)), torch.exp(g(Xt))
    summary = {"target": "exp(sin(pi x1) + x2^2), x3 irrelevant", "N_train": 3000, "N_test": 2000,
               "basis": "legendre", "K": 8, "steps": steps, "seeds": list(seeds), "runs": {}}
    models = {}
    for widths in ([3, 1, 1], [3, 3, 1]):
        key = str(widths)
        ms, rows = [], []
        for s in seeds:
            m = kl.KAN(widths, basis="legendre", K=8, seed=s)
            ck = outdir / "models" / f"w{'-'.join(map(str, widths))}_seed{s}.pt"
            if ck.exists():                                   # cache: never retrain an existing run
                m.load_state_dict(torch.load(ck))
            else:
                kl.fit(m, X, y, steps=steps, lr=1e-2)
                ck.parent.mkdir(parents=True, exist_ok=True)
                torch.save(m.state_dict(), ck)
            with torch.no_grad():
                rmse = float(((m(Xt)[:, 0] - yt) ** 2).mean().sqrt())
            c, rep = kl.canonicalize(m, X)
            with torch.no_grad():
                h = c.activations(X)[1]
                gc = g(X) - g(X).mean()
                corr_g = [float(torch.corrcoef(torch.stack([h[:, j], gc]))[0, 1]) for j in range(h.shape[1])]
            idf = kl.local_rank(m, X)
            rows.append({"seed": s, "rmse_test": rmse, "corr_h_g": corr_g, "canon_clean": rep.clean,
                         "jac_excess": idf["excess"], "jac_gap": idf["gap"],
                         "clamped": idf["max_clamped_fraction"]})
            ms.append(m)
            print(key, rows[-1], flush=True)
        st = kl.stability(ms, X)
        print(st.summary(), flush=True)
        summary["runs"][key] = {"per_seed": rows, "stability": {
            "importance_mean": st.importance_mean.tolist(), "importance_std": st.importance_std.tolist(),
            "importance_cosine": st.importance_cosine,
            "node_match_corr": [c.tolist() for c in st.node_match_corr],
            "share_std_max": [float(s.max()) for s in st.share_std]}}
        models[key] = ms
    outdir.mkdir(parents=True, exist_ok=True)
    p = outdir / "summary.json"
    k = 2
    while p.exists():
        p = outdir / f"summary_v{k}.json"; k += 1
    p.write_text(json.dumps(summary, indent=1))
    print("wrote", p)

    caveats_common = [
        "Synthetic benchmark with known answer: f = exp(sin(pi x1) + x2^2), x3 irrelevant; U(-1,1)^3, noiseless, "
        "N_train = 3000.",
        "Legendre KAN, K = 8, Adam 3000 steps, hidden domains refreshed (approximate refit) during the first half.",
        "Canonical gauge: zero-mean edges, standardised hidden nodes, sign by Corr(h, f) > 0, nodes ordered by "
        "downstream variance; shares s_ji are gauge-invariant.",
        "Seed shown: 0 of 5. Per-seed RMSE, Corr(h, g) and stability metrics in summary.json.",
    ]
    for key, ms in models.items():
        c, _ = kl.canonicalize(ms[0], X)
        specs = viz.layer_edges(c, X)
        r0 = summary["runs"][key]["per_seed"][0]
        cav = caveats_common + [f"Architecture {key}; seed 0 test RMSE = {r0['rmse_test']:.3e}; "
                                f"Corr(h_j, g) = {[round(v, 4) for v in r0['corr_h_g']]}."]
        name = "w" + "-".join(str(w) for w in json.loads(key))
        viz.render(viz.plot_edges, specs, stem=outdir / f"edges_canonical_{name}", caveats=cav,
                   title=f"Canonical KAN edges {key} (benchmark)")
        viz.render(viz.plot_network, specs, stem=outdir / f"network_canonical_{name}", caveats=cav,
                   plot_kwargs={"layer_names": ["input", "hidden", "output"]},
                   title=f"Canonical KAN network {key} (benchmark)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/v01-demo-2026-11-29")
