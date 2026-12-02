"""Resampling for dependent data (time series of forecasts): block bootstrap and purged blocked cross-validation. numpy only."""

from __future__ import annotations

import numpy as np


def block_ids(index, block: int = 7):
    """Block id per row. index: number of rows (consecutive blocks of ``block`` rows) or an array of times in days
    (blocks of ``block`` days counted from the first; gaps in time are respected)."""
    if np.isscalar(index):
        return np.arange(int(index)) // block
    t = np.asarray(index, dtype=float)
    return ((t - t.min()) // block).astype(int)


def block_bootstrap(blocks, rng):
    """Row indices of one resample: whole blocks drawn with replacement until the original length is reached."""
    blocks = np.asarray(blocks)
    ub = np.unique(blocks)
    rows = {b: np.flatnonzero(blocks == b) for b in ub}
    out, n, m = [], len(blocks), 0
    while m < n:
        out.append(rows[ub[rng.integers(len(ub))]])
        m += len(out[-1])
    return np.concatenate(out)[:n]


def blocked_folds(n: int, k: int = 5, purge: int = 0):
    """k contiguous folds in row order. ``purge`` rows on each side of the held-out part are dropped from training,
    so that autocorrelation does not leak. Returns a list of (train indices, test indices)."""
    edges = np.linspace(0, n, k + 1).astype(int)
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        out.append((np.r_[np.arange(0, max(0, a - purge)), np.arange(min(n, b + purge), n)], np.arange(a, b)))
    return out
