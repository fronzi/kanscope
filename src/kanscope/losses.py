"""Losses for probabilistic forecasts. Pass one as ``fit(loss=...)``; the default (None) is the squared error.

A loss maps (prediction (N, n_out), target (N, 1)) to a scalar. Gauge moves leave the prediction unchanged, so every loss is gauge invariant."""

from __future__ import annotations

import math

import torch


def monotone(pred):
    """Non-crossing quantiles from raw outputs: first column, then positive increments softplus(column k)."""
    return torch.cat([pred[:, :1], pred[:, :1] + torch.cumsum(torch.nn.functional.softplus(pred[:, 1:]), 1)], 1)


def pinball(quantiles, monotone_outputs: bool = False):
    """Quantile loss; output k of the model is the quantile of level quantiles[k] (increasing levels).
    monotone_outputs=False: quantiles may cross, check ``crossing_fraction``. True: the loss is applied to
    ``monotone(model(x))``, which cannot cross; use the same transform when predicting."""
    q = torch.as_tensor(quantiles, dtype=torch.get_default_dtype()).reshape(1, -1)

    def loss(pred, y):
        if monotone_outputs:
            pred = monotone(pred)
        e = y - pred
        return torch.maximum(q.to(pred.dtype) * e, (q.to(pred.dtype) - 1) * e).mean()
    return loss


def gaussian_params(pred):
    """(mean, sd) of the predictive Gaussian from a two-output model: sd = softplus(output 2) + 1e-6."""
    return pred[:, :1], torch.nn.functional.softplus(pred[:, 1:2]) + 1e-6


def gaussian_crps(pred, y):
    """Mean CRPS of N(mean, sd^2) (closed form of Gneiting et al. 2005, as used in EMOS), same units as y."""
    mu, sd = gaussian_params(pred)
    z = (y - mu) / sd
    cdf = 0.5 * (1 + torch.erf(z / math.sqrt(2)))
    pdf = torch.exp(-0.5 * z ** 2) / math.sqrt(2 * math.pi)
    return (sd * (z * (2 * cdf - 1) + 2 * pdf - 1 / math.sqrt(math.pi))).mean()


@torch.no_grad()
def crossing_fraction(pred):
    """Fraction of rows where the predicted quantiles (columns in increasing level) are not increasing."""
    return float((pred[:, 1:] < pred[:, :-1]).any(1).to(pred.dtype).mean())


@torch.no_grad()
def spread_factor(pred, y):
    """Factor s that minimises the mean CRPS of N(mean, (s sd)^2) on held-out (pred, y): one-parameter recalibration.
    It corrects a spread that is too small or too large everywhere; it does not correct an error that depends on x."""
    from scipy.optimize import minimize_scalar
    y = y[:, None] if y.ndim == 1 else y
    mu, sd = gaussian_params(pred)

    def crps(logs):
        s = sd * math.exp(logs)
        z = (y - mu) / s
        cdf = 0.5 * (1 + torch.erf(z / math.sqrt(2)))
        pdf = torch.exp(-0.5 * z ** 2) / math.sqrt(2 * math.pi)
        return float((s * (z * (2 * cdf - 1) + 2 * pdf - 1 / math.sqrt(math.pi))).mean())
    return float(math.exp(minimize_scalar(crps, bounds=(math.log(0.05), math.log(20.0)), method="bounded").x))
