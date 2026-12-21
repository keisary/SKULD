"""Baselines for SKULD heads: base rate, GARCH(1,1)-t vol, constant excursion quantiles."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats

QUANTILE_LEVELS: list[float] = [0.05, 0.25, 0.5, 0.75, 0.95]


def samples_from_quantiles(q: np.ndarray, levels: list[float], n_samples: int = 201) -> np.ndarray:
    """Turn a quantile matrix q (N, L) into pseudo-samples (N, n_samples) by inverse-CDF interpolation.

    Tail extrapolation is linear with the end slopes, clipped so extreme extrapolations stay sane.
    """
    q = np.asarray(q, dtype="float64")
    if q.ndim == 1:
        q = q[None, :]
    n, m = q.shape
    u = (np.arange(n_samples) + 0.5) / n_samples
    lv = np.asarray(levels, dtype="float64")
    out = np.empty((n, n_samples), dtype="float64")
    for i in range(n):
        row = q[i]
        # clip non-monotone numerical noise
        row = np.maximum.accumulate(row)
        out[i] = np.interp(u, lv, row)
        # crude linear tails using end slopes
        lo_slope = (row[1] - row[0]) / max(lv[1] - lv[0], 1e-9)
        hi_slope = (row[-1] - row[-2]) / max(lv[-1] - lv[-2], 1e-9)
        left = u < lv[0]
        right = u > lv[-1]
        if left.any():
            out[i, left] = row[0] + lo_slope * (u[left] - lv[0])
        if right.any():
            out[i, right] = row[-1] + hi_slope * (u[right] - lv[-1])
    return out


def student_t_quantiles(scale: np.ndarray, nu: float, levels: list[float]) -> np.ndarray:
    """Quantiles of a zero-mean Student-t with unit-variance scaling `scale` -> (N, L)."""
    scale = np.asarray(scale, dtype="float64")
    lv = np.asarray(levels, dtype="float64")
    z = stats.t.ppf(lv, df=nu)  # unit variance t quantiles (arch parametrisation)
    return scale[:, None] * z[None, :]


def garch_sigma_path(train_r: np.ndarray, test_r: np.ndarray) -> tuple[np.ndarray, float]:
    """Fit GARCH(1,1)-t on train log-returns, return one-step sigma forecast for each test row (+ nu).

    Uses the fitted recursion with realized test returns (filtering, not re-estimation).
    Returns (sigma_test, nu). Falls back to a rolling std when the fit fails.
    """
    from arch import arch_model

    train_r = np.asarray(train_r, dtype="float64")
    test_r = np.asarray(test_r, dtype="float64")
    train_r = train_r[np.isfinite(train_r)]
    if len(train_r) < 200:
        s = np.nanstd(train_r) if len(train_r) else np.nan
        return np.full(len(test_r), s), 8.0
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            am = arch_model(train_r * 100.0, mean="Zero", vol="Garch", p=1, q=1, dist="t")
            res = am.fit(disp="off", show_warning=False)
        p = res.params
        omega = float(p["omega"])
        alpha = float(p["alpha[1]"])
        beta = float(p["beta[1]"])
        nu = float(p["nu"])
        if not (np.isfinite(omega) and np.isfinite(alpha) and np.isfinite(beta) and np.isfinite(nu)):
            raise ValueError("non-finite GARCH params")
        nu = float(min(max(nu, 2.5), 60.0))
        # arch >= 8 returns conditional_volatility as a plain ndarray (no .iloc); v7 returns a Series.
        cond = np.asarray(res.conditional_volatility, dtype="float64")
        prev_var = float(cond[-1]) ** 2
        prev_r = float(train_r[-1]) * 100.0
        sig = np.empty(len(test_r), dtype="float64")
        for i, r in enumerate(test_r * 100.0):
            var_i = omega + alpha * prev_r * prev_r + beta * prev_var
            sig[i] = np.sqrt(max(var_i, 1e-12)) / 100.0  # back to raw units
            prev_var = var_i
            prev_r = r
        return sig, nu
    except Exception:
        s = float(np.std(train_r))
        return np.full(len(test_r), s), 8.0
