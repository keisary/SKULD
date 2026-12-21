"""Evaluation metrics and statistical tests for SKULD forecasts.

Pure numpy/scipy functions (no state). All inputs are NaN-free float arrays.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
from scipy.stats import kurtosis, norm, rankdata, skew

__all__ = [
    "pinball",
    "crps_from_samples",
    "coverage",
    "pit_values",
    "brier",
    "log_loss_metric",
    "roc_auc",
    "ece",
    "dm_test",
    "psr",
    "deflated_sharpe_ratio",
    "block_bootstrap_ci",
]


def pinball(y, q, alpha):
    """Mean pinball (quantile) loss at quantile level ``alpha``."""
    y_arr = np.asarray(y, dtype=float)
    q_arr = np.asarray(q, dtype=float)
    diff = y_arr - q_arr
    loss = np.maximum(alpha * diff, (alpha - 1.0) * diff)
    return float(np.mean(loss))


def _as_k_by_n(samples, n_obs: int) -> np.ndarray:
    """Return samples as shape (K, N), accepting both (K, N) and (N, K).

    The contract shape (K, N) takes precedence when the array is square.
    A 1-D array is read as K draws for a single observation, or as one point
    forecast per observation when its length matches ``n_obs``.
    """
    s = np.asarray(samples, dtype=float)
    if s.size == 0:
        raise ValueError("samples must not be empty")
    if s.ndim == 1:
        if n_obs == 1:
            return s[:, None]
        if s.shape[0] == n_obs:
            return s[None, :]
        raise ValueError(f"1-D samples of length {s.shape[0]} do not match y of length {n_obs}")
    if s.ndim != 2:
        raise ValueError("samples must be 1-D or 2-D")
    if s.shape[1] == n_obs:
        return s
    if s.shape[0] == n_obs:
        return s.T
    raise ValueError(f"samples shape {s.shape} is incompatible with y of length {n_obs}")


def crps_from_samples(y, samples):
    """Mean CRPS using the energy form E|X-y| - 0.5*E|X-X'|.

    ``samples`` may be shaped (K, N) (contract) or (N, K) (brief), or 1-D.
    """
    y_arr = np.asarray(y, dtype=float)
    y_flat = np.atleast_1d(y_arr).ravel()
    s = _as_k_by_n(samples, y_flat.size)
    k = s.shape[0]
    s_sorted = np.sort(s, axis=0)
    # 0.5*E|X-X'| = sum_j (2j + 1 - K) * x_(j) / K^2 for 0-indexed sorted x.
    weights = (2.0 * np.arange(k, dtype=float) + 1.0 - k) / (k * k)
    half_spread = weights @ s_sorted
    mean_abs = np.mean(np.abs(s - y_flat[None, :]), axis=0)
    per_obs = np.maximum(mean_abs - half_spread, 0.0)
    return float(np.mean(per_obs))


def coverage(y, lo, hi):
    """Empirical fraction of ``y`` inside the inclusive interval [lo, hi]."""
    y_arr, lo_arr, hi_arr = np.broadcast_arrays(
        np.asarray(y, dtype=float), np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
    )
    inside = (y_arr >= lo_arr) & (y_arr <= hi_arr)
    return float(np.mean(inside))


def pit_values(y, samples):
    """PIT per observation: fraction of samples strictly below y."""
    y_flat = np.atleast_1d(np.asarray(y, dtype=float)).ravel()
    s = _as_k_by_n(samples, y_flat.size)
    return np.mean(s < y_flat[None, :], axis=0).astype(float)


def brier(y, p):
    """Mean Brier score for binary labels y in {0, 1} and probabilities p."""
    y_arr, p_arr = np.broadcast_arrays(np.asarray(y, dtype=float), np.asarray(p, dtype=float))
    return float(np.mean((p_arr - y_arr) ** 2))


def log_loss_metric(y, p):
    """Mean binary log loss with p clipped to [1e-12, 1 - 1e-12]."""
    y_arr, p_arr = np.broadcast_arrays(np.asarray(y, dtype=float), np.asarray(p, dtype=float))
    pc = np.clip(p_arr, 1e-12, 1.0 - 1e-12)
    return float(-np.mean(y_arr * np.log(pc) + (1.0 - y_arr) * np.log(1.0 - pc)))


def roc_auc(y, p):
    """ROC AUC for binary labels y in {0, 1} and scores/probabilities p (rank-based)."""
    y_arr, p_arr = np.broadcast_arrays(np.asarray(y, dtype=float), np.asarray(p, dtype=float))
    yf = y_arr.ravel()
    pf = p_arr.ravel()
    n1 = float(np.sum(yf == 1.0))
    n0 = float(np.sum(yf == 0.0))
    if n1 == 0.0 or n0 == 0.0:
        return float("nan")
    r = rankdata(pf)
    u = float(r[yf == 1.0].sum() - n1 * (n1 + 1.0) / 2.0)
    return u / (n1 * n0)


def ece(y, p, n_bins=10):
    """Expected calibration error with equal-width bins over [0, 1]."""
    n_bins = int(n_bins)
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    y_arr, p_arr = np.broadcast_arrays(np.asarray(y, dtype=float), np.asarray(p, dtype=float))
    yf = y_arr.ravel()
    pf = p_arr.ravel()
    n = yf.size
    if n == 0:
        return 0.0
    idx = np.clip(np.floor(pf * n_bins).astype(np.int64), 0, n_bins - 1)
    counts = np.bincount(idx, minlength=n_bins).astype(float)
    sum_p = np.bincount(idx, weights=pf, minlength=n_bins)
    sum_y = np.bincount(idx, weights=yf, minlength=n_bins)
    nonempty = counts > 0
    # count/n * |mean p - mean y| summed over bins == sum |sum_p - sum_y| / n.
    return float(np.sum(np.abs(sum_p[nonempty] - sum_y[nonempty])) / n)


def dm_test(loss_a, loss_b, h=1):
    """Diebold-Mariano two-sided test with Newey-West HAC (lag = h - 1).

    d = loss_a - loss_b; H0: E[d] = 0. A positive statistic means loss_a > loss_b.
    Returns (stat, p_value) using the normal approximation.
    """
    a = np.asarray(loss_a, dtype=float).ravel()
    b = np.asarray(loss_b, dtype=float).ravel()
    if a.shape != b.shape:
        raise ValueError("loss_a and loss_b must have the same length")
    n = a.size
    if n < 2:
        raise ValueError("need at least two observations")
    h = int(h)
    if h < 1:
        raise ValueError("h must be >= 1")
    d = a - b
    dbar = float(np.mean(d))
    dc = d - dbar
    var = float(np.dot(dc, dc) / n)
    lag = h - 1
    for k in range(1, lag + 1):
        if k >= n:
            break
        gamma_k = float(np.dot(dc[k:], dc[:-k]) / n)
        var += 2.0 * (1.0 - k / (lag + 1.0)) * gamma_k
    if not np.isfinite(var) or var <= 0.0:
        if dbar == 0.0:
            return 0.0, 1.0
        return float(math.copysign(math.inf, dbar)), 0.0
    stat = dbar / math.sqrt(var / n)
    p_value = float(2.0 * norm.sf(abs(stat)))
    return float(stat), p_value


def psr(returns, sr_bench=0.0):
    """Probabilistic Sharpe ratio (Bailey & Lopez de Prado, 2012).

    SR is the per-period mean/std(ddof=1). Returns 0.0 when n < 3 or std == 0.
    """
    r = np.asarray(returns, dtype=float).ravel()
    n = r.size
    if n < 3:
        return 0.0
    if np.ptp(r) == 0.0:
        return 0.0
    sd = float(np.std(r, ddof=1))
    if sd == 0.0 or not np.isfinite(sd):
        return 0.0
    sr = float(np.mean(r)) / sd
    g3 = float(skew(r))
    g4 = float(kurtosis(r, fisher=False))
    denom = 1.0 - g3 * sr + 0.25 * (g4 - 1.0) * sr * sr
    if denom <= 0.0 or not np.isfinite(denom):
        return float("nan")
    z = (sr - float(sr_bench)) * math.sqrt(n - 1.0) / math.sqrt(denom)
    return float(norm.cdf(z))


def deflated_sharpe_ratio(returns, n_trials):
    """Deflated Sharpe ratio: PSR with E[max SR] under the null as benchmark."""
    r = np.asarray(returns, dtype=float).ravel()
    n = r.size
    if n < 3:
        return 0.0
    n_trials = int(n_trials)
    if n_trials < 1:
        raise ValueError("n_trials must be >= 1")
    if n_trials == 1:
        sr_bench = 0.0
    else:
        gamma = 0.5772  # Euler-Mascheroni
        n_f = float(n_trials)
        z1 = norm.ppf(1.0 - 1.0 / n_f)
        z2 = norm.ppf(1.0 - 1.0 / (n_f * math.e))
        expected_max = math.sqrt(1.0 / (n - 1.0)) * ((1.0 - gamma) * z1 + gamma * z2)
        sr_bench = float(expected_max)
    return psr(r, sr_bench=sr_bench)


def block_bootstrap_ci(x, stat: Callable = np.mean, block=20, n=2000, seed=0):
    """95% CI of ``stat(x)`` via a circular moving-block bootstrap (percentile)."""
    arr = np.asarray(x, dtype=float).ravel()
    t_len = arr.size
    if t_len == 0:
        raise ValueError("x must not be empty")
    block = int(block)
    if block < 1:
        raise ValueError("block must be >= 1")
    n = int(n)
    if n < 1:
        raise ValueError("n must be >= 1")
    block = min(block, t_len)
    n_blocks = int(math.ceil(t_len / block))
    rng = np.random.default_rng(seed)
    offsets = np.arange(block)
    stats = np.empty(n, dtype=float)
    for i in range(n):
        starts = rng.integers(0, t_len, size=n_blocks)
        idx = (starts[:, None] + offsets[None, :]).reshape(-1)[:t_len] % t_len
        stats[i] = float(stat(arr[idx]))
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return float(lo), float(hi)
