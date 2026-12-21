"""Post-hoc calibration utilities for SKULD probabilistic forecasts.

Pure numpy/scipy helpers (no state) operating on quantile forecasts:

- ``pit_from_quantiles`` / ``pit_summary``: PIT, interval coverage, KS test and pinball losses
  from a quantile grid.
- ``scale_calibrator`` / ``apply_scale``: multiplicative spread correction around the forecast
  median, fitted by minimising mean pinball loss.
- ``pit_map_calibrator`` / ``apply_pit_map``: distributional (PIT-map) recalibration
  ``Q_new(tau) = Q(G^{-1}(tau))``, where ``G`` is the CDF of the out-of-sample PIT.
- ``conformal_interval``: split-conformal additive correction of an interval's lower/upper bounds.

All inputs are expected to be finite, NaN-free float arrays. Quantile matrices are shaped
``(N, L)`` with ``L = len(levels)`` and levels in ``(0, 1)``, strictly increasing.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from scipy import stats as st

from .metrics import pinball

__all__ = [
    "apply_pit_map",
    "apply_scale",
    "conformal_interval",
    "pit_from_quantiles",
    "pit_map_calibrator",
    "pit_summary",
    "scale_calibrator",
]


def _check_levels(levels: Sequence[float]) -> np.ndarray:
    """Validate quantile levels: 1-D, strictly increasing, inside (0, 1)."""
    lv = np.asarray(levels, dtype=float)
    if lv.ndim != 1 or lv.size < 2:
        raise ValueError("levels must be a 1-D sequence with at least two entries")
    if not np.all(np.isfinite(lv)):
        raise ValueError("levels must be finite")
    if np.any(np.diff(lv) <= 0.0):
        raise ValueError("levels must be strictly increasing")
    if lv[0] <= 0.0 or lv[-1] >= 1.0:
        raise ValueError("levels must lie strictly inside (0, 1)")
    return lv


def _as_quantile_matrix(q, n_levels: int) -> np.ndarray:
    """Return ``q`` as a 2-D ``(N, L)`` float array; 1-D input is one row."""
    q_arr = np.asarray(q, dtype=float)
    if q_arr.ndim == 1:
        q_arr = q_arr[None, :]
    if q_arr.ndim != 2:
        raise ValueError("q must be 1-D (L,) or 2-D (N, L)")
    if q_arr.shape[1] != n_levels:
        raise ValueError(f"q has {q_arr.shape[1]} columns but {n_levels} levels were given")
    if q_arr.shape[0] == 0:
        raise ValueError("q must contain at least one row")
    if not np.all(np.isfinite(q_arr)):
        raise ValueError("q must be finite")
    return q_arr


def _check_y(y, n_rows: int) -> np.ndarray:
    """Return ``y`` as a finite 1-D float array of length ``n_rows``."""
    y_arr = np.asarray(y, dtype=float).ravel()
    if y_arr.size != n_rows:
        raise ValueError(f"y has length {y_arr.size} but q has {n_rows} rows")
    if not np.all(np.isfinite(y_arr)):
        raise ValueError("y must be finite")
    return y_arr


def _median_from_quantiles(Q: np.ndarray, lv: np.ndarray) -> np.ndarray:
    """Forecast median per row: q at level 0.5, linearly interpolated if absent."""
    j = int(np.argmin(np.abs(lv - 0.5)))
    if abs(float(lv[j]) - 0.5) <= 1e-12:
        return Q[:, j].astype(float, copy=True)
    k = int(np.searchsorted(lv, 0.5))
    k = min(max(k, 1), lv.size - 1)
    w = (0.5 - lv[k - 1]) / (lv[k] - lv[k - 1])
    return (1.0 - w) * Q[:, k - 1] + w * Q[:, k]


def pit_from_quantiles(y, q, levels) -> np.ndarray:
    """PIT per observation from a piecewise-linear quantile CDF.

    The CDF is the piecewise-linear interpolation of the quantile grid ``q`` at ``levels``
    (quantile crossings removed with a cumulative maximum). Values outside the outermost
    quantiles are extrapolated linearly with the end-segment slope and the result is clipped
    to ``[0, 1]``. If ``y`` equals a forecast quantile ``q[:, k]`` the PIT is exactly
    ``levels[k]``.

    Parameters
    ----------
    y : array-like, shape (N,)
        Realised values.
    q : array-like, shape (N, L) or (L,)
        Forecast quantiles; a 1-D array is treated as a single forecast row.
    levels : sequence of float
        Quantile levels of the columns of ``q``, strictly increasing in (0, 1).

    Returns
    -------
    numpy.ndarray, shape (N,)
        Probability integral transform values in ``[0, 1]``.
    """
    lv = _check_levels(levels)
    Q = _as_quantile_matrix(q, lv.size)
    y_arr = _check_y(y, Q.shape[0])
    Q = np.maximum.accumulate(Q, axis=1)

    n, L = Q.shape
    # Last level index with Q[i, j] <= y[i]; -1 when y is below the first quantile.
    idx = np.sum(Q <= y_arr[:, None], axis=1) - 1
    seg = np.clip(idx, 0, L - 2)
    rows = np.arange(n)
    q0 = Q[rows, seg]
    q1 = Q[rows, seg + 1]
    l0 = lv[seg]
    l1 = lv[seg + 1]
    width = q1 - q0
    with np.errstate(divide="ignore", invalid="ignore"):
        frac = np.where(width > 0.0, (y_arr - q0) / width, 0.0)
    pit = l0 + frac * (l1 - l0)
    return np.clip(pit, 0.0, 1.0)


def pit_summary(y, q, levels, n_bins: int = 10) -> dict:
    """Summarise probabilistic calibration of a quantile forecast sample.

    Parameters
    ----------
    y : array-like, shape (N,)
        Realised values.
    q : array-like, shape (N, L) or (L,)
        Forecast quantiles.
    levels : sequence of float
        Quantile levels of the columns of ``q``.
    n_bins : int, default 10
        Number of equal-width bins used for the PIT histogram.

    Returns
    -------
    dict
        ``n`` (int), ``levels`` (list), ``coverage`` (dict keyed ``"lo-hi"`` for every pair of
        symmetric levels ``lo + hi = 1`` with ``lo < 0.5``; each entry has ``nominal``,
        ``empirical`` and ``gap = empirical - nominal``), ``pit_hist`` (bin density, sums to 1),
        ``pit_deviation`` (total-variation distance between the PIT histogram and uniform,
        in [0, 1]), ``pit_max_bin_deviation`` (max absolute bin-density deviation),
        ``ks_stat`` / ``ks_p`` (Kolmogorov-Smirnov test of PIT against Uniform(0, 1)),
        ``pinball`` (dict level label -> mean pinball loss) and ``mean_pinball`` (average over
        levels).
    """
    lv = _check_levels(levels)
    Q = _as_quantile_matrix(q, lv.size)
    y_arr = _check_y(y, Q.shape[0])
    Q = np.maximum.accumulate(Q, axis=1)
    n_bins = int(n_bins)
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")

    n = int(y_arr.size)
    pit = pit_from_quantiles(y_arr, Q, lv)

    coverage_map: dict[str, dict[str, float]] = {}
    for i in range(lv.size):
        for j in range(lv.size - 1, i, -1):
            if abs(float(lv[i] + lv[j]) - 1.0) > 1e-9:
                continue
            nominal = float(lv[j] - lv[i])
            inside = (y_arr >= Q[:, i]) & (y_arr <= Q[:, j])
            empirical = float(np.mean(inside))
            key = f"{float(lv[i]):.2f}-{float(lv[j]):.2f}"
            coverage_map[key] = {
                "nominal": nominal,
                "empirical": empirical,
                "gap": empirical - nominal,
            }

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    counts, _ = np.histogram(pit, bins=edges)
    hist = counts.astype(float) / n
    uniform = 1.0 / n_bins
    tv = 0.5 * float(np.sum(np.abs(hist - uniform)))
    max_dev = float(np.max(np.abs(hist - uniform)))

    ks = st.kstest(pit, "uniform")
    pinball_by_level: dict[str, float] = {}
    for k in range(lv.size):
        label = f"q{round(float(lv[k]) * 100):02d}"
        pinball_by_level[label] = pinball(y_arr, Q[:, k], float(lv[k]))
    mean_pinball = float(np.mean(list(pinball_by_level.values())))

    return {
        "n": n,
        "levels": [float(v) for v in lv],
        "coverage": coverage_map,
        "pit_hist": [float(v) for v in hist],
        "pit_deviation": tv,
        "pit_max_bin_deviation": max_dev,
        "ks_stat": float(ks.statistic),
        "ks_p": float(ks.pvalue),
        "pinball": pinball_by_level,
        "mean_pinball": mean_pinball,
    }


def _extended_quantile(Q: np.ndarray, lv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extend a quantile matrix with linear-tail knots at ``tau = 0`` and ``tau = 1``.

    ``Q`` is first monotonised with a cumulative maximum. Returns ``(taus_ext, Qe)`` with
    ``taus_ext = [0, lv..., 1]`` and ``Qe = [q_lo, Q..., q_hi]`` where the outer knots
    extrapolate the end-segment slopes (same convention as ``metrics.crps_from_quantiles``
    and ``pit_from_quantiles``).
    """
    Qm = np.maximum.accumulate(Q, axis=1)
    q_lo = Qm[:, 0] - (Qm[:, 1] - Qm[:, 0]) * (lv[0] / (lv[1] - lv[0]))
    q_hi = Qm[:, -1] + (Qm[:, -1] - Qm[:, -2]) * ((1.0 - lv[-1]) / (lv[-1] - lv[-2]))
    taus_ext = np.concatenate([[0.0], lv, [1.0]])
    Qe = np.maximum.accumulate(np.column_stack([q_lo, Qm, q_hi]), axis=1)
    return taus_ext, Qe


def pit_map_calibrator(
    y, q, levels, n_grid: int = 5, min_samples: int = 500
) -> np.ndarray:
    """Fit a PIT-map recalibration on a calibration sample: empirical quantiles of the PIT.

    If ``U = F_head(y)`` has CDF ``G`` under the forecast ``Q_head``, then ``G(U)`` is uniform
    and the recalibrated quantile function is ``Q_new(tau) = Q_head(G^{-1}(tau))``. This
    function estimates ``taus_new = G^{-1}(level_k)`` for every forecast level by taking the
    empirical quantiles of the PIT values at the same levels (as in ``s14_pitmap.fit_map``).
    Pass the result to :func:`apply_pit_map` to transform a quantile grid.

    Parameters
    ----------
    y : array-like, shape (N,)
        Realised values of the calibration sample.
    q : array-like, shape (N, L) or (L,)
        Forecast quantiles on the calibration sample.
    levels : sequence of float
        Quantile levels of the columns of ``q``, strictly increasing in (0, 1).
    n_grid : int, default 5
        Number of quantile knots of the map; must equal ``len(levels)`` (5 for the standard
        five-level head, 7 for the extended tail grid).
    min_samples : int, default 500
        Below this calibration sample size the map is the identity (``levels`` returned
        unchanged), matching the guard in the research script.

    Returns
    -------
    numpy.ndarray, shape (L,)
        Non-decreasing recalibration levels ``G^{-1}(level_k)`` in ``[0, 1]``, ready for
        :func:`apply_pit_map`.
    """
    lv = _check_levels(levels)
    Q = _as_quantile_matrix(q, lv.size)
    y_arr = _check_y(y, Q.shape[0])
    n_grid = int(n_grid)
    if n_grid != lv.size:
        raise ValueError(f"n_grid ({n_grid}) must equal the number of forecast levels ({lv.size})")
    if y_arr.size < int(min_samples):
        return lv.copy()
    pit = pit_from_quantiles(y_arr, Q, lv)
    return np.quantile(pit, lv).astype(float)


def apply_pit_map(q, levels, taus):
    """Map a quantile grid through the PIT transformation ``Q_new(tau) = Q_head(G^{-1}(tau))``.

    ``taus`` are the recalibration levels returned by :func:`pit_map_calibrator` (or any
    non-decreasing levels in ``[0, 1]``). The head quantile function is the piecewise-linear
    interpolation through ``(levels, q)`` extended with linear tails to ``tau = 0`` and
    ``tau = 1`` (7 knots for a 5-level grid).

    Parameters
    ----------
    q : array-like, shape (N, L) or (L,)
        Forecast quantiles of the head.
    levels : sequence of float
        Quantile levels of the columns of ``q``.
    taus : array-like, shape (M,)
        Non-decreasing recalibration levels in ``[0, 1]``.

    Returns
    -------
    numpy.ndarray
        Recalibrated quantiles with shape ``(N, M)`` (a 1-D ``q`` gives a 1-D ``(M,)``
        result). Columns are non-decreasing when ``taus`` is non-decreasing.
    """
    lv = _check_levels(levels)
    Q = _as_quantile_matrix(q, lv.size)
    t = np.asarray(taus, dtype=float).ravel()
    if t.size == 0:
        raise ValueError("taus must not be empty")
    if not np.all(np.isfinite(t)):
        raise ValueError("taus must be finite")
    if np.any(t < -1e-12) or np.any(t > 1.0 + 1e-12):
        raise ValueError("taus must lie in [0, 1]")
    if np.any(np.diff(t) < 0.0):
        raise ValueError("taus must be non-decreasing")
    t = np.clip(t, 0.0, 1.0)
    taus_ext, Qe = _extended_quantile(Q, lv)
    k = np.clip(np.searchsorted(taus_ext, t, side="right") - 1, 0, taus_ext.size - 2)
    w = (t - taus_ext[k]) / (taus_ext[k + 1] - taus_ext[k])
    out = Qe[:, k] + w[None, :] * (Qe[:, k + 1] - Qe[:, k])
    return out[0] if np.asarray(q).ndim == 1 else out


def apply_scale(q, levels, s: float):
    """Rescale quantiles around their median: ``median + s * (q - median)``.

    Parameters
    ----------
    q : array-like, shape (N, L) or (L,)
        Forecast quantiles.
    levels : sequence of float
        Quantile levels of the columns of ``q``.
    s : float
        Strictly positive scale factor.

    Returns
    -------
    numpy.ndarray
        Rescaled quantiles with the same shape as ``q`` (a 1-D input stays 1-D). The median
        is unchanged and the ordering of quantiles is preserved for ``s > 0``.
    """
    lv = _check_levels(levels)
    Q = _as_quantile_matrix(q, lv.size)
    s = float(s)
    if not np.isfinite(s) or s <= 0.0:
        raise ValueError("s must be finite and > 0")
    med = _median_from_quantiles(Q, lv)[:, None]
    out = med + s * (Q - med)
    return out[0] if np.asarray(q).ndim == 1 else out


def scale_calibrator(q, levels, y, s_min: float = 0.2, s_max: float = 5.0, n_grid: int = 97) -> float:
    """Fit a scalar spread correction around the forecast median by minimising pinball loss.

    Finds the deterministic scalar ``s > 0`` minimising the mean pinball loss of the rescaled
    quantiles ``median + s * (q - median)`` against ``y``, where ``median`` is the forecast
    median (quantile at level 0.5, interpolated if absent). The mean pinball loss is convex
    in ``s``; a coarse log-spaced grid brackets the minimum and golden-section search refines
    it deterministically.

    Parameters
    ----------
    q : array-like, shape (N, L) or (L,)
        Forecast quantiles on the calibration sample.
    levels : sequence of float
        Quantile levels of the columns of ``q``.
    y : array-like, shape (N,)
        Realised values on the calibration sample.
    s_min, s_max : float, default 0.2, 5.0
        Search bounds for ``s`` (both > 0, ``s_min < s_max``).
    n_grid : int, default 97
        Number of coarse grid points in log space.

    Returns
    -------
    float
        Optimal scale factor ``s``.
    """
    lv = _check_levels(levels)
    Q = _as_quantile_matrix(q, lv.size)
    y_arr = _check_y(y, Q.shape[0])
    s_min = float(s_min)
    s_max = float(s_max)
    if not (np.isfinite(s_min) and np.isfinite(s_max) and 0.0 < s_min < s_max):
        raise ValueError("need 0 < s_min < s_max")
    n_grid = int(n_grid)
    if n_grid < 3:
        raise ValueError("n_grid must be >= 3")

    med = _median_from_quantiles(Q, lv)[:, None]
    base = Q - med
    lv_row = lv[None, :]

    def loss_log_s(t: float) -> float:
        qs = med + math.exp(t) * base
        diff = y_arr[:, None] - qs
        loss = np.maximum(lv_row * diff, (lv_row - 1.0) * diff)
        return float(np.mean(loss))

    logs = np.linspace(math.log(s_min), math.log(s_max), n_grid)
    vals = np.array([loss_log_s(float(t)) for t in logs], dtype=float)
    best = int(np.argmin(vals))
    left = float(logs[max(best - 1, 0)])
    right = float(logs[min(best + 1, n_grid - 1)])

    # Golden-section search on the bracket around the grid minimum.
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    a, b = left, right
    c = b - phi * (b - a)
    d = a + phi * (b - a)
    fc = loss_log_s(c)
    fd = loss_log_s(d)
    for _ in range(100):
        if b - a <= 1e-10:
            break
        if fc <= fd:
            b = d
            d = c
            fd = fc
            c = b - phi * (b - a)
            fc = loss_log_s(c)
        else:
            a = c
            c = d
            fc = fd
            d = a + phi * (b - a)
            fd = loss_log_s(d)
    t_star = 0.5 * (a + b)
    return float(math.exp(t_star))


def conformal_interval(lo, hi, y, target: float = 0.90, symmetric: bool = True) -> tuple[float, float]:
    """Split-conformal additive correction of interval bounds to reach a target coverage.

    Given base bounds ``[lo, hi]`` and calibration outcomes ``y``, returns ``(c_lo, c_hi)``
    such that the corrected interval ``[lo - c_lo, hi + c_hi]`` attains at least ``target``
    empirical coverage on the calibration sample (finite-sample split-conformal order
    statistic ``ceil((n + 1) * target)``; coverage on the calibration sample may exceed the
    target by up to ~1/n, and on exchangeable held-out data it is ~``target`` in expectation).

    Parameters
    ----------
    lo, hi : array-like, shape (N,)
        Base lower and upper interval bounds on the calibration sample (``lo <= hi``).
    y : array-like, shape (N,)
        Realised values on the calibration sample.
    target : float, default 0.90
        Desired marginal coverage in (0, 1).
    symmetric : bool, default True
        If True, use the nonconformity score ``max(lo - y, y - hi)`` and a single correction
        ``c_lo = c_hi``. If False, use asymmetric scores ``lo - y`` and ``y - hi`` with a
        Bonferroni split ``(1 - target) / 2`` per tail, giving separate ``(c_lo, c_hi)``.

    Returns
    -------
    tuple of float
        Additive corrections ``(c_lo, c_hi)``; apply as ``[lo - c_lo, hi + c_hi]``. Values
        can be negative when the base interval is wider than needed.
    """
    lo_a, hi_a = np.broadcast_arrays(np.asarray(lo, dtype=float), np.asarray(hi, dtype=float))
    lo_f = lo_a.ravel()
    hi_f = hi_a.ravel()
    y_f = np.asarray(y, dtype=float).ravel()
    if y_f.size != lo_f.size or y_f.size != hi_f.size:
        raise ValueError("lo, hi and y must have the same length")
    if y_f.size == 0:
        raise ValueError("calibration arrays must not be empty")
    if not (np.all(np.isfinite(lo_f)) and np.all(np.isfinite(hi_f)) and np.all(np.isfinite(y_f))):
        raise ValueError("lo, hi and y must be finite")
    if np.any(lo_f > hi_f):
        raise ValueError("lo must be <= hi")
    target = float(target)
    if not (0.0 < target < 1.0):
        raise ValueError("target must lie strictly inside (0, 1)")

    n = int(y_f.size)

    def order_stat(scores: np.ndarray, level: float) -> float:
        k = math.ceil((n + 1) * level)
        k = min(max(k, 1), n)
        return float(np.partition(scores, k - 1)[k - 1])

    if symmetric:
        scores = np.maximum(lo_f - y_f, y_f - hi_f)
        c = order_stat(scores, target)
        return (c, c)

    alpha = (1.0 - target) / 2.0
    level = 1.0 - alpha
    c_lo = order_stat(lo_f - y_f, level)
    c_hi = order_stat(y_f - hi_f, level)
    return (c_lo, c_hi)
