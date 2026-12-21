"""Joint evaluation of OHLC envelope (candle) forecasts.

A candle forecast at horizon ``h`` is a pair of excursion quantile grids --- the upper
excursion ``M = max_{j<=h} log(High_{T+j} / C_T) >= 0`` and the lower excursion
``A = -m = -min_{j<=h} log(Low_{T+j} / C_T) >= 0`` --- plus the return quantiles ``qz`` that
place the close. ``eval_heads._candle_block`` scores each margin on its own (pinball, marginal
coverage, PIT). The envelope is a *bivariate* object, so this module adds:

- joint coverage ``P(M <= qM_hi and A <= qA_hi)`` for the 95/95 and 90/90 envelopes, compared
  with the product of the empirical marginal coverages (independence benchmark) and with the
  nominal level;
- the bivariate energy score on (M, A) from stratified quantile draws under three couplings
  (independent, counter-monotone, comonotone): the coupling is not identified by the data and
  M, A are strongly negatively rank-dependent;
- the CRPS of the bar width ``R = M + A`` (sum of the coupled draws);
- K-line coherence checks: predicted close quantiles must lie inside the predicted envelope
  (``-qA_hi <= qz_k * scale <= qM_hi``) and quantile grids must not cross;
- marginal PIT (KS, total variation, histogram) and the PIT correlation between the margins
  (copula diagnostic);
- multiplicative split-conformal tail factors per segment, used to widen the envelope tails
  out of sample.

All functions are pure numpy/scipy (no state). Quantile grids are shaped ``(N, L)`` with
``L = len(levels)`` and levels strictly increasing in ``(0, 1)``; inputs must be finite,
NaN-free float arrays (callers filter rows first). Keys named ``95``, ``90`` and ``50`` assume
the repo grid ``[0.05, 0.25, 0.5, 0.75, 0.95]``: ``95`` is the one-sided upper envelope
(``levels[-1]``), ``90`` the band ``[levels[0], levels[-1]]`` and ``50`` the band around the
median (levels closest to 0.25 / 0.75).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from scipy import stats as st

from .calib import pit_from_quantiles

__all__ = [
    "conformal_scaled_shift",
    "conformal_tail_factor",
    "coupling_uniforms",
    "crps_rows",
    "energy_score",
    "envelope_metrics",
    "joint_coverage",
    "kline_coherence",
    "pit_correlation",
    "pit_marginal",
    "quantile_samples",
]


# --------------------------------------------------------------------------- helpers


def _check_levels(levels: Sequence[float]) -> np.ndarray:
    """Validate quantile levels: 1-D, at least two entries, strictly increasing in (0, 1)."""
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
    """Return ``q`` as a finite 2-D ``(N, L)`` float array; 1-D input is one row."""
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


def _check_vector(x, n_rows: int, name: str) -> np.ndarray:
    """Return ``x`` as a finite 1-D float array of length ``n_rows``."""
    arr = np.asarray(x, dtype=float).ravel()
    if arr.size != n_rows:
        raise ValueError(f"{name} has length {arr.size} but q has {n_rows} rows")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    return arr


def _gain(score: float, reference: float) -> float:
    """Relative gain ``1 - score / reference``; NaN when the reference is zero."""
    if reference == 0.0:
        return float("nan")
    return float(1.0 - score / reference)


def _crossing_share(Q: np.ndarray) -> float:
    """Share of rows whose quantile grid is not non-decreasing (any level)."""
    return float((np.diff(Q, axis=1) < -1e-12).any(axis=1).mean())


# --------------------------------------------------------------------------- sampling


def coupling_uniforms(n_samples: int, kind: str = "independent") -> np.ndarray:
    """Stratified probability points on (0, 1) for a marginal or a coupling partner.

    ``kind``:

    - ``"marginal"`` / ``"comonotone"``: the plain stratified grid ``(i + 0.5) / S`` --- paired
      with itself it is the comonotone coupling;
    - ``"countermonotone"``: ``1 - u`` (the same grid reversed);
    - ``"independent"``: the grid permuted by a fixed stride coprime to ``S`` (deterministic,
      no RNG) --- paired with the plain grid it is an independent-like coupling.

    Parameters
    ----------
    n_samples : int
        Number of strata ``S`` (must be >= 2).
    kind : {"marginal", "comonotone", "countermonotone", "independent"}
        Coupling kind.

    Returns
    -------
    numpy.ndarray, shape (S,)
        Probability points strictly inside (0, 1).
    """
    s = int(n_samples)
    if s < 2:
        raise ValueError("n_samples must be >= 2")
    u = (np.arange(s, dtype=float) + 0.5) / s
    if kind in ("marginal", "comonotone"):
        return u
    if kind == "countermonotone":
        return 1.0 - u
    if kind == "independent":
        stride = max(1, s // 3)
        while math.gcd(stride, s) != 1:
            stride += 1
        return ((np.arange(s) * stride) % s + 0.5) / s
    raise ValueError(f"unknown coupling kind {kind!r}")


def quantile_samples(q, levels, u, clip_min: float | None = None) -> np.ndarray:
    """Stratified draws from a quantile grid by piecewise-linear inverse CDF.

    The CDF is the piecewise-linear interpolation of the grid ``(levels, q)``. Below the first
    and above the last level the inverse CDF is extrapolated linearly with the end-segment
    slope, so draws cover the whole of ``(0, 1)``. Quantile crossings are removed with a
    cumulative maximum before sampling (as in ``calib.pit_from_quantiles``).

    Parameters
    ----------
    q : array-like, shape (N, L) or (L,)
        Forecast quantiles, one row per observation.
    levels : sequence of float
        Quantile levels of the columns of ``q``.
    u : array-like, shape (S,)
        Probability points in (0, 1) at which the inverse CDF is evaluated, e.g. from
        ``coupling_uniforms``.
    clip_min : float or None, default None
        If given, draws are clipped from below at this value (``0.0`` for excursions).

    Returns
    -------
    numpy.ndarray, shape (N, S)
        Draws, one column per probability point.
    """
    lv = _check_levels(levels)
    Q = np.maximum.accumulate(_as_quantile_matrix(q, lv.size), axis=1)
    uu = np.asarray(u, dtype=float).ravel()
    if uu.size == 0 or not np.all((uu > 0.0) & (uu < 1.0)):
        raise ValueError("u must be a non-empty array of probabilities strictly inside (0, 1)")

    n, n_lev = Q.shape
    out = np.empty((n, uu.size), dtype=float)
    idx = np.clip(np.searchsorted(lv, uu), 1, n_lev - 1)
    for s in range(uu.size):
        j = int(idx[s]) - 1
        w = (uu[s] - lv[j]) / (lv[j + 1] - lv[j])
        out[:, s] = (1.0 - w) * Q[:, j] + w * Q[:, j + 1]

    left = uu < lv[0]
    if left.any():
        slope = (Q[:, 1] - Q[:, 0]) / (lv[1] - lv[0])
        for s in np.where(left)[0]:
            out[:, s] = Q[:, 0] + slope * (uu[s] - lv[0])
    right = uu > lv[-1]
    if right.any():
        slope = (Q[:, -1] - Q[:, -2]) / (lv[-1] - lv[-2])
        for s in np.where(right)[0]:
            out[:, s] = Q[:, -1] + slope * (uu[s] - lv[-1])

    if clip_min is not None:
        out = np.maximum(out, float(clip_min))
    return out


# --------------------------------------------------------------------------- scores


def energy_score(y1, y2, s1, s2, chunk: int = 10000) -> np.ndarray:
    """Per-observation bivariate energy score of a sample forecast.

    ``ES_i = mean_s ||X_{i,s} - y_i|| - 1/(2 S (S-1)) * sum_{s != s'} ||X_{i,s} - X_{i,s'}||``
    (Gneiting et al., 2008), the strictly proper scoring rule for a bivariate predictive
    distribution; the second term is the unbiased U-statistic over distinct draw pairs.
    Euclidean distance in 2-D is invariant under ``(M, A) -> (M, -A)``, so scoring the
    excursions on (M, A) or on (M, -A) gives the same number.

    Parameters
    ----------
    y1, y2 : array-like, shape (N,)
        Realised coordinates.
    s1, s2 : array-like, shape (N, S)
        Predictive draws of the two coordinates (``S >= 2``), e.g. from ``quantile_samples``.
    chunk : int, default 10000
        Rows processed at a time (bounds the ``S x S`` pairwise distance buffer).

    Returns
    -------
    numpy.ndarray, shape (N,)
        Energy score per observation (lower is better; units of the coordinates).
    """
    y1_arr = np.asarray(y1, dtype=float).ravel()
    y2_arr = np.asarray(y2, dtype=float).ravel()
    a1 = np.asarray(s1, dtype=float)
    a2 = np.asarray(s2, dtype=float)
    if a1.ndim != 2 or a1.shape != a2.shape:
        raise ValueError("s1 and s2 must be 2-D arrays of the same shape (N, S)")
    n, s = a1.shape
    if s < 2:
        raise ValueError("need at least two draws per observation")
    if y1_arr.size != n or y2_arr.size != n:
        raise ValueError(f"y has length ({y1_arr.size}, {y2_arr.size}) but samples have {n} rows")
    if not (np.all(np.isfinite(a1)) and np.all(np.isfinite(a2))):
        raise ValueError("samples must be finite")

    term1 = np.sqrt((a1 - y1_arr[:, None]) ** 2 + (a2 - y2_arr[:, None]) ** 2).mean(axis=1)
    term2 = np.empty(n, dtype=float)
    step = max(int(chunk), 1)
    for lo in range(0, n, step):
        hi = min(lo + step, n)
        b1 = a1[lo:hi]
        b2 = a2[lo:hi]
        d = np.sqrt((b1[:, :, None] - b1[:, None, :]) ** 2 + (b2[:, :, None] - b2[:, None, :]) ** 2)
        term2[lo:hi] = d.sum(axis=(1, 2)) / (s * (s - 1))
    return term1 - 0.5 * term2


def crps_rows(y, samples) -> np.ndarray:
    """Per-observation CRPS from samples by the energy form ``E|X - y| - 0.5 E|X - X'|``.

    Parameters
    ----------
    y : array-like, shape (N,)
        Realised values.
    samples : array-like, shape (N, K)
        Predictive draws (``K >= 2``), e.g. ``quantile_samples`` or the width ``R`` draws.

    Returns
    -------
    numpy.ndarray, shape (N,)
        CRPS per observation.
    """
    y_arr = np.asarray(y, dtype=float).ravel()
    s = np.asarray(samples, dtype=float)
    if s.ndim != 2:
        raise ValueError("samples must be 2-D (N, K)")
    if s.shape[0] != y_arr.size:
        raise ValueError(f"samples have {s.shape[0]} rows but y has {y_arr.size} entries")
    k = s.shape[1]
    if k < 2:
        raise ValueError("need at least two draws per observation")
    if not (np.all(np.isfinite(s)) and np.all(np.isfinite(y_arr))):
        raise ValueError("samples and y must be finite")
    s_sorted = np.sort(s, axis=1)
    # 0.5*E|X-X'| = sum_j (2j + 1 - K) x_(j) / K^2 for 0-indexed sorted x.
    w = (2.0 * np.arange(k, dtype=float) + 1.0 - k) / (k * k)
    half_spread = s_sorted @ w
    return np.abs(s - y_arr[:, None]).mean(axis=1) - half_spread


# --------------------------------------------------------------------------- joint / coherence


def joint_coverage(M, A, qM, qA, levels) -> dict:
    """Joint envelope coverage against the product of the empirical marginal coverages.

    ``qM`` / ``qA`` are the predicted quantile grids of ``M`` and ``A``. The upper envelope at
    the top level ``hi = levels[-1]`` is the rectangle ``[0, qM_hi] x [0, qA_hi]``; the 90 %
    envelope is the band ``[qM_lo, qM_hi] x [qA_lo, qA_hi]``. Under independence of the two
    margins the joint coverage would equal the product of the empirical marginal coverages;
    the nominal value is the square of the marginal nominal level.

    Parameters
    ----------
    M, A : array-like, shape (N,)
        Realised upper excursion and lower excursion ``A = -m >= 0``.
    qM, qA : array-like, shape (N, L)
        Predicted quantiles of ``M`` and ``A``.
    levels : sequence of float
        Quantile levels (repo grid assumed for the ``95`` / ``90`` / ``50`` keys).

    Returns
    -------
    dict
        ``joint_95_95`` / ``prod_marg_95`` / ``nominal_95_95`` (and the same triplet for the
        90/90 and 50/50 bands), ``marg_M_95`` / ``marg_A_95`` / ``marg_M_90`` / ``marg_A_90``,
        ``upper_comonotone_95`` (``min`` of the two upper marginals, the comonotone bound),
        ``exceed_both_95`` = P(M > qM_hi and A > qA_hi) and ``exceed_indep_95`` =
        P(M > qM_hi) * P(A > qA_hi).
    """
    lv = _check_levels(levels)
    QM = _as_quantile_matrix(qM, lv.size)
    QA = _as_quantile_matrix(qA, lv.size)
    if QM.shape != QA.shape:
        raise ValueError("qM and qA must have the same shape")
    n = QM.shape[0]
    m_arr = _check_vector(M, n, "M")
    a_arr = _check_vector(A, n, "A")

    i25 = int(np.argmin(np.abs(lv - 0.25)))
    i75 = int(np.argmin(np.abs(lv - 0.75)))

    out: dict[str, float] = {}
    # 95/95: one-sided upper envelope.
    b95_m = m_arr <= QM[:, -1]
    b95_a = a_arr <= QA[:, -1]
    out["marg_M_95"] = float(b95_m.mean())
    out["marg_A_95"] = float(b95_a.mean())
    out["joint_95_95"] = float((b95_m & b95_a).mean())
    out["prod_marg_95"] = float(b95_m.mean() * b95_a.mean())
    out["nominal_95_95"] = float(lv[-1] ** 2)
    out["upper_comonotone_95"] = float(min(b95_m.mean(), b95_a.mean()))
    ex_m = m_arr > QM[:, -1]
    ex_a = a_arr > QA[:, -1]
    out["exceed_both_95"] = float((ex_m & ex_a).mean())
    out["exceed_indep_95"] = float(ex_m.mean() * ex_a.mean())

    # 90/90: symmetric band [lo, hi] on both margins.
    b90_m = (m_arr >= QM[:, 0]) & (m_arr <= QM[:, -1])
    b90_a = (a_arr >= QA[:, 0]) & (a_arr <= QA[:, -1])
    out["marg_M_90"] = float(b90_m.mean())
    out["marg_A_90"] = float(b90_a.mean())
    out["joint_90_90"] = float((b90_m & b90_a).mean())
    out["prod_marg_90"] = float(b90_m.mean() * b90_a.mean())
    out["nominal_90_90"] = float((lv[-1] - lv[0]) ** 2)

    # 50/50: interquartile band.
    b50_m = (m_arr >= QM[:, i25]) & (m_arr <= QM[:, i75])
    b50_a = (a_arr >= QA[:, i25]) & (a_arr <= QA[:, i75])
    out["joint_50_50"] = float((b50_m & b50_a).mean())
    out["prod_marg_50"] = float(b50_m.mean() * b50_a.mean())
    out["nominal_50_50"] = float((lv[i75] - lv[i25]) ** 2)
    return out


def kline_coherence(qM, qA, qz, scale, levels) -> dict:
    """K-line coherence of a predicted envelope: close quantiles must stay inside it.

    The predicted bar is ``high = C_t exp(qM_hi)``, ``low = C_t exp(-qA_hi)`` and the close
    quantile at level ``k`` is ``C_t exp(qz_k * scale)`` (``qz`` in z units, ``qM`` / ``qA``
    in log-return units). A coherent prediction keeps every close quantile inside the
    envelope: ``-qA_hi <= qz_k * scale <= qM_hi``.

    Parameters
    ----------
    qM, qA : array-like, shape (N, L)
        Predicted quantiles of the excursions (non-negative).
    qz : array-like, shape (N, L)
        Predicted quantiles of the return in z units.
    scale : array-like, shape (N,)
        Volatility scale ``sigma_t sqrt(h)`` (strictly positive).
    levels : sequence of float
        Quantile levels (the median level is the one closest to 0.5).

    Returns
    -------
    dict
        ``viol_close_hi`` (share with ``qz_hi * scale > qM_hi``), ``viol_close_lo``
        (``qz_lo * scale < -qA_hi``), ``viol_median_outside`` (median close quantile outside
        the envelope), ``any_violation`` (union of the three), ``crossing_M`` /
        ``crossing_A`` / ``crossing_qz`` (share of rows whose quantile grid is not
        non-decreasing) and ``crossing_any`` (union of the three).
    """
    lv = _check_levels(levels)
    QM = _as_quantile_matrix(qM, lv.size)
    QA = _as_quantile_matrix(qA, lv.size)
    QZ = _as_quantile_matrix(qz, lv.size)
    if not (QM.shape == QA.shape == QZ.shape):
        raise ValueError("qM, qA and qz must have the same shape")
    sc = _check_vector(scale, QM.shape[0], "scale")
    if np.any(sc <= 0.0):
        raise ValueError("scale must be strictly positive")

    qm_hi = QM[:, -1]
    qa_hi = QA[:, -1]
    i50 = int(np.argmin(np.abs(lv - 0.5)))
    z_hi = QZ[:, -1] * sc
    z_lo = QZ[:, 0] * sc
    z_med = QZ[:, i50] * sc

    bad_hi = z_hi > qm_hi
    bad_lo = z_lo < -qa_hi
    bad_med = (z_med > qm_hi) | (z_med < -qa_hi)
    cross_m = _crossing_share(QM)
    cross_a = _crossing_share(QA)
    cross_q = _crossing_share(QZ)
    return {
        "viol_close_hi": float(bad_hi.mean()),
        "viol_close_lo": float(bad_lo.mean()),
        "viol_median_outside": float(bad_med.mean()),
        "any_violation": float((bad_hi | bad_lo | bad_med).mean()),
        "crossing_M": cross_m,
        "crossing_A": cross_a,
        "crossing_qz": cross_q,
        "crossing_any": float(max(cross_m, cross_a, cross_q)),
    }


# --------------------------------------------------------------------------- PIT


def _pit_summary(y: np.ndarray, Q_sorted: np.ndarray, pit: np.ndarray, n_bins: int) -> dict:
    """Summarise PIT values of one margin: KS, total variation, histogram, tail shares."""
    n_bins = int(n_bins)
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    n = int(pit.size)
    counts, _ = np.histogram(pit, bins=np.linspace(0.0, 1.0, n_bins + 1))
    hist = counts.astype(float) / n
    ks = st.kstest(pit, "uniform")
    return {
        "n": n,
        "ks_stat": float(ks.statistic),
        "ks_p": float(ks.pvalue),
        "tv": float(0.5 * np.sum(np.abs(hist - 1.0 / n_bins))),
        "hist": [float(v) for v in hist],
        "share_above_hi": float((y > Q_sorted[:, -1]).mean()),
        "share_below_lo": float((y < Q_sorted[:, 0]).mean()),
    }


def pit_marginal(y, q, levels, n_bins: int = 10) -> dict:
    """Marginal PIT diagnostics of a quantile forecast.

    PIT from the piecewise-linear quantile CDF (``calib.pit_from_quantiles``, quantile
    crossings removed): KS test against ``Uniform(0, 1)``, total-variation distance and
    histogram of the PIT, and the shares of realisations above the top / below the bottom
    predicted quantile.

    Parameters
    ----------
    y : array-like, shape (N,)
        Realised values.
    q : array-like, shape (N, L) or (L,)
        Predicted quantiles.
    levels : sequence of float
        Quantile levels.
    n_bins : int, default 10
        Number of equal-width PIT bins.

    Returns
    -------
    dict
        ``n``, ``ks_stat``, ``ks_p``, ``tv``, ``hist`` (bin densities, sum to 1),
        ``share_above_hi`` and ``share_below_lo``.
    """
    lv = _check_levels(levels)
    Q = np.maximum.accumulate(_as_quantile_matrix(q, lv.size), axis=1)
    y_arr = _check_vector(y, Q.shape[0], "y")
    pit = pit_from_quantiles(y_arr, Q, lv)
    return _pit_summary(y_arr, Q, pit, n_bins)


def pit_correlation(pit_m, pit_a) -> dict:
    """Rank and linear dependence between the two marginal PITs (copula diagnostic).

    Parameters
    ----------
    pit_m, pit_a : array-like, shape (N,)
        Marginal PIT values of the two excursions (or any two probability transforms).

    Returns
    -------
    dict
        ``pearson`` (correlation coefficient of the PIT values) and ``spearman`` (rank
        correlation). Under independence of the two margins both are ~0; the strongly
        negative value measured on SKULD forecasts is the signature of the negative
        dependence between M and A that two independently trained heads ignore.
    """
    pm = np.asarray(pit_m, dtype=float).ravel()
    pa = np.asarray(pit_a, dtype=float).ravel()
    if pm.size != pa.size:
        raise ValueError("pit_m and pit_a must have the same length")
    if pm.size < 2:
        raise ValueError("need at least two observations")
    if not (np.all(np.isfinite(pm)) and np.all(np.isfinite(pa))):
        raise ValueError("PIT arrays must be finite")
    # A constant PIT vector has no dependence to measure: correlation is undefined (NaN).
    if float(np.std(pm)) == 0.0 or float(np.std(pa)) == 0.0:
        return {"pearson": float("nan"), "spearman": float("nan")}
    pearson = float(np.corrcoef(pm, pa)[0, 1])
    spearman = float(np.corrcoef(st.rankdata(pm), st.rankdata(pa))[0, 1])
    return {"pearson": pearson, "spearman": spearman}


# --------------------------------------------------------------------------- conformal tails


def _order_stat(scores: np.ndarray, level: float) -> float:
    """Finite-sample split-conformal order statistic: k = ceil((n + 1) * level), clipped."""
    n = int(scores.size)
    k = min(max(math.ceil((n + 1) * level), 1), n)
    return float(np.partition(scores, k - 1)[k - 1])


def conformal_tail_factor(y, q_hi, alpha: float = 0.05) -> float:
    """Multiplicative split-conformal factor for an upper tail bound.

    Nonconformity score ``s_i = (y_i - q_hi_i) / q_hi_i``, the exceedance of the bound in
    units of the bound itself; the corrected bound is ``f * q_hi`` with ``f = 1 + s_(k)``,
    ``k = ceil((n + 1) * (1 - alpha))`` (the finite-sample split-conformal order statistic of
    ``calib.conformal_interval``). On exchangeable calibration data,
    ``P(y <= f * q_hi) >= 1 - alpha``. The relative score (normalised by the predicted bound,
    not by ``scale``) is what makes the correction multiplicative; ``conformal_scaled_shift``
    is the additive-in-scale variant. ``q_hi`` must be strictly positive.

    Parameters
    ----------
    y : array-like, shape (n,)
        Realised values on the calibration sample.
    q_hi : array-like, shape (n,)
        Upper bounds on the calibration sample (strictly positive).
    alpha : float, default 0.05
        One-sided tail level in (0, 1): ``f`` targets ``P(y <= f * q_hi) >= 1 - alpha``.

    Returns
    -------
    float
        Factor ``f``, applied as ``q_hi * f``; ``f`` may be < 1 when the bounds are too wide.
    """
    y_arr = np.asarray(y, dtype=float).ravel()
    q_arr = np.asarray(q_hi, dtype=float).ravel()
    if y_arr.size != q_arr.size:
        raise ValueError("y and q_hi must have the same length")
    if y_arr.size == 0:
        raise ValueError("calibration arrays must not be empty")
    if not (np.all(np.isfinite(y_arr)) and np.all(np.isfinite(q_arr))):
        raise ValueError("y and q_hi must be finite")
    if np.any(q_arr <= 0.0):
        raise ValueError("q_hi must be strictly positive")
    alpha = float(alpha)
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie strictly inside (0, 1)")
    scores = (y_arr - q_arr) / q_arr
    return 1.0 + _order_stat(scores, 1.0 - alpha)


def conformal_scaled_shift(y, q_hi, scale, alpha: float = 0.05) -> float:
    """Additive-in-scale split-conformal correction of an upper tail bound.

    Nonconformity score ``s_i = (y_i - q_hi_i) / scale_i``; the corrected bound is
    ``q_hi + c * scale`` with ``c = s_(k)``, ``k = ceil((n + 1) * (1 - alpha))``. This is the
    ``(y - q_hi) / scale`` score of the research note; it corrects the bound in units of the
    volatility scale rather than multiplicatively.

    Parameters
    ----------
    y, q_hi, scale : array-like, shape (n,)
        Realised values, upper bounds and volatility scale on the calibration sample
        (``scale`` strictly positive).
    alpha : float, default 0.05
        One-sided tail level in (0, 1).

    Returns
    -------
    float
        Shift ``c`` in scale units, applied as ``q_hi + c * scale`` (may be negative).
    """
    y_arr = np.asarray(y, dtype=float).ravel()
    q_arr = np.asarray(q_hi, dtype=float).ravel()
    s_arr = np.asarray(scale, dtype=float).ravel()
    if not (y_arr.size == q_arr.size == s_arr.size):
        raise ValueError("y, q_hi and scale must have the same length")
    if y_arr.size == 0:
        raise ValueError("calibration arrays must not be empty")
    if not (np.all(np.isfinite(y_arr)) and np.all(np.isfinite(q_arr)) and np.all(np.isfinite(s_arr))):
        raise ValueError("y, q_hi and scale must be finite")
    if np.any(s_arr <= 0.0):
        raise ValueError("scale must be strictly positive")
    alpha = float(alpha)
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie strictly inside (0, 1)")
    scores = (y_arr - q_arr) / s_arr
    return _order_stat(scores, 1.0 - alpha)


# --------------------------------------------------------------------------- scorecard


def envelope_metrics(
    M,
    A,
    r,
    qM,
    qA,
    qz,
    scale,
    levels,
    base_qM=None,
    base_qA=None,
    n_samples: int = 32,
    n_bins: int = 10,
) -> dict:
    """Joint envelope scorecard: joint coverage, energy score, width CRPS, coherence, PIT.

    Parameters
    ----------
    M, A, r : array-like, shape (N,)
        Realised upper excursion, lower excursion (``A = -m >= 0``) and return.
    qM, qA, qz : array-like, shape (N, L)
        Predicted quantile grids of ``M``, ``A`` and of the return in z units.
    scale : array-like, shape (N,)
        Volatility scale ``sigma_t sqrt(h)`` (strictly positive); ``qz * scale`` is in
        log-return units.
    levels : sequence of float
        Quantile levels.
    base_qM, base_qA : array-like, shape (N, L) or None, default None
        Unconditional baseline grids; when given, the energy score and the width CRPS are
        also computed for the baseline and relative gains are reported.
    n_samples : int, default 32
        Number of strata per margin for the sample-based scores.
    n_bins : int, default 10
        Number of PIT bins.

    Returns
    -------
    dict
        ``n``; ``joint`` (see ``joint_coverage``); ``joint_base`` (same dict for the
        baseline, or None); ``energy`` with ``independent`` / ``countermonotone`` /
        ``comonotone`` and, when a baseline is given, ``base`` / ``gain_vs_base`` /
        ``gain_counter_vs_base``; ``crps_range`` with ``independent`` / ``countermonotone``
        and, when a baseline is given, ``base`` / ``gain_counter_vs_base``; ``coherence``
        (see ``kline_coherence``); ``pit`` with ``M``, ``A`` (see ``pit_marginal``) and
        ``corr`` (see ``pit_correlation``).
    """
    lv = _check_levels(levels)
    QM = _as_quantile_matrix(qM, lv.size)
    QA = _as_quantile_matrix(qA, lv.size)
    QZ = _as_quantile_matrix(qz, lv.size)
    if not (QM.shape == QA.shape == QZ.shape):
        raise ValueError("qM, qA and qz must have the same shape")
    n = QM.shape[0]
    m_arr = _check_vector(M, n, "M")
    a_arr = _check_vector(A, n, "A")
    _check_vector(r, n, "r")
    sc = _check_vector(scale, n, "scale")
    if np.any(sc <= 0.0):
        raise ValueError("scale must be strictly positive")

    u = coupling_uniforms(n_samples, "marginal")
    v_ind = coupling_uniforms(n_samples, "independent")
    v_cnt = coupling_uniforms(n_samples, "countermonotone")
    v_com = coupling_uniforms(n_samples, "comonotone")

    sm = quantile_samples(QM, lv, u, clip_min=0.0)
    sa_ind = quantile_samples(QA, lv, v_ind, clip_min=0.0)
    sa_cnt = quantile_samples(QA, lv, v_cnt, clip_min=0.0)
    sa_com = quantile_samples(QA, lv, v_com, clip_min=0.0)

    es_ind = float(energy_score(m_arr, a_arr, sm, sa_ind).mean())
    es_cnt = float(energy_score(m_arr, a_arr, sm, sa_cnt).mean())
    es_com = float(energy_score(m_arr, a_arr, sm, sa_com).mean())

    width = m_arr + a_arr
    crps_ind = float(crps_rows(width, sm + sa_ind).mean())
    crps_cnt = float(crps_rows(width, sm + sa_cnt).mean())

    out: dict = {"n": int(n), "joint": joint_coverage(m_arr, a_arr, QM, QA, lv)}
    energy = {"independent": es_ind, "countermonotone": es_cnt, "comonotone": es_com}
    crps_range = {"independent": crps_ind, "countermonotone": crps_cnt}

    if base_qM is not None and base_qA is not None:
        BQM = _as_quantile_matrix(base_qM, lv.size)
        BQA = _as_quantile_matrix(base_qA, lv.size)
        if BQM.shape != QM.shape or BQA.shape != QA.shape:
            raise ValueError("base quantiles must have the same shape as the head quantiles")
        out["joint_base"] = joint_coverage(m_arr, a_arr, BQM, BQA, lv)
        smb = quantile_samples(BQM, lv, u, clip_min=0.0)
        sab = quantile_samples(BQA, lv, v_ind, clip_min=0.0)
        es_base = float(energy_score(m_arr, a_arr, smb, sab).mean())
        crps_base = float(crps_rows(width, smb + sab).mean())
        energy["base"] = es_base
        energy["gain_vs_base"] = _gain(es_ind, es_base)
        energy["gain_counter_vs_base"] = _gain(es_cnt, es_base)
        crps_range["base"] = crps_base
        crps_range["gain_counter_vs_base"] = _gain(crps_cnt, crps_base)
    else:
        out["joint_base"] = None

    out["energy"] = energy
    out["crps_range"] = crps_range
    out["coherence"] = kline_coherence(QM, QA, QZ, sc, lv)

    QM_sorted = np.maximum.accumulate(QM, axis=1)
    QA_sorted = np.maximum.accumulate(QA, axis=1)
    pit_m = pit_from_quantiles(m_arr, QM_sorted, lv)
    pit_a = pit_from_quantiles(a_arr, QA_sorted, lv)
    out["pit"] = {
        "M": _pit_summary(m_arr, QM_sorted, pit_m, n_bins),
        "A": _pit_summary(a_arr, QA_sorted, pit_a, n_bins),
        "corr": pit_correlation(pit_m, pit_a),
    }
    return out
