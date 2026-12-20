"""Label engine for SKULD: forward returns, z-scores, direction, triple barrier, excursions.

Normative contract: ``docs/CONTRACTS.md`` (``labels.py contract``).

For each horizon ``h`` the returned frame carries six columns:

- ``r_h{h}``   forward log return ``log(close[t+h] / close[t])``
- ``z_h{h}``   volatility-normalised return, clipped to ``[-10, 10]``
- ``dir_h{h}`` direction flag, ``1`` when ``r_h{h} > 0`` else ``0`` (nullable ``Int8``)
- ``tb_h{h}``  triple-barrier outcome ``{-2, -1, 0, +1}`` (nullable ``Int8``)
- ``M_h{h}``   max favourable excursion: ``max_{j=1..h} log(high[t+j] / close[t])`` clipped at 0
- ``m_h{h}``   max adverse excursion: ``min_{j=1..h} log(low[t+j] / close[t])`` clipped at 0

``sigma_t`` is the rolling standard deviation (``ddof=0``) of 1-bar log returns over the
last ``vol_window`` returns ending at ``t`` (strictly causal: information <= t only).
Labels themselves are forward-looking by construction. All computations are vectorised
over rows; only the triple-barrier scan loops over the ``h`` future bars.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

__all__ = ["compute_labels"]

_EPS = 1e-12
_Z_CLIP = 10.0


def _normalize_horizons(horizons: Sequence[int]) -> list[int]:
    hs: list[int] = []
    for raw in horizons:
        if isinstance(raw, (bool, np.bool_)) or not isinstance(raw, (int, np.integer)):
            raise TypeError(f"horizon must be an int, got {raw!r}")
        h = int(raw)
        if h < 1:
            raise ValueError(f"horizon must be >= 1, got {h}")
        if h in hs:
            raise ValueError(f"duplicate horizon: {h}")
        hs.append(h)
    return hs


def _rolling_sigma(close: np.ndarray, vol_window: int) -> np.ndarray:
    """Rolling std (ddof=0) of 1-bar log returns over the last ``vol_window`` returns.

    The first return (t=0) is NaN, so ``sigma_t`` is NaN for t < ``vol_window``.
    """
    n = close.size
    if n == 0:
        return np.empty(0, dtype=np.float64)
    logret = np.empty(n, dtype=np.float64)
    logret[0] = np.nan
    if n > 1:
        with np.errstate(divide="ignore", invalid="ignore"):
            logret[1:] = np.log(close[1:] / close[:-1])
    sigma = (
        pd.Series(logret)
        .rolling(window=vol_window, min_periods=vol_window)
        .std(ddof=0)
        .to_numpy(dtype=np.float64)
    )
    return sigma


def compute_labels(
    df: pd.DataFrame,
    horizons: Sequence[int],
    barrier_k: float = 1.0,
    vol_window: int = 20,
) -> pd.DataFrame:
    """Compute the SKULD label frame for ``df`` (OHLC bars indexed by timestamp).

    Parameters
    ----------
    df:
        DataFrame with at least ``close``, ``high`` and ``low`` columns, sorted ascending.
        The input is never mutated.
    horizons:
        Positive, unique horizons in bars. Columns are emitted in the given order, six per
        horizon: ``r_h{h}``, ``z_h{h}``, ``dir_h{h}``, ``tb_h{h}``, ``M_h{h}``, ``m_h{h}``.
    barrier_k:
        Barrier width in units of ``sigma_t * sqrt(h)`` (must be finite and >= 0).
    vol_window:
        Number of 1-bar log returns in the rolling volatility estimate (>= 1).

    Returns
    -------
    DataFrame indexed exactly like ``df``. Float columns are ``float64``; ``dir_h{h}`` and
    ``tb_h{h}`` are nullable ``Int8`` (``pd.NA`` where undefined).
    """
    hs = _normalize_horizons(horizons)
    if isinstance(vol_window, (bool, np.bool_)) or not isinstance(vol_window, (int, np.integer)):
        raise TypeError(f"vol_window must be an int, got {vol_window!r}")
    vol_window = int(vol_window)
    if vol_window < 1:
        raise ValueError(f"vol_window must be >= 1, got {vol_window}")
    barrier_k = float(barrier_k)
    if not np.isfinite(barrier_k) or barrier_k < 0:
        raise ValueError(f"barrier_k must be finite and >= 0, got {barrier_k}")

    for col in ("high", "low", "close"):
        if col not in df.columns:
            raise KeyError(f"missing column: {col!r}")

    n = len(df)
    index = df.index
    close = df["close"].to_numpy(dtype=np.float64, copy=True)
    high = df["high"].to_numpy(dtype=np.float64, copy=True)
    low = df["low"].to_numpy(dtype=np.float64, copy=True)

    sigma = _rolling_sigma(close, vol_window)
    sigma_na = ~np.isfinite(sigma)

    columns: dict[str, object] = {}
    for h in hs:
        sqrt_h = float(np.sqrt(h))

        # ---- forward log return: r_h = log(close_{t+h} / close_t) -------------------
        valid_future = np.zeros(n, dtype=bool)
        r = np.full(n, np.nan, dtype=np.float64)
        if h < n:
            m_full = n - h
            valid_future[:m_full] = True
            with np.errstate(divide="ignore", invalid="ignore"):
                r[:m_full] = np.log(close[h:] / close[:m_full])

        # ---- z-score -----------------------------------------------------------------
        denom = sigma * sqrt_h + _EPS
        with np.errstate(divide="ignore", invalid="ignore"):
            z = r / denom
        z = np.clip(z, -_Z_CLIP, _Z_CLIP)

        # ---- direction (nullable int8) ------------------------------------------------
        dir_vals = (r > 0.0).astype(np.int8)
        r_na = np.isnan(r)

        # ---- triple barrier + excursions ----------------------------------------------
        with np.errstate(over="ignore", invalid="ignore"):
            upper = close * np.exp(barrier_k * sigma * sqrt_h)
            lower = close * np.exp(-barrier_k * sigma * sqrt_h)
        upper_na = ~np.isfinite(upper)
        lower_na = ~np.isfinite(lower)

        # 0 = HOLD (default after h bars without touch); decided rows keep their first hit.
        tb = np.zeros(n, dtype=np.int8)
        decided = np.zeros(n, dtype=bool)
        fwd_max = np.full(n, np.nan, dtype=np.float64)
        fwd_min = np.full(n, np.nan, dtype=np.float64)

        max_j = min(h, n - 1)
        for j in range(1, max_j + 1):
            m_len = n - j
            hi_j = high[j:]
            lo_j = low[j:]

            # excursions: running max/min over j = 1..h (vectorised over rows)
            if j == 1:
                fwd_max[:m_len] = hi_j
                fwd_min[:m_len] = lo_j
            else:
                np.maximum(fwd_max[:m_len], hi_j, out=fwd_max[:m_len])
                np.minimum(fwd_min[:m_len], lo_j, out=fwd_min[:m_len])

            # barrier scan: first touch wins; same-bar double touch is ambiguous (-2)
            up_hit = hi_j >= upper[:m_len]
            dn_hit = lo_j <= lower[:m_len]
            free = ~decided[:m_len]
            both = free & up_hit & dn_hit
            only_up = free & up_hit & ~dn_hit
            only_dn = free & dn_hit & ~up_hit
            tb_view = tb[:m_len]
            tb_view[both] = -2
            tb_view[only_up] = 1
            tb_view[only_dn] = -1
            decided[:m_len] |= both | only_up | only_dn

        # undefined where a full h-bar future window is missing or sigma_t is undefined
        tb_na = (~valid_future) | sigma_na | upper_na | lower_na
        # rows without a full future window also have no excursions
        fwd_max[~valid_future] = np.nan
        fwd_min[~valid_future] = np.nan
        with np.errstate(divide="ignore", invalid="ignore"):
            M = np.log(fwd_max / close)
            m = np.log(fwd_min / close)
        # contract invariants: M >= 0, m <= 0 (keeps m <= r <= M)
        M = np.maximum(M, 0.0)
        m = np.minimum(m, 0.0)

        columns[f"r_h{h}"] = r
        columns[f"z_h{h}"] = z
        columns[f"dir_h{h}"] = pd.arrays.IntegerArray(dir_vals, r_na)
        columns[f"tb_h{h}"] = pd.arrays.IntegerArray(tb, tb_na)
        columns[f"M_h{h}"] = M
        columns[f"m_h{h}"] = m

    return pd.DataFrame(columns, index=index)
