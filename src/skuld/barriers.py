"""Barrier-race labels: which barrier is touched first, and when (time-to-hit).

For each row ``t`` of a per-instrument OHLC frame and horizon ``h`` the barriers sit at

    upper = close_t * exp(+b),   lower = close_t * exp(-b),
    b = max(k * sigma_t * sqrt(h), cost_floor),

with the strictly causal ``sigma_t`` = rolling std (ddof=0) of 1-bar log returns over the last
``vol_window`` bars (same definition as ``labels._rolling_sigma``; ``rv_20`` from the panel is
identical when called from scripts). ``barrier_race_from_barrier`` takes a pre-computed width
``b`` per row instead (e.g. ``k * sigma_combo_h`` from the volatility module).

Scanning the bars ``j = 1..h``:

- first bar where ``high`` >= upper and ``low`` <= lower : ``side = -2`` (ambiguous), ``tau = j``
- first bar where ``high`` >= upper only                 : ``side = +1`` (upper hit first), ``tau = j``
- first bar where ``low`` <= lower only                  : ``side = -1`` (lower hit first), ``tau = j``
- neither barrier touched by ``h``                       : ``side = 0``, ``tau = 0``

Payoffs (simple returns of a position entered at ``close_t``, exited at the first barrier or at
``close_{t+h}`` if none, before costs):

- long : ``side +1 -> exp(+b)-1`` ; ``side -1 -> exp(-b)-1`` ; ``side 0 -> close_{t+h}/close_t - 1`` ;
  ambiguous ``-2`` -> ``exp(-b)-1`` (conservative: the adverse barrier is assumed first)
- short: symmetric, same conservative rule for ``-2`` (``exp(-b)-1``)

Rows without a full future window or with an undefined ``b`` are ``pd.NA`` / NaN.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["barrier_race_labels", "barrier_race_from_barrier"]


def _sigma_from_close(close: np.ndarray, vol_window: int) -> np.ndarray:
    logret = np.full(close.size, np.nan, dtype=np.float64)
    if close.size > 1:
        logret[1:] = np.log(close[1:] / close[:-1])
    return (
        pd.Series(logret)
        .rolling(window=vol_window, min_periods=vol_window)
        .std(ddof=0)
        .to_numpy(dtype=np.float64)
    )


def _validate(df: pd.DataFrame, h) -> int:
    if isinstance(h, (bool, np.bool_)) or not isinstance(h, (int, np.integer)) or h < 1:
        raise ValueError(f"h must be a positive int, got {h!r}")
    for col in ("high", "low", "close"):
        if col not in df.columns:
            raise KeyError(f"missing column: {col!r}")
    return int(h)


def _race_from_barrier(df: pd.DataFrame, h: int, b: np.ndarray) -> pd.DataFrame:
    """Core race/payoff computation for a per-row log barrier width ``b``."""
    n = len(df)
    close = df["close"].to_numpy(dtype=np.float64)
    high = df["high"].to_numpy(dtype=np.float64)
    low = df["low"].to_numpy(dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if b.shape != (n,):
        raise ValueError(f"b must have length {n}, got shape {b.shape}")
    with np.errstate(over="ignore", invalid="ignore"):
        upper = close * np.exp(b)
        lower = close * np.exp(-b)

    side = np.zeros(n, dtype=np.int8)
    tau = np.zeros(n, dtype=np.int8)
    decided = np.zeros(n, dtype=bool)
    max_j = min(h, n - 1)
    for j in range(1, max_j + 1):
        m = n - j
        hi = high[j:]
        lo = low[j:]
        up_hit = hi >= upper[:m]
        dn_hit = lo <= lower[:m]
        free = ~decided[:m]
        both = free & up_hit & dn_hit
        only_up = free & up_hit & ~dn_hit
        only_dn = free & dn_hit & ~up_hit
        side[:m][both] = -2
        tau[:m][both] = j
        side[:m][only_up] = 1
        tau[:m][only_up] = j
        side[:m][only_dn] = -1
        tau[:m][only_dn] = j
        decided[:m] |= both | only_up | only_dn

    valid = np.zeros(n, dtype=bool)
    if h < n:
        valid[: n - h] = True
    valid &= np.isfinite(b)

    r_close = np.full(n, np.nan, dtype=np.float64)
    if h < n:
        r_close[: n - h] = close[h:] / close[: n - h] - 1.0
    exp_b = np.exp(b) - 1.0
    exp_mb = np.exp(-b) - 1.0
    long_pay = np.where(side == 1, exp_b, np.where(side == -1, exp_mb, np.where(side == 0, r_close, exp_mb)))
    short_pay = np.where(side == 1, -exp_b, np.where(side == -1, -exp_mb, np.where(side == 0, -r_close, exp_mb)))
    long_pay = np.where(valid, long_pay, np.nan)
    short_pay = np.where(valid, short_pay, np.nan)

    out = pd.DataFrame(index=df.index)
    out[f"br_side_h{h}"] = pd.arrays.IntegerArray(np.where(valid, side, 0).astype(np.int8), ~valid)
    out[f"br_tau_h{h}"] = pd.arrays.IntegerArray(np.where(valid, tau, 0).astype(np.int8), ~valid)
    out[f"br_b_h{h}"] = np.where(valid, b, np.nan)
    out[f"br_long_h{h}"] = long_pay
    out[f"br_short_h{h}"] = short_pay
    return out


def barrier_race_labels(
    df: pd.DataFrame,
    h: int,
    k: float = 1.0,
    vol_window: int = 20,
    cost_floor: float = 0.0,
) -> pd.DataFrame:
    """Barrier-race labels for one instrument (``df`` sorted ascending, columns high/low/close).

    Returns a DataFrame indexed like ``df`` with columns
    ``br_side_h{h}`` (nullable Int8), ``br_tau_h{h}`` (nullable Int8), ``br_b_h{h}`` (float),
    ``br_long_h{h}``, ``br_short_h{h}`` (simple-return payoffs, see module docstring).
    """
    h = _validate(df, h)
    k = float(k)
    if not np.isfinite(k) or k < 0:
        raise ValueError(f"k must be finite and >= 0, got {k!r}")
    close = df["close"].to_numpy(dtype=np.float64)
    sigma = _sigma_from_close(close, int(vol_window))
    b = np.maximum(k * sigma * np.sqrt(h), float(cost_floor))
    return _race_from_barrier(df, h, b)


def barrier_race_from_barrier(df: pd.DataFrame, h: int, b) -> pd.DataFrame:
    """Barrier-race labels for a pre-computed log barrier width ``b`` (length len(df)).

    Use this when the barrier scale comes from elsewhere, e.g. ``b = k * sigma_combo_h`` from
    ``skuld.volmodels``; NaN entries give NA / NaN labels. Same output columns as
    ``barrier_race_labels``.
    """
    h = _validate(df, h)
    b = np.asarray(b, dtype=np.float64)
    if b.shape != (len(df),):
        raise ValueError(f"b must have length {len(df)}, got shape {b.shape}")
    return _race_from_barrier(df, h, b)
