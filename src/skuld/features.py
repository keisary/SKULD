"""Causal feature library for SKULD.

``compute_features(df, tf)`` turns validated OHLCV bars (index: tz-aware UTC
``DatetimeIndex``, columns ``open, high, low, close, volume``) into a strictly
causal feature matrix: the value at row ``t`` uses only rows ``<= t``.

All computations are vectorized pandas/numpy; no Python loop over rows.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["FEATURE_COLS", "WARMUP", "compute_features"]

# Longest chain: ret_1 -> rv_20 (window 20) -> vol_of_vol_20_60 (window 60),
# first finite at row index 79 (0-based); WARMUP >= 80 per contract.
WARMUP: int = 80

FEATURE_COLS: list[str] = [
    # returns: log(close_t / close_{t-l})
    "ret_1",
    "ret_2",
    "ret_3",
    "ret_5",
    "ret_10",
    "ret_20",
    "ret_60",
    # candle shape
    "oc_ret",
    "gap",
    "hl_range",
    "body_frac",
    "upper_wick",
    "lower_wick",
    # volatility
    "rv_5",
    "rv_10",
    "rv_20",
    "rv_60",
    "parkinson_20",
    "garman_klass_20",
    "atr_14_pct",
    "vol_of_vol_20_60",
    "range_ratio_20",
    # momentum / trend
    "rsi_14",
    "stoch_k_14",
    "stoch_d_3",
    "macd_hist_pct",
    "bb_z_20",
    "sma_ratio_20_60",
    "zscore_20",
    "zscore_50",
    "drawdown_20",
    "drawup_20",
    # volume
    "lvol",
    "lvol_z_20",
    "vol_ratio_20",
    "dlogvol_1",
    # time (UTC)
    "dow",
    "dom",
    "month",
    "hour",
    "hour_sin",
    "hour_cos",
]

_RETURN_LAGS: tuple[int, ...] = (1, 2, 3, 5, 10, 20, 60)
_RV_WINDOWS: tuple[int, ...] = (5, 10, 20, 60)
_TWO_PI: float = 2.0 * np.pi
_LN2: float = float(np.log(2.0))
_ATR_ALPHA: float = 1.0 / 14.0
_VALID_TFS: tuple[str, ...] = ("1d", "1h")
_REQUIRED_COLS: tuple[str, ...] = ("open", "high", "low", "close", "volume")


def _safe_div(num: pd.Series, den: pd.Series, neutral: float = 0.0) -> pd.Series:
    """Divide ``num`` by ``den``; where ``den == 0`` return ``neutral``.

    NaNs in ``den`` (e.g. rolling warmup) stay NaN, so warmup NaNs are preserved.
    """
    zero = den == 0.0
    out = num / den.mask(zero)
    return out.mask(zero, neutral)


def _rolling_zscore(x: pd.Series, window: int) -> pd.Series:
    """(x - rolling mean) / rolling std (ddof=0); 0 where std == 0."""
    mean = x.rolling(window, min_periods=window).mean()
    std = x.rolling(window, min_periods=window).std(ddof=0)
    return _safe_div(x - mean, std, 0.0)


def _validate(df: pd.DataFrame, tf: str) -> None:
    if tf not in _VALID_TFS:
        raise ValueError(f"unsupported timeframe {tf!r}; expected one of {_VALID_TFS}")
    missing = [col for col in _REQUIRED_COLS if col not in df.columns]
    if missing:
        raise KeyError(f"missing required columns: {missing}")
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("df.index must be a pandas DatetimeIndex")


def compute_features(df: pd.DataFrame, tf: str) -> pd.DataFrame:
    """Compute the causal SKULD feature matrix.

    Parameters
    ----------
    df : DataFrame
        Validated OHLCV bars, ascending tz-aware UTC ``DatetimeIndex``.
    tf : {"1d", "1h"}
        Bar timeframe. ``hour`` (and derived sin/cos) is 0 / 0 / 1 for ``"1d"``.

    Returns
    -------
    DataFrame
        Same index as ``df``, columns exactly ``FEATURE_COLS`` (float64).
        NaNs only within the first ``WARMUP`` rows; never +/-inf.
    """
    _validate(df, tf)
    if len(df) == 0:
        return pd.DataFrame(index=df.index, columns=FEATURE_COLS, dtype="float64")

    o = df["open"].astype("float64")
    h = df["high"].astype("float64")
    l = df["low"].astype("float64")
    c = df["close"].astype("float64")
    v = df["volume"].astype("float64")

    f: dict[str, pd.Series] = {}

    # ------------------------------------------------------------------ returns
    logc = np.log(c)
    log_o = np.log(o)
    for lag in _RETURN_LAGS:
        f[f"ret_{lag}"] = logc - logc.shift(lag)

    # ------------------------------------------------------------------- candle
    f["oc_ret"] = logc - log_o
    f["gap"] = log_o - logc.shift(1)
    log_hl = np.log(h / l)
    f["hl_range"] = log_hl
    rng = h - l
    abs_body = (c - o).abs()
    hi_body = np.maximum(o, c)
    lo_body = np.minimum(o, c)
    f["body_frac"] = _safe_div(abs_body, rng, 0.0).clip(0.0, 1.0)
    f["upper_wick"] = _safe_div(h - hi_body, rng, 0.0).clip(0.0, 1.0)
    f["lower_wick"] = _safe_div(lo_body - l, rng, 0.0).clip(0.0, 1.0)

    # --------------------------------------------------------------- volatility
    ret1 = logc - logc.shift(1)
    rvs: dict[int, pd.Series] = {}
    for w in _RV_WINDOWS:
        rv = ret1.rolling(w, min_periods=w).std(ddof=0)
        rvs[w] = rv
        f[f"rv_{w}"] = rv

    park = (log_hl**2 / (4.0 * _LN2)).rolling(20, min_periods=20).mean()
    f["parkinson_20"] = np.sqrt(park.clip(lower=0.0))

    log_co = logc - log_o
    gk = (
        0.5 * log_hl**2 - (2.0 * _LN2 - 1.0) * log_co**2
    ).rolling(20, min_periods=20).mean()
    f["garman_klass_20"] = np.sqrt(gk.clip(lower=0.0))

    prev_c = c.shift(1)
    tr = pd.concat(
        [(h - l), (h - prev_c).abs(), (l - prev_c).abs()], axis=1
    ).max(axis=1)
    atr = tr.ewm(alpha=_ATR_ALPHA, adjust=False).mean()
    f["atr_14_pct"] = atr / c

    f["vol_of_vol_20_60"] = rvs[20].rolling(60, min_periods=60).std(ddof=0)
    hl_mean20 = log_hl.rolling(20, min_periods=20).mean()
    f["range_ratio_20"] = _safe_div(log_hl, hl_mean20, 1.0)

    # ----------------------------------------------------------------- momentum
    delta = c.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / 14.0, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / 14.0, adjust=False).mean()
    # 100*avg_gain/(avg_gain+avg_loss) == 100 - 100/(1+RS); 50 where both are 0.
    f["rsi_14"] = _safe_div(100.0 * avg_gain, avg_gain + avg_loss, 50.0).clip(0.0, 100.0)

    hh14 = h.rolling(14, min_periods=14).max()
    ll14 = l.rolling(14, min_periods=14).min()
    stoch_k = _safe_div(c - ll14, hh14 - ll14, 0.5).clip(0.0, 1.0)
    f["stoch_k_14"] = stoch_k
    f["stoch_d_3"] = stoch_k.rolling(3, min_periods=3).mean().clip(0.0, 1.0)

    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    f["macd_hist_pct"] = (macd - signal) / c

    sma20 = c.rolling(20, min_periods=20).mean()
    std20 = c.rolling(20, min_periods=20).std(ddof=0)
    f["bb_z_20"] = _safe_div(c - sma20, std20, 0.0)
    sma60 = c.rolling(60, min_periods=60).mean()
    f["sma_ratio_20_60"] = sma20 / sma60 - 1.0
    f["zscore_20"] = _rolling_zscore(c, 20)
    f["zscore_50"] = _rolling_zscore(c, 50)

    max_h20 = h.rolling(20, min_periods=20).max()
    min_l20 = l.rolling(20, min_periods=20).min()
    f["drawdown_20"] = (c / max_h20 - 1.0).clip(upper=0.0)
    f["drawup_20"] = (c / min_l20 - 1.0).clip(lower=0.0)

    # ------------------------------------------------------------------- volume
    lvol = np.log1p(v)
    f["lvol"] = lvol
    f["lvol_z_20"] = _rolling_zscore(lvol, 20)
    vol_mean20 = v.rolling(20, min_periods=20).mean()
    f["vol_ratio_20"] = _safe_div(v, vol_mean20, 1.0)
    f["dlogvol_1"] = lvol - lvol.shift(1)

    # --------------------------------------------------------------------- time
    idx = df.index
    if tf == "1d":
        hour = pd.Series(0.0, index=idx, dtype="float64")
    else:
        hour = pd.Series(idx.hour, index=idx, dtype="float64")
    f["dow"] = pd.Series(idx.day_of_week, index=idx, dtype="float64")
    f["dom"] = pd.Series(idx.day, index=idx, dtype="float64")
    f["month"] = pd.Series(idx.month, index=idx, dtype="float64")
    f["hour"] = hour
    f["hour_sin"] = np.sin(_TWO_PI * hour / 24.0)
    f["hour_cos"] = np.cos(_TWO_PI * hour / 24.0)

    out = pd.DataFrame(f, index=df.index, columns=FEATURE_COLS, dtype="float64")
    # Defensive: never emit +/-inf even on pathological inputs.
    out = out.replace([np.inf, -np.inf], np.nan)
    return out
