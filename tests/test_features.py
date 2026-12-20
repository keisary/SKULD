"""Tests for skuld.features — causal feature library contract."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = str(ROOT / "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from skuld.features import FEATURE_COLS, WARMUP, compute_features  # noqa: E402

REQUIRED_COLS = [
    "ret_1", "ret_2", "ret_3", "ret_5", "ret_10", "ret_20", "ret_60",
    "oc_ret", "gap", "hl_range", "body_frac", "upper_wick", "lower_wick",
    "rv_5", "rv_10", "rv_20", "rv_60", "parkinson_20", "garman_klass_20",
    "atr_14_pct", "vol_of_vol_20_60", "range_ratio_20",
    "rsi_14", "stoch_k_14", "stoch_d_3", "macd_hist_pct", "bb_z_20",
    "sma_ratio_20_60", "zscore_20", "zscore_50", "drawdown_20", "drawup_20",
    "lvol", "lvol_z_20", "vol_ratio_20", "dlogvol_1",
    "dow", "dom", "month", "hour", "hour_sin", "hour_cos",
]


def make_bars(n: int = 320, tf: str = "1d", seed: int = 0, start: str = "2020-01-02") -> pd.DataFrame:
    """Synthetic valid OHLCV bars (random walk, high >= max(o,c), low <= min(o,c))."""
    rng = np.random.default_rng(seed)
    if tf == "1d":
        idx = pd.bdate_range(start, periods=n, tz="UTC")
    else:
        idx = pd.date_range(start, periods=n, freq="h", tz="UTC")
    idx = idx.rename("timestamp")

    log_ret = rng.normal(0.0, 0.01, size=n)
    close = 100.0 * np.exp(np.cumsum(log_ret))
    prev_close = np.concatenate(([100.0], close[:-1]))
    open_ = prev_close * np.exp(rng.normal(0.0, 0.0005, size=n))
    body_hi = np.maximum(open_, close)
    body_lo = np.minimum(open_, close)
    high = body_hi * (1.0 + rng.uniform(0.0001, 0.004, size=n))
    low = body_lo * (1.0 - rng.uniform(0.0001, 0.004, size=n))
    volume = rng.uniform(1e3, 1e5, size=n)
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=idx,
    )


def make_flat_bars(n: int = 220, price: float = 50.0, volume: float = 0.0, tf: str = "1d") -> pd.DataFrame:
    """Constant-price bars (high == low == open == close)."""
    if tf == "1d":
        idx = pd.bdate_range("2021-01-04", periods=n, tz="UTC")
    else:
        idx = pd.date_range("2021-01-04", periods=n, freq="h", tz="UTC")
    idx = idx.rename("timestamp")
    data = {col: np.full(n, price, dtype="float64") for col in ("open", "high", "low", "close")}
    data["volume"] = np.full(n, volume, dtype="float64")
    return pd.DataFrame(data, index=idx)


# --- contract exports -------------------------------------------------------

def test_feature_cols_contract():
    assert isinstance(FEATURE_COLS, list)
    assert all(isinstance(c, str) for c in FEATURE_COLS)
    assert len(FEATURE_COLS) == len(set(FEATURE_COLS)) == len(REQUIRED_COLS) == 42
    assert set(FEATURE_COLS) == set(REQUIRED_COLS)
    assert isinstance(WARMUP, int) and not isinstance(WARMUP, bool)
    assert WARMUP >= 80


@pytest.mark.parametrize("tf", ["1d", "1h"])
def test_columns_dtypes_no_inf(tf):
    df = make_bars(320, tf, seed=1)
    out = compute_features(df, tf)
    assert isinstance(out, pd.DataFrame)
    assert list(out.columns) == FEATURE_COLS
    assert len(out) == len(df)
    for col in out.columns:
        assert pd.api.types.is_float_dtype(out[col]), col
        assert pd.api.types.is_numeric_dtype(out[col]), col
    arr = out.to_numpy(dtype="float64")
    assert not np.isinf(arr).any()
    assert np.isfinite(arr[WARMUP:]).all()


# --- causality / truncation -------------------------------------------------

@pytest.mark.parametrize("tf", ["1d", "1h"])
@pytest.mark.parametrize("t", [5, 30, 79, 90, 150, 250])
def test_truncation_causality(tf, t):
    df = make_bars(320, tf, seed=11)
    full = compute_features(df, tf)
    part = compute_features(df.iloc[: t + 1], tf)
    assert list(part.columns) == FEATURE_COLS
    assert len(part) == t + 1
    a = full.iloc[t].to_numpy(dtype="float64")
    b = part.iloc[t].to_numpy(dtype="float64")
    # NaN pattern must match too (np.testing.assert_allclose with equal_nan=True checks both)
    for i, col in enumerate(FEATURE_COLS):
        if np.isnan(a[i]) or np.isnan(b[i]):
            assert np.isnan(a[i]) and np.isnan(b[i]), f"{col} at t={t}: {a[i]} vs {b[i]}"
        else:
            assert b[i] == pytest.approx(a[i], rel=0.0, abs=1e-6), f"{col} at t={t}"


# --- warmup -----------------------------------------------------------------

@pytest.mark.parametrize("tf", ["1d", "1h"])
def test_warmup_nan_only_in_first_rows(tf):
    df = make_bars(320, tf, seed=3)
    out = compute_features(df, tf)
    arr = out.to_numpy(dtype="float64")
    assert not np.isinf(arr).any()
    nan_rows = np.isnan(arr).any(axis=1)
    # NaNs only within the first WARMUP rows
    assert not nan_rows[WARMUP:].any()
    # ... and all finite from row WARMUP onward
    assert np.isfinite(arr[WARMUP:]).all()
    # sanity: warmup really does contain NaNs (features actually use history)
    assert nan_rows[:WARMUP].any()


def test_warmup_flat_bars():
    df = make_flat_bars(220)
    out = compute_features(df, "1d")
    arr = out.to_numpy(dtype="float64")
    assert not np.isinf(arr).any()
    assert not np.isnan(arr).any(axis=1)[WARMUP:].any()
    assert WARMUP == 80
    assert np.isnan(arr).any(axis=0).sum() >= 1


# --- sanity ranges ----------------------------------------------------------

@pytest.mark.parametrize("tf", ["1d", "1h"])
def test_sanity_ranges(tf):
    df = make_bars(450, tf, seed=5)
    out = compute_features(df, tf)
    assert not np.isinf(out.to_numpy(dtype="float64")).any()
    v = out.iloc[WARMUP:]
    assert len(v) > 0
    assert v["rsi_14"].between(0.0, 100.0).all()
    assert v["stoch_k_14"].between(0.0, 1.0).all()
    assert v["stoch_d_3"].between(0.0, 1.0).all()
    for col in ("body_frac", "upper_wick", "lower_wick"):
        assert v[col].between(0.0, 1.0).all(), col
    wick_sum = v["upper_wick"] + v["lower_wick"] + v["body_frac"]
    assert (wick_sum <= 1.0 + 1e-6).all()
    assert (wick_sum >= 1.0 - 1e-6).all()  # valid bars: fractions partition the range
    assert (v["drawdown_20"] <= 0.0).all()
    assert (v["drawup_20"] >= 0.0).all()
    assert (v["hl_range"] >= 0.0).all()
    assert (v["rv_5"] >= 0.0).all()
    assert (v["rv_10"] >= 0.0).all()
    assert (v["rv_20"] >= 0.0).all()
    assert (v["rv_60"] >= 0.0).all()
    assert (v["parkinson_20"] >= 0.0).all()
    assert (v["garman_klass_20"] >= 0.0).all()
    assert (v["atr_14_pct"] >= 0.0).all()
    assert (v["vol_of_vol_20_60"] >= 0.0).all()
    assert (v["range_ratio_20"] >= 0.0).all()
    assert v["hour_sin"].between(-1.0, 1.0).all()
    assert v["hour_cos"].between(-1.0, 1.0).all()
    assert v["dow"].between(0, 6).all()
    assert v["dom"].between(1, 31).all()
    assert v["month"].between(1, 12).all()
    assert v["hour"].between(0, 23).all()


# --- flat bars --------------------------------------------------------------

@pytest.mark.parametrize("tf", ["1d", "1h"])
@pytest.mark.parametrize("volume", [0.0, 1000.0])
def test_flat_bars_safety(tf, volume):
    df = make_flat_bars(220, price=50.0, volume=volume, tf=tf)
    out = compute_features(df, tf)
    assert list(out.columns) == FEATURE_COLS
    arr = out.to_numpy(dtype="float64")
    assert not np.isinf(arr).any()
    assert not np.isnan(arr).any(axis=1)[WARMUP:].any()
    v = out.iloc[WARMUP:]
    assert np.isfinite(v.to_numpy(dtype="float64")).all()
    assert (v["body_frac"] == 0.0).all()
    assert (v["upper_wick"] == 0.0).all()
    assert (v["lower_wick"] == 0.0).all()
    assert (v["hl_range"] == 0.0).all()
    assert (v["gap"] == 0.0).all()
    assert (v["oc_ret"] == 0.0).all()
    assert (v["rsi_14"] == 50.0).all()
    assert (v["stoch_k_14"] == 0.5).all()
    assert (v["stoch_d_3"] == 0.5).all()
    assert (v["drawdown_20"] == 0.0).all()
    assert (v["drawup_20"] == 0.0).all()
    assert (v["range_ratio_20"] == 1.0).all()
    assert (v["vol_ratio_20"] == 1.0).all()
    assert np.allclose(v["lvol"], np.log1p(volume))


def test_single_flat_bar_in_random_series():
    df = make_bars(260, "1h", seed=13)
    df.iloc[120, :4] = df.iloc[119]["close"]  # open = high = low = close
    df.iloc[120, 4] = 0.0
    out = compute_features(df, "1h")
    arr = out.to_numpy(dtype="float64")
    assert not np.isinf(arr).any()
    assert np.isfinite(arr[WARMUP:]).all()
    row = out.iloc[120]
    assert row["body_frac"] == 0.0
    assert row["upper_wick"] == 0.0
    assert row["lower_wick"] == 0.0
    assert row["hl_range"] == 0.0


# --- time features ----------------------------------------------------------

def test_time_features_1d():
    df = make_bars(150, "1d", seed=9)
    out = compute_features(df, "1d")
    idx = df.index
    assert (out["hour"] == 0.0).all()
    assert np.allclose(out["hour_sin"].to_numpy(), 0.0)
    assert np.allclose(out["hour_cos"].to_numpy(), 1.0)
    assert np.array_equal(out["dow"].to_numpy(), idx.day_of_week.to_numpy())
    assert np.array_equal(out["dom"].to_numpy(), idx.day.to_numpy())
    assert np.array_equal(out["month"].to_numpy(), idx.month.to_numpy())


def test_time_features_1h():
    df = make_bars(150, "1h", seed=10)
    out = compute_features(df, "1h")
    hours = df.index.hour.to_numpy(dtype="float64")
    assert np.array_equal(out["hour"].to_numpy(), hours)
    assert np.allclose(out["hour_sin"], np.sin(2 * np.pi * hours / 24.0))
    assert np.allclose(out["hour_cos"], np.cos(2 * np.pi * hours / 24.0))
    assert np.allclose(out["hour_sin"] ** 2 + out["hour_cos"] ** 2, 1.0)
    assert np.array_equal(out["dow"].to_numpy(), df.index.day_of_week.to_numpy())


# --- index preservation / input immutability --------------------------------

def test_index_preserved_and_input_not_mutated():
    df = make_bars(200, "1h", seed=7)
    before = df.copy(deep=True)
    out = compute_features(df, "1h")
    pd.testing.assert_frame_equal(df, before)
    assert isinstance(out.index, pd.DatetimeIndex)
    assert out.index.equals(df.index)
    assert out.index.name == "timestamp"
    assert out.index.tz is not None
    assert len(out) == len(df)


def test_hand_built_index_name_preserved():
    idx = pd.date_range("2024-01-01", periods=100, freq="D", tz="UTC", name="my_index")
    df = pd.DataFrame(
        {
            "open": np.linspace(10.0, 11.0, 100),
            "high": np.linspace(10.5, 11.5, 100),
            "low": np.linspace(9.5, 10.5, 100),
            "close": np.linspace(10.2, 11.2, 100),
            "volume": np.full(100, 5.0),
        },
        index=idx,
    )
    out = compute_features(df, "1d")
    assert out.index.equals(idx)
    assert out.index.name == "my_index"


# --- reference definitions on a real sample ---------------------------------

def test_reference_formulas():
    n = 120
    df = make_bars(n, "1h", seed=21)
    out = compute_features(df, "1h")
    o, h, l, c, v = (df[col].astype("float64") for col in ("open", "high", "low", "close", "volume"))
    logc = np.log(c)
    r1 = logc - logc.shift(1)
    t = 100

    assert out["ret_1"].iloc[t] == pytest.approx(np.log(c.iloc[t] / c.iloc[t - 1]))
    assert out["ret_5"].iloc[t] == pytest.approx(np.log(c.iloc[t] / c.iloc[t - 5]))
    assert out["ret_60"].iloc[t] == pytest.approx(np.log(c.iloc[t] / c.iloc[t - 60]))
    assert out["oc_ret"].iloc[t] == pytest.approx(np.log(c.iloc[t] / o.iloc[t]))
    assert out["gap"].iloc[t] == pytest.approx(np.log(o.iloc[t] / c.iloc[t - 1]))
    assert out["hl_range"].iloc[t] == pytest.approx(np.log(h.iloc[t] / l.iloc[t]))
    rng_t = h.iloc[t] - l.iloc[t]
    assert out["body_frac"].iloc[t] == pytest.approx(abs(c.iloc[t] - o.iloc[t]) / rng_t)
    assert out["upper_wick"].iloc[t] == pytest.approx((h.iloc[t] - max(o.iloc[t], c.iloc[t])) / rng_t)
    assert out["lower_wick"].iloc[t] == pytest.approx((min(o.iloc[t], c.iloc[t]) - l.iloc[t]) / rng_t)

    assert out["rv_5"].iloc[t] == pytest.approx(r1.iloc[t - 4: t + 1].std(ddof=0))
    assert out["rv_20"].iloc[t] == pytest.approx(r1.iloc[t - 19: t + 1].std(ddof=0))
    assert out["rv_60"].iloc[t] == pytest.approx(r1.iloc[t - 59: t + 1].std(ddof=0))

    ln2 = np.log(2.0)
    hl_t = np.log(h / l)
    park_series = (hl_t**2 / (4.0 * ln2)).iloc[t - 19: t + 1].mean()
    assert out["parkinson_20"].iloc[t] == pytest.approx(np.sqrt(park_series))
    gk_series = (
        0.5 * hl_t**2 - (2.0 * ln2 - 1.0) * np.log(c / o) ** 2
    ).iloc[t - 19: t + 1].mean()
    assert out["garman_klass_20"].iloc[t] == pytest.approx(np.sqrt(max(gk_series, 0.0)))

    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / 14.0, adjust=False).mean()
    assert out["atr_14_pct"].iloc[t] == pytest.approx(atr.iloc[t] / c.iloc[t])

    rv20 = r1.rolling(20, min_periods=20).std(ddof=0)
    assert out["vol_of_vol_20_60"].iloc[t] == pytest.approx(rv20.iloc[t - 59: t + 1].std(ddof=0))
    assert out["range_ratio_20"].iloc[t] == pytest.approx(
        hl_t.iloc[t] / hl_t.iloc[t - 19: t + 1].mean()
    )

    delta = c.diff()
    ag = delta.clip(lower=0.0).ewm(alpha=1.0 / 14.0, adjust=False).mean()
    al = (-delta).clip(lower=0.0).ewm(alpha=1.0 / 14.0, adjust=False).mean()
    rsi_ref = 100.0 - 100.0 / (1.0 + ag.iloc[t] / al.iloc[t])
    assert out["rsi_14"].iloc[t] == pytest.approx(rsi_ref, rel=1e-9)

    hh = h.rolling(14, min_periods=14).max()
    ll = l.rolling(14, min_periods=14).min()
    k_t = (c.iloc[t] - ll.iloc[t]) / (hh.iloc[t] - ll.iloc[t])
    assert out["stoch_k_14"].iloc[t] == pytest.approx(k_t)
    k_series = (c - ll) / (hh - ll)
    assert out["stoch_d_3"].iloc[t] == pytest.approx(k_series.iloc[t - 2: t + 1].mean())

    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    sig = macd.ewm(span=9, adjust=False).mean()
    assert out["macd_hist_pct"].iloc[t] == pytest.approx((macd.iloc[t] - sig.iloc[t]) / c.iloc[t])

    sma20 = c.rolling(20, min_periods=20).mean()
    std20 = c.rolling(20, min_periods=20).std(ddof=0)
    assert out["bb_z_20"].iloc[t] == pytest.approx((c.iloc[t] - sma20.iloc[t]) / std20.iloc[t])
    sma60 = c.rolling(60, min_periods=60).mean()
    assert out["sma_ratio_20_60"].iloc[t] == pytest.approx(sma20.iloc[t] / sma60.iloc[t] - 1.0)
    sma50 = c.rolling(50, min_periods=50).mean()
    std50 = c.rolling(50, min_periods=50).std(ddof=0)
    assert out["zscore_20"].iloc[t] == pytest.approx((c.iloc[t] - sma20.iloc[t]) / std20.iloc[t])
    assert out["zscore_50"].iloc[t] == pytest.approx((c.iloc[t] - sma50.iloc[t]) / std50.iloc[t])
    assert out["drawdown_20"].iloc[t] == pytest.approx(
        c.iloc[t] / h.iloc[t - 19: t + 1].max() - 1.0
    )
    assert out["drawup_20"].iloc[t] == pytest.approx(
        c.iloc[t] / l.iloc[t - 19: t + 1].min() - 1.0
    )

    lvol = np.log1p(v)
    assert out["lvol"].iloc[t] == pytest.approx(lvol.iloc[t])
    assert out["lvol_z_20"].iloc[t] == pytest.approx(
        (lvol.iloc[t] - lvol.iloc[t - 19: t + 1].mean()) / lvol.iloc[t - 19: t + 1].std(ddof=0)
    )
    assert out["vol_ratio_20"].iloc[t] == pytest.approx(v.iloc[t] / v.iloc[t - 19: t + 1].mean())
    assert out["dlogvol_1"].iloc[t] == pytest.approx(lvol.iloc[t] - lvol.iloc[t - 1])


# --- validation / edge cases ------------------------------------------------

def test_invalid_tf_raises():
    df = make_bars(100, "1d", seed=0)
    with pytest.raises(ValueError):
        compute_features(df, "5m")
    with pytest.raises(ValueError):
        compute_features(df, "1D")


def test_missing_column_raises():
    df = make_bars(100, "1d", seed=0).drop(columns=["volume"])
    with pytest.raises(KeyError):
        compute_features(df, "1d")


def test_empty_frame():
    df = make_bars(10, "1d", seed=0).iloc[:0]
    out = compute_features(df, "1d")
    assert list(out.columns) == FEATURE_COLS
    assert len(out) == 0
    assert out.index.equals(df.index)
