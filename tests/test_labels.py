"""Tests for skuld.labels: forward returns, z-scores, direction, triple barrier, excursions.

Hand-built deterministic OHLC series with exact expected values, plus a real-data sanity
check on EUR-USD 1d (h=5, k=1.0) and a 75k-row timing guard.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from skuld.labels import compute_labels  # noqa: E402

EURUSD_1D = ROOT / "data" / "bars" / "1d" / "EUR-USD" / "bid.parquet"

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
A = 0.01  # 1 % log-return amplitude for the hand-built barrier scenarios
# Prefix closes [100, 100*e^A, 100]: returns +A then -A, so at t=T=2 (vol_window=2)
# sigma_2 = A exactly (up to float noise) and close_2 = 100.
PREFIX_CLOSES = [100.0, 100.0 * float(np.exp(A)), 100.0]
T = 2
PROPS = ("r", "z", "dir", "tb", "M", "m")


def _frame(closes, highs=None, lows=None) -> pd.DataFrame:
    """Build a valid OHLC frame (open == close) on a daily UTC index."""
    closes = np.asarray(closes, dtype=np.float64)
    n = closes.size
    idx = pd.date_range("2024-01-01", periods=n, freq="D", tz="UTC", name="timestamp")
    highs = closes.copy() if highs is None else np.asarray(highs, dtype=np.float64)
    lows = closes.copy() if lows is None else np.asarray(lows, dtype=np.float64)
    assert np.all(highs >= closes) and np.all(lows <= closes) and np.all(highs >= lows)
    return pd.DataFrame(
        {"open": closes, "high": highs, "low": lows, "close": closes, "volume": np.full(n, 10.0)},
        index=idx,
    )


def _alt_closes(n: int, a: float = 0.001, base: float = 100.0) -> np.ndarray:
    """Geometric series with alternating 1-bar log returns +a, -a, +a, ..."""
    t = np.arange(1, n)
    signs = np.where(t % 2 == 1, 1.0, -1.0)
    logret = np.concatenate(([0.0], signs * a))
    return base * np.exp(np.cumsum(logret))


def _bar(up: float, dn: float, kind: str) -> tuple[float, float, float]:
    """Future bar (high, low, close) relative to the barriers, with a 1e-6 safety margin."""
    if kind == "in":  # strictly inside both barriers
        hi, lo = up * (1 - 1e-6), dn * (1 + 1e-6)
    elif kind == "up":  # touches only the upper barrier
        hi, lo = up * (1 + 1e-6), dn * (1 + 1e-6)
    elif kind == "dn":  # touches only the lower barrier
        hi, lo = up * (1 - 1e-6), dn * (1 - 1e-6)
    elif kind == "both":  # touches lower AND upper in the same bar
        hi, lo = up * (1 + 1e-6), dn * (1 - 1e-6)
    else:  # pragma: no cover
        raise ValueError(kind)
    return hi, lo, 100.0


def _tb_frame(h: int, kinds: list[str], barrier_k: float = 1.0) -> pd.DataFrame:
    up = 100.0 * np.exp(barrier_k * A * np.sqrt(h))
    dn = 100.0 * np.exp(-barrier_k * A * np.sqrt(h))
    closes = list(PREFIX_CLOSES)
    highs = list(PREFIX_CLOSES)
    lows = list(PREFIX_CLOSES)
    for kind in kinds:
        hi, lo, cl = _bar(up, dn, kind)
        highs.append(hi)
        lows.append(lo)
        closes.append(cl)
    return _frame(closes, highs, lows)


# ---------------------------------------------------------------------------
# 1. hand-built bullish path: tb=+1, exact r, M, m
# ---------------------------------------------------------------------------
def test_bullish_path_exact_labels():
    h = 2
    up = 100.0 * np.exp(A * np.sqrt(h))
    hi_t3 = up * (1 + 1e-6)
    hi_t4 = 100.9
    closes = PREFIX_CLOSES + [100.4, 100.5]
    highs = PREFIX_CLOSES + [hi_t3, hi_t4]
    lows = PREFIX_CLOSES + [99.2, 99.0]
    df = _frame(closes, highs, lows)

    out = compute_labels(df, [h], barrier_k=1.0, vol_window=2)
    row = out.iloc[T]

    assert int(row[f"tb_h{h}"]) == 1
    assert int(row[f"dir_h{h}"]) == 1
    assert row[f"r_h{h}"] == pytest.approx(np.log(100.5 / 100.0), abs=1e-12)
    # M = max over j=1..h of log(high/close_t) -> bar t+1 carries the max
    assert row[f"M_h{h}"] == pytest.approx(np.log(hi_t3 / 100.0), abs=1e-12)
    # m = min over j=1..h of log(low/close_t) -> bar t+2 carries the min
    assert row[f"m_h{h}"] == pytest.approx(np.log(99.0 / 100.0), abs=1e-12)


# ---------------------------------------------------------------------------
# 2. bearish path -> tb=-1; flat path -> tb=0; double touch -> tb=-2
# ---------------------------------------------------------------------------
def test_bearish_path_exact_labels():
    h = 3
    dn = 100.0 * np.exp(-A * np.sqrt(h))
    lo_t3 = dn * (1 - 1e-6)
    closes = PREFIX_CLOSES + [99.7, 99.8, 99.5]
    highs = PREFIX_CLOSES + [100.4, 100.9, 100.5]
    lows = PREFIX_CLOSES + [lo_t3, 99.6, 99.4]
    df = _frame(closes, highs, lows)

    out = compute_labels(df, [h], barrier_k=1.0, vol_window=2)
    row = out.iloc[T]

    assert int(row[f"tb_h{h}"]) == -1
    assert int(row[f"dir_h{h}"]) == 0
    assert row[f"r_h{h}"] == pytest.approx(np.log(99.5 / 100.0), abs=1e-12)
    assert row[f"M_h{h}"] == pytest.approx(np.log(100.9 / 100.0), abs=1e-12)
    assert row[f"m_h{h}"] == pytest.approx(np.log(lo_t3 / 100.0), abs=1e-12)


def test_excursions_max_min_over_horizon():
    h = 4
    up = 100.0 * np.exp(A * np.sqrt(h))
    dn = 100.0 * np.exp(-A * np.sqrt(h))
    highs_f = [100.4, 100.9, 100.2, 100.6]
    lows_f = [99.8, 99.4, 99.0, 99.5]
    closes_f = [100.2, 100.5, 99.9, 100.1]
    assert np.all(np.array(highs_f) < up) and np.all(np.array(lows_f) > dn)
    df = _frame(PREFIX_CLOSES + closes_f, PREFIX_CLOSES + highs_f, PREFIX_CLOSES + lows_f)

    out = compute_labels(df, [h], barrier_k=1.0, vol_window=2)
    row = out.iloc[T]

    assert int(row[f"tb_h{h}"]) == 0  # HOLD: no barrier touched in h bars
    assert row[f"M_h{h}"] == pytest.approx(np.log(100.9 / 100.0), abs=1e-12)
    assert row[f"m_h{h}"] == pytest.approx(np.log(99.0 / 100.0), abs=1e-12)
    r = row[f"r_h{h}"]
    assert row[f"m_h{h}"] <= r <= row[f"M_h{h}"]


# ---------------------------------------------------------------------------
# 3. scan order matters: first touch wins, same-bar double touch -> -2
# ---------------------------------------------------------------------------
TB_CASES = [
    # h, path kinds for j=1.., expected tb at t=T
    (1, ["up"], 1),
    (1, ["dn"], -1),
    (1, ["in"], 0),
    (1, ["both"], -2),
    (3, ["in", "up", "dn"], 1),        # upper at j=2 wins over lower at j=3
    (3, ["in", "dn", "up"], -1),       # lower at j=2 wins over upper at j=3
    (3, ["up", "both", "both"], 1),    # scan stops at first touch (j=1)
    (3, ["dn", "both", "both"], -1),   # scan stops at first touch (j=1)
    (3, ["both", "up", "in"], -2),     # ambiguous first stops everything
    (3, ["in", "in", "both"], -2),     # ambiguous on the last bar
    (2, ["in", "in", "up"], 0),        # touch at j=3 is beyond horizon h=2
    (3, ["in", "in", "in"], 0),        # HOLD after h bars
]


@pytest.mark.parametrize("h,kinds,expected", TB_CASES)
def test_triple_barrier_scan_order(h, kinds, expected):
    df = _tb_frame(h, kinds)
    out = compute_labels(df, [h], barrier_k=1.0, vol_window=2)
    val = out[f"tb_h{h}"].iloc[T]
    assert not pd.isna(val)
    assert int(val) == expected


# ---------------------------------------------------------------------------
# 4. z_h equals r / (sigma*sqrt(h)) on a constant-vol series; clipped at +/-10
# ---------------------------------------------------------------------------
def test_z_equals_r_over_sigma_sqrt_h_constant_vol():
    n = 50
    a = 0.001
    closes = _alt_closes(n, a)
    df = _frame(closes)  # alternating returns +/-a, vol_window=2 -> sigma_t = a for t >= 2
    horizons = [1, 3, 5]
    out = compute_labels(df, horizons, barrier_k=1.0, vol_window=2)

    for h in horizons:
        r = out[f"r_h{h}"]
        z = out[f"z_h{h}"]
        for t in range(2, n - h):
            expected_r = np.log(closes[t + h] / closes[t])
            assert r.iloc[t] == pytest.approx(expected_r, abs=1e-12)
            expected_z = expected_r / (a * np.sqrt(h) + 1e-12)
            assert z.iloc[t] == pytest.approx(expected_z, rel=1e-9, abs=1e-9)
        # r exists from t=0 (no sigma dependency); z is NaN during the sigma warmup
        assert r.iloc[:2].notna().all()
        assert z.iloc[:2].isna().all()
        # tail
        assert r.iloc[n - h:].isna().all()
        assert z.iloc[n - h:].isna().all()


def _jump_closes(factor: float, a: float = 0.001, n: int = 10) -> np.ndarray:
    """Alternating +/-a returns for t=1..7, a log(factor) jump at t=8, flat at t=9."""
    rets = np.zeros(n)
    for t in range(1, 8):
        rets[t] = a if t % 2 == 1 else -a
    rets[8] = np.log(factor)
    rets[9] = 0.0
    return 100.0 * np.exp(np.cumsum(rets))


def test_z_clipped_at_ten_both_sides():
    for factor, expected in ((20.0, 10.0), (1.0 / 20.0, -10.0)):
        closes = _jump_closes(factor)
        df = _frame(closes)
        out = compute_labels(df, [1], barrier_k=1.0, vol_window=2)
        # at t=7 sigma_7 = a (returns at t=6,7 are -a, +a); the +log(20) jump is at t=8
        assert out["z_h1"].iloc[7] == expected
        raw = np.log(closes[8] / closes[7]) / (0.001 + 1e-12)
        assert abs(raw) > 100.0  # unclipped value far outside [-10, 10]


# ---------------------------------------------------------------------------
# 5. exact tail NaNs and warmup NaNs
# ---------------------------------------------------------------------------
def test_tail_and_warmup_nans():
    n = 30
    vol_window = 3
    h = 4
    df = _frame(_alt_closes(n, 0.001))
    out = compute_labels(df, [h], barrier_k=1.0, vol_window=vol_window)

    r, z = out[f"r_h{h}"], out[f"z_h{h}"]
    d, tb = out[f"dir_h{h}"], out[f"tb_h{h}"]
    M, m = out[f"M_h{h}"], out[f"m_h{h}"]

    # tail: the last h rows are undefined for every column
    for s in (r, z, M, m, d, tb):
        assert s.iloc[n - h:].isna().all()
    # no hole before the tail for r/dir/M/m
    for s in (r, M, m, d):
        assert s.iloc[: n - h].notna().all()
    assert set(d.dropna().astype(int).unique()) <= {0, 1}
    # z and tb are NaN for the first vol_window rows (sigma_t undefined) ...
    assert z.iloc[:vol_window].isna().all()
    assert tb.iloc[:vol_window].isna().all()
    # ... and defined for exactly [vol_window, n - 1 - h]
    assert z.iloc[vol_window: n - h].notna().all()
    assert tb.iloc[vol_window: n - h].notna().all()
    assert not pd.isna(z.iloc[n - 1 - h])
    assert not pd.isna(tb.iloc[n - 1 - h])
    assert pd.isna(z.iloc[n - h])
    assert pd.isna(tb.iloc[n - h])


# ---------------------------------------------------------------------------
# 6. dir consistency; M>=0, m<=0, r in [m, M]
# ---------------------------------------------------------------------------
def test_dir_and_excursion_invariants_synthetic():
    n = 120
    rng = np.random.default_rng(42)
    closes = 1.2 * np.exp(np.cumsum(rng.normal(0.0, 0.006, n)))
    closes[60:81] = closes[59]  # flat segment -> exact r == 0 ties (dir must be 0)
    highs = closes * (1.0 + np.abs(rng.normal(0.0, 0.002, n)))
    lows = closes * (1.0 - np.abs(rng.normal(0.0, 0.002, n)))
    df = _frame(closes, highs, lows)

    hs = [1, 5, 20]
    out = compute_labels(df, hs, barrier_k=1.0, vol_window=10)
    for h in hs:
        r = out[f"r_h{h}"]
        d = out[f"dir_h{h}"]
        M = out[f"M_h{h}"]
        m = out[f"m_h{h}"]
        fin = r.notna()

        assert d[fin].isin([0, 1]).all()
        assert (d[fin].astype(int) == (r[fin] > 0).astype(int)).all()
        assert d[r.isna()].isna().all()
        assert (M[fin] >= 0.0).all()
        assert (m[fin] <= 0.0).all()
        assert (r[fin] >= m[fin] - 1e-12).all()
        assert (r[fin] <= M[fin] + 1e-12).all()
        assert M[r.isna()].isna().all()
        assert m[r.isna()].isna().all()

        # exact zero-return ties inside the flat segment
        for t in range(60, 81 - h):
            assert r.iloc[t] == 0.0
            assert int(d.iloc[t]) == 0


# ---------------------------------------------------------------------------
# 7. input not mutated; index preserved; exact columns and dtypes
# ---------------------------------------------------------------------------
def test_input_not_mutated_and_index_preserved():
    n = 60
    closes = _alt_closes(n, 0.002)
    idx = pd.date_range("2023-03-01", periods=n, freq="B", tz="UTC", name="timestamp")
    df = pd.DataFrame(
        {
            "open": closes * 0.999,
            "high": closes * 1.001,
            "low": closes * 0.998,
            "close": closes,
            "volume": np.arange(n, dtype=float),
        },
        index=idx,
    )
    before = df.copy(deep=True)

    out = compute_labels(df, [1, 5], barrier_k=1.0, vol_window=5)

    pd.testing.assert_frame_equal(df, before)  # no mutation, no added columns
    assert out.index.equals(df.index)
    assert out.index.name == "timestamp"
    assert len(out) == len(df)
    expected_cols = [f"{p}_h{h}" for h in (1, 5) for p in PROPS]
    assert list(out.columns) == expected_cols


def test_dtypes_exact_columns():
    df = _frame(_alt_closes(30, 0.001))
    out = compute_labels(df, [2, 5], vol_window=3)
    assert list(out.columns) == [f"{p}_h{h}" for h in (2, 5) for p in PROPS]
    for h in (2, 5):
        for p in ("r", "z", "M", "m"):
            assert out[f"{p}_h{h}"].dtype == np.float64
        for p in ("dir", "tb"):
            assert isinstance(out[f"{p}_h{h}"].dtype, pd.Int8Dtype)


def test_validation_errors():
    df = _frame(_alt_closes(30, 0.001))
    with pytest.raises(ValueError):
        compute_labels(df, [0])
    with pytest.raises(ValueError):
        compute_labels(df, [1, 1])
    with pytest.raises(TypeError):
        compute_labels(df, [2.5])
    with pytest.raises(ValueError):
        compute_labels(df, [1], vol_window=0)
    with pytest.raises(ValueError):
        compute_labels(df, [1], barrier_k=-1.0)
    with pytest.raises(ValueError):
        compute_labels(df, [1], barrier_k=float("nan"))
    with pytest.raises(KeyError):
        compute_labels(df.drop(columns=["high"]), [1])


def test_empty_horizons_empty_frame_and_long_horizon():
    df = _frame(_alt_closes(10, 0.001))
    out = compute_labels(df, [])
    assert list(out.columns) == []
    assert out.index.equals(df.index)

    out0 = compute_labels(df.iloc[:0], [5], vol_window=3)
    assert len(out0) == 0
    assert list(out0.columns) == [f"{p}_h5" for p in PROPS]

    # horizon longer than the frame: everything undefined
    small = _frame(_alt_closes(4, 0.001))
    out_long = compute_labels(small, [10], vol_window=2)
    for p in PROPS:
        assert out_long[f"{p}_h10"].isna().all()


# ---------------------------------------------------------------------------
# 8. real data sanity: EUR-USD 1d, h=5, k=1.0
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not EURUSD_1D.exists(), reason="EUR-USD 1d parquet not available")
def test_eurusd_1d_h5_sanity():
    df = pd.read_parquet(EURUSD_1D)
    df.index = pd.to_datetime(df.index, utc=True)
    n = len(df)
    assert n > 1000
    h, k, w = 5, 1.0, 20

    t0 = time.perf_counter()
    out = compute_labels(df, [h], barrier_k=k, vol_window=w)
    elapsed = time.perf_counter() - t0

    assert list(out.columns) == [f"{p}_h{h}" for p in PROPS]
    assert out.index.equals(df.index)
    for p in ("r", "z", "M", "m"):
        assert not np.isinf(out[f"{p}_h{h}"].to_numpy(dtype=float)).any()

    r, z = out[f"r_h{h}"], out[f"z_h{h}"]
    d, tb = out[f"dir_h{h}"], out[f"tb_h{h}"]
    M, m = out[f"M_h{h}"], out[f"m_h{h}"]

    assert set(tb.dropna().astype(int).unique()) <= {-2, -1, 0, 1}
    # warmup and tail structure
    assert z.iloc[:w].isna().all() and tb.iloc[:w].isna().all()
    assert r.iloc[: n - h].notna().all() and d.iloc[: n - h].notna().all()
    for p in PROPS:
        assert out[f"{p}_h{h}"].iloc[n - h:].isna().all()
    assert int(tb.notna().sum()) == n - w - h
    # invariants
    fin = r.notna()
    assert (d[fin].astype(int) == (r[fin] > 0).astype(int)).all()
    assert (M[fin] >= 0.0).all() and (m[fin] <= 0.0).all()
    assert (r[fin] >= m[fin] - 1e-12).all() and (r[fin] <= M[fin] + 1e-12).all()
    # class shares
    counts = tb.dropna().astype(int).value_counts().sort_index()
    shares = counts / counts.sum()
    print("\nEUR-USD 1d h=5 k=1.0 rows:", n)
    print("EUR-USD 1d h=5 k=1.0 tb counts:", {int(c): int(v) for c, v in counts.items()})
    print(
        "EUR-USD 1d h=5 k=1.0 tb shares:",
        {int(c): round(float(v), 4) for c, v in shares.items()},
    )
    print(f"EUR-USD 1d h=5 elapsed: {elapsed:.4f}s")
    assert abs(float(shares.sum()) - 1.0) < 1e-12
    assert 0.15 < float(shares.get(1, 0.0)) < 0.45
    assert 0.15 < float(shares.get(-1, 0.0)) < 0.45
    assert 0.15 < float(shares.get(0, 0.0)) < 0.55
    assert float(shares.get(-2, 0.0)) < 0.02
    assert elapsed < 10.0


# ---------------------------------------------------------------------------
# 9. vectorised speed on 75k rows with horizons up to 60
# ---------------------------------------------------------------------------
def test_vectorised_75k_rows_speed():
    rng = np.random.default_rng(7)
    n = 75_000
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.001, n)))
    high = close * (1.0 + np.abs(rng.normal(0.0, 0.0005, n)))
    low = close * (1.0 - np.abs(rng.normal(0.0, 0.0005, n)))
    idx = pd.date_range("2015-01-01", periods=n, freq="h", tz="UTC", name="timestamp")
    df = pd.DataFrame(
        {"open": close, "high": high, "low": low, "close": close, "volume": 1.0}, index=idx
    )
    horizons = [1, 2, 3, 5, 10, 20, 60]

    t0 = time.perf_counter()
    out = compute_labels(df, horizons, barrier_k=1.0, vol_window=20)
    elapsed = time.perf_counter() - t0
    print(f"\n75k rows, {len(horizons)} horizons up to 60: {elapsed:.3f}s")

    assert out.shape == (n, 6 * len(horizons))
    assert elapsed < 10.0
    assert not np.isinf(out["z_h60"].to_numpy(dtype=float)).any()
    tb60 = out["tb_h60"]
    assert tb60.iloc[:20].isna().all()
    assert tb60.iloc[20: n - 60].notna().all()
    assert tb60.iloc[n - 60:].isna().all()
