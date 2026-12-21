"""Unit tests for src/skuld/barriers.py (barrier-race labels + time-to-hit + payoffs)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from skuld.barriers import barrier_race_labels


def _frame(high, low, close):
    idx = pd.date_range("2020-01-01", periods=len(close), freq="D", tz="UTC")
    return pd.DataFrame({"high": high, "low": low, "close": close}, index=idx)


def test_up_hit_first_and_tau():
    # n=8, vol_window=2 -> sigma defined from row 2; h=3 -> valid rows 2..4
    close = [100.0] * 8
    high = [100.0, 100.0, 100.0, 100.0, 102.0, 100.0, 100.0, 100.0]
    low = [100.0, 100.0, 100.0, 99.5, 101.0, 100.0, 100.0, 100.0]
    out = barrier_race_labels(_frame(high, low, close), h=3, k=1.0, vol_window=2, cost_floor=0.01)
    side, tau = out["br_side_h3"], out["br_tau_h3"]
    assert side.iloc[2] == 1 and tau.iloc[2] == 2
    assert side.iloc[3] == 1 and tau.iloc[3] == 1
    assert side.iloc[4] == 0 and tau.iloc[4] == 0
    assert pd.isna(side.iloc[0]) and pd.isna(side.iloc[6]) and pd.isna(side.iloc[7])
    assert np.isclose(out["br_long_h3"].iloc[2], np.exp(0.01) - 1.0)
    assert np.isclose(out["br_short_h3"].iloc[2], -(np.exp(0.01) - 1.0))
    assert np.isclose(out["br_long_h3"].iloc[4], 0.0)  # no hit -> close_{t+h}/close_t - 1
    assert np.isnan(out["br_long_h3"].iloc[7])


def test_down_hit_first():
    close = [100.0] * 6
    high = [100.0, 100.0, 100.0, 100.5, 100.0, 100.0]
    low = [100.0, 100.0, 100.0, 99.8, 98.0, 100.0]
    out = barrier_race_labels(_frame(high, low, close), h=2, vol_window=2, cost_floor=0.01)
    assert out["br_side_h2"].iloc[2] == -1
    assert out["br_tau_h2"].iloc[2] == 2
    assert np.isclose(out["br_long_h2"].iloc[2], np.exp(-0.01) - 1.0)
    assert np.isclose(out["br_short_h2"].iloc[2], -(np.exp(-0.01) - 1.0))


def test_same_bar_double_touch_is_ambiguous_and_conservative():
    close = [100.0] * 5
    high = [100.0, 100.0, 100.0, 110.0, 100.0]
    low = [100.0, 100.0, 100.0, 90.0, 100.0]
    out = barrier_race_labels(_frame(high, low, close), h=2, vol_window=2, cost_floor=0.01)
    assert out["br_side_h2"].iloc[2] == -2
    assert out["br_tau_h2"].iloc[2] == 1
    # conservative payoff: adverse barrier for both long and short
    assert np.isclose(out["br_long_h2"].iloc[2], np.exp(-0.01) - 1.0)
    assert np.isclose(out["br_short_h2"].iloc[2], np.exp(-0.01) - 1.0)


def test_cost_floor_widens_barriers():
    close = [100.0] * 5
    high = [100.0, 100.0, 100.0, 102.0, 100.0]
    low = [100.0, 100.0, 100.0, 100.0, 100.0]
    df = _frame(high, low, close)
    out_tight = barrier_race_labels(df, h=1, vol_window=2, cost_floor=0.01)
    out_wide = barrier_race_labels(df, h=1, vol_window=2, cost_floor=0.05)
    # row 2 looks at bar 3 (high 102)
    assert out_tight["br_side_h1"].iloc[2] == 1
    assert out_wide["br_side_h1"].iloc[2] == 0
    assert out_wide["br_b_h1"].iloc[2] == 0.05


def test_sigma_uses_close_returns():
    # rising close -> positive sigma -> barrier wider than the cost floor (k=1, h=1)
    close = [100.0, 101.0, 103.0, 104.0, 106.0]
    high = [c + 0.1 for c in close]
    low = [c - 0.1 for c in close]
    out = barrier_race_labels(_frame(high, low, close), h=1, vol_window=2, cost_floor=0.0)
    b = out["br_b_h1"].to_numpy()
    assert np.isfinite(b[2]) and b[2] > 0.0
    lr = np.diff(np.log(close))
    assert np.isclose(b[2], np.std(lr[:2], ddof=0), rtol=1e-9)


def test_invalid_arguments():
    df = _frame([1.0] * 3, [1.0] * 3, [1.0] * 3)
    with pytest.raises(ValueError):
        barrier_race_labels(df, h=0)
    with pytest.raises(ValueError):
        barrier_race_labels(df, h=1, k=-1.0)
    with pytest.raises(KeyError):
        barrier_race_labels(df.drop(columns=["high"]), h=1)


def test_barrier_race_from_barrier_matches_labels():
    from skuld.barriers import barrier_race_from_barrier

    close = [100.0] * 8
    high = [100.0, 100.0, 100.0, 100.0, 102.0, 100.0, 100.0, 100.0]
    low = [100.0, 100.0, 100.0, 99.5, 101.0, 100.0, 100.0, 100.0]
    df = _frame(high, low, close)
    ref = barrier_race_labels(df, h=3, k=1.0, vol_window=2, cost_floor=0.01)
    b = np.full(8, 0.01)
    b[:2] = np.nan  # sigma undefined at the first rows, as in barrier_race_labels
    got = barrier_race_from_barrier(df, h=3, b=b)
    for col in ("br_side_h3", "br_tau_h3", "br_long_h3", "br_short_h3"):
        a = ref[col].to_numpy(dtype="float64", na_value=np.nan)
        c = got[col].to_numpy(dtype="float64", na_value=np.nan)
        assert np.allclose(a, c, equal_nan=True)
    with pytest.raises(ValueError):
        barrier_race_from_barrier(df, h=3, b=np.zeros(3))
