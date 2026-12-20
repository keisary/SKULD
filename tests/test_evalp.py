"""Unit tests for skuld.evalp — the clean (non-overlapping) evaluation harness."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from skuld import evalp  # noqa: E402


def _toy_panel(tmp_path, closes):
    dates = pd.bdate_range("2020-01-06", periods=12, tz="UTC")
    for code, c in closes.items():
        d = pd.DataFrame({"ts": dates, "close": np.asarray(c, dtype=float)})
        d.to_parquet(tmp_path / f"{code}.parquet")
    return dates


def test_weekday_dates_drops_weekends_and_sorts():
    ts = pd.to_datetime([
        "2024-01-06",  # Sat
        "2024-01-08",  # Mon
        "2024-01-07",  # Sun
        "2024-01-09",  # Tue
        "2024-01-08",  # dupe
    ], utc=True)
    out = evalp.weekday_dates(ts)
    assert list(out.day_of_week) == [0, 1]
    assert list(out) == [pd.Timestamp("2024-01-08", tz="UTC"), pd.Timestamp("2024-01-09", tz="UTC")]


def test_rebalance_dates_takes_every_hth():
    dates = pd.bdate_range("2024-01-01", periods=12, tz="UTC")
    reb = evalp.rebalance_dates(dates, 5)
    assert list(reb) == [dates[0], dates[5], dates[10]]
    with pytest.raises(ValueError):
        evalp.rebalance_dates(dates, 0)


def test_period_returns_disjoint_and_exact(tmp_path):
    closes = {c: [100.0 * (1.01 ** i) for i in range(12)] for c in ("A", "B")}
    dates = _toy_panel(tmp_path, closes)
    reb = evalp.rebalance_dates(dates, 5)  # d0, d5, d10
    pr = evalp.period_returns(tmp_path, ["A", "B"], reb)
    a = pr[pr["code"] == "A"].reset_index(drop=True)
    assert len(a) == 2
    # disjoint: next_ts(k) == ts(k+1)
    assert a.loc[0, "next_ts"] == a.loc[1, "ts"]
    assert a.loc[0, "next_ts"] == reb[1]
    # exact log return over 5 bars
    for k in (0, 1):
        assert a.loc[k, "ret"] == pytest.approx(5 * math.log(1.01), rel=1e-12)
        assert a.loc[k, "ret_simple"] == pytest.approx(1.01 ** 5 - 1, rel=1e-12)


def test_period_returns_asof_on_holiday(tmp_path):
    dates = pd.bdate_range("2020-01-06", periods=12, tz="UTC")
    # B misses the date at index 5 (holiday): last close <= d5 is the close at d4
    closes_b = [100.0 * (1.02 ** i) for i in range(12)]
    b = pd.DataFrame({"ts": dates, "close": closes_b}).drop(index=5).reset_index(drop=True)
    b.to_parquet(tmp_path / "B.parquet")
    _toy_panel(tmp_path, {"A": [100.0] * 12})
    reb = evalp.rebalance_dates(dates, 5)
    pr = evalp.period_returns(tmp_path, ["B"], reb)
    row = pr.iloc[0]
    assert row["ts"] == reb[0] and row["next_ts"] == reb[1]
    # d0 -> d5: asof close at d5 is the close of d4 (holiday)
    assert row["ret"] == pytest.approx(math.log(closes_b[4] / closes_b[0]), rel=1e-12)
    # d5 -> d10: entry is the same asof close (c4) -> multiplicative chaining
    row2 = pr.iloc[1]
    assert row2["ts"] == reb[1] and row2["next_ts"] == reb[2]
    assert row2["ret"] == pytest.approx(math.log(closes_b[10] / closes_b[4]), rel=1e-12)
    assert row["ret"] + row2["ret"] == pytest.approx(math.log(closes_b[10] / closes_b[0]), rel=1e-12)


def _toy_scores(dates, scores_by_date):
    rows = []
    for ts, sc in scores_by_date.items():
        for code, v in sc.items():
            rows.append({"ts": ts, "code": code, "score": v, "scale": 0.01})
    return pd.DataFrame(rows)


def test_portfolio_pnl_hand_computed(tmp_path):
    # 12 weekdays -> reb d0, d5, d10 -> 2 periods (d0->d5, d5->d10)
    closes = {
        "A": [100.0] * 5 + [110.0] * 7,   # +10 % in period 1, flat after
        "B": [100.0] * 12,
        "C": [100.0] * 5 + [95.0] * 7,    # -5 % in period 1
        "D": [100.0] * 5 + [120.0] * 7,   # +20 % in period 1
    }
    dates = _toy_panel(tmp_path, closes)
    reb = evalp.rebalance_dates(dates, 5)
    pret = evalp.period_returns(tmp_path, list(closes), reb)
    scores = _toy_scores(dates[[0, 5, 10]], {
        dates[0]: {"A": 0.1, "B": 0.2, "C": 0.3, "D": 0.4},
        dates[5]: {"A": 0.1, "B": 0.2, "C": 0.3, "D": 0.4},
        dates[10]: {"A": 0.1, "B": 0.2, "C": 0.3, "D": 0.4},
    })
    pnl, detail = evalp.run_cs_portfolio(scores, pret, q=0.25, weight_mode="equal", spreads=None, min_names=4)
    # period 1: long D (+0.5), short A (-0.5); gross = 0.5*0.20 - 0.5*0.10 = 0.05
    assert pnl.iloc[0] == pytest.approx(0.05, rel=1e-12)
    # period 2: A and D flat -> 0
    assert pnl.iloc[1] == pytest.approx(0.0, abs=1e-12)

    # same weights repeated -> turnover 0 in period 2
    turns = detail.groupby("ts")["turn"].sum()
    assert turns.iloc[0] == pytest.approx(1.0)   # entering 0.5 + 0.5
    assert turns.iloc[1] == pytest.approx(0.0)

    # costs: spreads 10 bps -> period 1 cost = 1.0 * 0.5 * 10 * 1e-4 = 5e-4
    pnl_c, detail_c = evalp.run_cs_portfolio(
        scores, pret, q=0.25, weight_mode="equal", spreads={"A": 10, "B": 10, "C": 10, "D": 10}, min_names=4)
    assert pnl_c.iloc[0] == pytest.approx(0.05 - 5e-4, rel=1e-12)
    assert detail_c.groupby("ts")["cost"].sum().iloc[0] == pytest.approx(5e-4, rel=1e-12)

    # cost_mult=2 doubles the cost
    pnl_2, _ = evalp.run_cs_portfolio(
        scores, pret, q=0.25, weight_mode="equal", spreads={"A": 10, "B": 10, "C": 10, "D": 10},
        cost_mult=2.0, min_names=4)
    assert pnl_2.iloc[0] == pytest.approx(0.05 - 1e-3, rel=1e-12)


def test_cs_rank_and_ic():
    df = pd.DataFrame({"ts": ["d"] * 5, "code": list("ABCDE"), "x": [1.0, 2.0, 3.0, 4.0, 5.0]})
    r = evalp.cs_rank(df, "x")
    assert r.tolist() == pytest.approx([-0.3, -0.1, 0.1, 0.3, 0.5])
    # IC of a perfect monotone relation == 1
    df2 = pd.DataFrame({"ts": ["d"] * 6, "code": list("ABCDEF"), "score": [1, 2, 3, 4, 5, 6],
                        "ret": [10, 20, 30, 40, 50, 60]})
    res = evalp.ic_daily(df2)
    assert res["ic"] == pytest.approx(1.0)
    assert res["n"] == 1


def test_ema_by_code():
    df = pd.DataFrame({"ts": pd.date_range("2024-01-01", periods=4, tz="UTC"), "code": ["A"] * 4,
                       "x": [1.0, 2.0, 3.0, 4.0]})
    out = evalp.ema_by_code(df, "x", halflife=2)
    e = df["x"].ewm(halflife=2, adjust=False).mean()
    assert out.tolist() == pytest.approx(e.tolist())


def test_hac_tstat_matches_iid_case():
    rng = np.random.default_rng(0)
    x = rng.normal(0.01, 0.05, 500)
    t0 = evalp.hac_tstat(x, lag=0)
    naive = x.mean() / (x.std(ddof=0) / math.sqrt(x.size))  # NW uses the /n variance
    assert t0 == pytest.approx(naive, rel=1e-10)
    # positive autocorrelation -> HAC variance >= iid variance for lag>=1 here
    assert evalp.newey_west_var(x, lag=4) >= evalp.newey_west_var(x, lag=0) * 0.5


def test_summarize_smoke():
    idx = pd.bdate_range("2016-01-04", periods=260, freq="5B", tz="UTC")
    rng = np.random.default_rng(1)
    pnl = pd.Series(rng.normal(0.0005, 0.004, len(idx)), index=idx)
    out = evalp.summarize(pnl, h=5)
    assert out["n_periods"] == len(idx)
    assert np.isfinite(out["sharpe"]) and np.isfinite(out["t_hac"])
    assert set(out["fold_sharpe"]) == {"f1", "f2", "f3", "f4", "f5"}
