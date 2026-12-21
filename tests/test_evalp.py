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


def test_ew_benchmark_equal_weights_exact_pnl_and_costs(tmp_path):
    closes = {
        "A": [100.0] * 5 + [110.0] * 7,   # +10 % in period 1, flat after
        "B": [100.0] * 12,
        "C": [100.0] * 5 + [95.0] * 7,    # -5 % in period 1
        "D": [100.0] * 5 + [120.0] * 7,   # +20 % in period 1
    }
    dates = _toy_panel(tmp_path, closes)
    reb = evalp.rebalance_dates(dates, 5)
    pret = evalp.period_returns(tmp_path, list(closes), reb)
    universe = pd.DataFrame({"ts": list(dates[[0, 5, 10]]) * 4,
                             "code": sorted(closes) * 3})
    pnl, detail = evalp.ew_benchmark(universe, pret, spreads={c: 10.0 for c in closes})
    # equal weights 1/4 at each date
    assert detail.groupby("ts")["w"].sum().tolist() == pytest.approx([1.0, 1.0])
    assert (detail["w"] == 0.25).all()
    # period 1 gross = mean(0.10, 0, -0.05, 0.20) = 0.0625; entry turnover 1 -> cost 5e-4
    assert pnl.iloc[0] == pytest.approx(0.0625 - 5e-4, rel=1e-12)
    # period 2: returns 0, weights unchanged -> turnover 0, cost 0
    assert pnl.iloc[1] == pytest.approx(0.0, abs=1e-12)
    turns = detail.groupby("ts")["turn"].sum()
    assert turns.iloc[0] == pytest.approx(1.0)
    assert turns.iloc[1] == pytest.approx(0.0)

    # cost_mult scales the entry cost; changing N charges the rebalancing turnover
    pnl2, _ = evalp.ew_benchmark(universe, pret, spreads={c: 10.0 for c in closes}, cost_mult=2.0)
    assert pnl2.iloc[0] == pytest.approx(0.0625 - 1e-3, rel=1e-12)
    uni_small = universe[~((universe["ts"] == dates[5]) & (universe["code"] == "B"))]
    _p3, d3 = evalp.ew_benchmark(uni_small, pret, spreads={c: 10.0 for c in closes})
    turns3 = d3.groupby("ts")["turn"].sum()
    assert turns3.iloc[1] > 0.0


def test_hac_ols_recovers_synthetic_alpha_beta_and_matches_manual_lag0():
    rng = np.random.default_rng(21)
    n = 300
    x = rng.normal(0.0004, 0.01, n)
    eps = rng.normal(0.0, 0.003, n)
    y = 0.0005 + 1.7 * x + eps
    res = evalp.hac_ols(y, x, lag=0)
    ols = np.polyfit(x, y, 1)
    assert res["beta"] == pytest.approx(ols[0], rel=1e-10)
    assert res["alpha"] == pytest.approx(ols[1], rel=1e-10)
    # manual HAC(lag=0) t-stat for alpha
    X = np.column_stack([np.ones(n), x])
    xtx_inv = np.linalg.inv(X.T @ X)
    b = xtx_inv @ (X.T @ y)
    r = y - X @ b
    S = X * r[:, None]
    V = xtx_inv @ (S.T @ S) @ xtx_inv
    assert res["t_alpha"] == pytest.approx(float(b[0] / np.sqrt(V[0, 0])), rel=1e-10)
    assert res["t_beta"] == pytest.approx(float(b[1] / np.sqrt(V[1, 1])), rel=1e-10)
    assert res["t_alpha"] > 5.0 and res["t_beta"] > 20.0
    assert 0.0 <= res["r2"] <= 1.0
    res4 = evalp.hac_ols(y, x, lag=4)
    assert res4["beta"] == pytest.approx(res["beta"], rel=1e-12)
    assert np.isfinite(res4["t_alpha"]) and np.isfinite(res4["t_beta"])
    # constant series -> degenerate but finite output
    deg = evalp.hac_ols([1.0, 1.0, 1.0], [1.0, 2.0, 3.0], lag=0)
    assert deg["n"] == 3 and deg["beta"] == pytest.approx(0.0, abs=1e-12)


def test_regression_diagnostics_alpha_beta_and_rolling_hedge():
    rng = np.random.default_rng(22)
    n = 240
    idx = pd.bdate_range("2016-01-04", periods=n, freq="5B", tz="UTC")
    bench = pd.Series(rng.normal(0.0004, 0.01, n), index=idx)
    strat = pd.Series(0.0003 + 1.5 * bench.to_numpy() + rng.normal(0.0, 0.002, n), index=idx)
    diag = evalp.regression_diagnostics(strat, bench, h=5, min_periods=26)
    assert diag["n"] == n
    assert diag["beta"] == pytest.approx(1.5, abs=0.15)
    assert diag["alpha"] == pytest.approx(0.0003, abs=0.0002)
    assert diag["t_alpha"] > 2.0
    hr = diag["hedged_rolling"]
    assert hr["n_periods"] == n - 26
    assert 1.2 < hr["beta_rolling_mean"] < 1.8
    # hedging removes most of the market beta -> hedged Sharpe much larger than raw
    raw_sharpe = strat.mean() / strat.std(ddof=1) * math.sqrt(252.0 / 5.0)
    assert hr["sharpe"] > raw_sharpe
    assert set(diag["by_fold"]) == {"f1", "f2", "f3", "f4", "f5"}
    assert diag["hedged_fullsample"]["n_periods"] == n


def test_beta_neutral_weights_zero_sum_zero_beta_and_support():
    ts = pd.Timestamp("2024-01-08", tz="UTC")
    codes = [f"C{i}" for i in range(10)]
    scores = pd.DataFrame({
        "ts": ts, "code": codes,
        "score": np.linspace(-0.5, 0.5, 10),
        "scale": 0.01,
        "beta": np.array([0.05, -0.2, 0.8, 1.2, 2.0, 0.3, 1.0, 1.5, -0.5, 2.5]),
    })
    w = evalp.build_weights(scores, q=0.2, weight_mode="beta_neutral", min_names=10, beta_clip=0.1)
    # q=0.2 -> k=2 per side -> support only the 4 selected names
    assert (w["w"].abs() > 1e-12).sum() == 4
    b_raw = scores.set_index("code")["beta"]
    b_clip = np.where(np.abs(b_raw) < 0.1, np.sign(b_raw) * 0.1, b_raw)
    b_clip = pd.Series(b_clip, index=b_raw.index).replace(0.0, 0.1)
    wm = w.set_index("code")["w"]
    assert wm.sum() == pytest.approx(0.0, abs=1e-12)
    assert wm.abs().sum() == pytest.approx(1.0, abs=1e-12)
    assert float((wm * b_clip.reindex(wm.index)).sum()) == pytest.approx(0.0, abs=1e-12)
    # with all betas equal the beta-neutral weights equal the inv-vol weights
    scores_eq = scores.assign(beta=1.0)
    w_eq = evalp.build_weights(scores_eq, q=0.2, weight_mode="beta_neutral", min_names=10)
    w_v0 = evalp.build_weights(scores.assign(beta=1.0), q=0.2, weight_mode="invvol", min_names=10)
    assert w_eq["w"].to_numpy() == pytest.approx(w_v0["w"].to_numpy(), rel=1e-12)
    # clip: a beta of 0 is floored to +0.1, never divides by zero
    s0 = scores.assign(beta=0.0)
    w0 = evalp.build_weights(s0, q=0.2, weight_mode="beta_neutral", min_names=10)
    assert np.isfinite(w0["w"]).all()


def test_estimate_daily_betas_and_beta_neutral_pnl_zero_on_toy(tmp_path):
    # 6 instruments whose daily returns are b_i * f_t: betas on the EW market are b_i / mean(b)
    b_true = np.array([0.5, 0.75, 1.0, 1.25, 1.5, 2.0])
    codes = ["A", "B", "C", "D", "E", "F"]
    dates = pd.bdate_range("2020-01-06", periods=36, tz="UTC")
    f = np.zeros(36)
    f[1:30] = np.where(np.arange(1, 30) % 2 == 0, 0.01, -0.01)  # 29 daily returns before t
    closes = {}
    for b, c in zip(b_true, codes):
        px = np.empty(36)
        px[0] = 100.0
        for t in range(1, 36):
            px[t] = px[t - 1] * (1.0 + b * f[t])
        px[30:] = px[29] * (1.0 + b * 0.05)  # period t=dates[29] -> dates[30]: r_i = b_i * 5 %
        closes[c] = px
    for c, px in closes.items():
        pd.DataFrame({"ts": dates, "close": px}).to_parquet(tmp_path / f"{c}.parquet")
    rets, mkt = evalp.daily_market_returns(tmp_path)
    t = dates[29]
    betas = evalp.estimate_daily_betas(tmp_path, codes, [t], lookback=30, min_obs=10, beta_clip=0.1,
                                       rets=rets, mkt=mkt)
    bt = betas.set_index("code")["beta"]
    expected = b_true / b_true.mean()
    assert bt.reindex(codes).to_numpy() == pytest.approx(expected, rel=1e-8)

    scores = pd.DataFrame({"ts": [t] * 6, "code": codes, "score": [-0.5, -0.3, -0.1, 0.1, 0.3, 0.5],
                           "scale": [0.01] * 6})
    scores = scores.merge(betas, on=["ts", "code"], how="left")
    reb = [dates[29], dates[30]]
    pret = evalp.period_returns(tmp_path, codes, reb)
    pnl1, _d1 = evalp.run_cs_portfolio(scores, pret, q=0.34, weight_mode="beta_neutral",
                                       spreads=None, min_names=4)
    # neutralised portfolio has zero beta on the toy factor -> zero P&L
    assert float(pnl1.iloc[0]) == pytest.approx(0.0, abs=1e-10)
    pnl0, _d0 = evalp.run_cs_portfolio(scores, pret, q=0.34, weight_mode="invvol",
                                       spreads=None, min_names=4)
    assert abs(float(pnl0.iloc[0])) > 1e-3


def test_summarize_dsr_counted_and_empirical():
    rng = np.random.default_rng(23)
    idx = pd.bdate_range("2016-01-04", periods=600, freq="5B", tz="UTC")
    pnl = pd.Series(rng.normal(0.0006, 0.004, len(idx)), index=idx)
    sd = 0.0454  # > iid null sqrt(1/599) = 0.0409
    out = evalp.summarize(pnl, h=5, n_trials=175, sr_sd=sd)
    assert out["n_trials"] == 175
    assert 0.0 <= out["dsr_counted"] <= 1.0
    assert out["dsr_counted"] < out["dsr30"]
    assert out["dsr_counted_emp"] < out["dsr_counted"]
    assert out["empirical_sr_sd"] == pytest.approx(sd)
    # larger trial count -> lower DSR
    out2 = evalp.summarize(pnl, h=5, n_trials=300, sr_sd=sd)
    assert out2["dsr_counted"] < out["dsr_counted"]
    assert evalp.N_TRIALS_AUDIT == 173


def test_slippage_bps_cost_formula_and_zero_default(tmp_path):
    """Non-regression: cost = turnover * (0.5*spread_bps + slippage_bps) * 1e-4 * cost_mult."""
    closes = {
        "A": [100.0] * 5 + [110.0] * 7,   # +10 % in period 1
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
    sp = {c: 10.0 for c in closes}

    # default slippage_bps=0 is identical to the previous formula: 1.0 * 0.5 * 10 * 1e-4 = 5e-4
    p0, d0 = evalp.run_cs_portfolio(scores, pret, q=0.25, weight_mode="equal", spreads=sp, min_names=4)
    assert d0.groupby("ts")["cost"].sum().iloc[0] == pytest.approx(5e-4, rel=1e-12)
    p0b, d0b = evalp.run_cs_portfolio(scores, pret, q=0.25, weight_mode="equal", spreads=sp,
                                      min_names=4, slippage_bps=0.0)
    assert p0b.iloc[0] == pytest.approx(p0.iloc[0], rel=1e-12)
    assert d0b.groupby("ts")["cost"].sum().iloc[0] == pytest.approx(5e-4, rel=1e-12)

    # slippage 2 bps per side: 1.0 * (0.5*10 + 2) * 1e-4 = 7e-4; period 2 turnover 0 -> cost 0
    p1, d1 = evalp.run_cs_portfolio(scores, pret, q=0.25, weight_mode="equal", spreads=sp,
                                    min_names=4, slippage_bps=2.0)
    costs1 = d1.groupby("ts")["cost"].sum()
    assert costs1.iloc[0] == pytest.approx(7e-4, rel=1e-12)
    assert costs1.iloc[1] == pytest.approx(0.0, abs=1e-12)
    assert p1.iloc[0] == pytest.approx(0.05 - 7e-4, rel=1e-12)
    # cost_mult scales spread + slippage together
    _p2, d2 = evalp.run_cs_portfolio(scores, pret, q=0.25, weight_mode="equal", spreads=sp,
                                     min_names=4, slippage_bps=2.0, cost_mult=2.0)
    assert d2.groupby("ts")["cost"].sum().iloc[0] == pytest.approx(1.4e-3, rel=1e-12)

    # same formula through run_weight_portfolio
    w = evalp.build_weights(scores, q=0.25, weight_mode="equal", min_names=4)
    pw, dw = evalp.run_weight_portfolio(w, pret, spreads=sp, slippage_bps=2.0)
    assert dw.groupby("ts")["cost"].sum().iloc[0] == pytest.approx(7e-4, rel=1e-12)
    assert pw.iloc[0] == pytest.approx(0.05 - 7e-4, rel=1e-12)
    # same formula through ew_benchmark (entry turnover 1.0, gross 0.0625)
    universe = pd.DataFrame({"ts": list(dates[[0, 5, 10]]) * 4, "code": sorted(closes) * 3})
    pe, de = evalp.ew_benchmark(universe, pret, spreads=sp, slippage_bps=2.0)
    assert de.groupby("ts")["cost"].sum().iloc[0] == pytest.approx(7e-4, rel=1e-12)
    assert pe.iloc[0] == pytest.approx(0.0625 - 7e-4, rel=1e-12)
    # slippage without spreads: cost = turnover * slippage_bps * 1e-4
    pn, dn = evalp.run_weight_portfolio(w, pret, spreads=None, slippage_bps=2.0)
    assert dn.groupby("ts")["cost"].sum().iloc[0] == pytest.approx(2e-4, rel=1e-12)
    # negative slippage is rejected
    with pytest.raises(ValueError):
        evalp.run_cs_portfolio(scores, pret, q=0.25, weight_mode="equal", min_names=4, slippage_bps=-1.0)
    with pytest.raises(ValueError):
        evalp.ew_benchmark(universe, pret, slippage_bps=float("nan"))
