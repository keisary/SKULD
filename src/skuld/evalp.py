"""Clean evaluation harness for cross-sectional strategies (SKULD phase 2).

Fixes the phase-1 rebalance-grid defect:
- rebalance dates live on the weekday (Mon-Fri) calendar, spaced exactly h trading days apart;
- period returns are computed on actual closes from the panel (asof last close on holidays), so
  consecutive periods are disjoint and chain multiplicatively;
- portfolio P&L uses simple returns (weighted sum), not a sum of log returns;
- costs: turnover x (0.5 x spread_bps + slippage_bps) x 1e-4 x cost_mult;
- inference: Newey-West HAC t-stat, block bootstrap CI, PSR/DSR, permutation null, daily rank IC
  with HAC t-stat.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from skuld.metrics import block_bootstrap_ci, deflated_sharpe_ratio, psr

__all__ = [
    "weekday_dates",
    "rebalance_dates",
    "period_returns",
    "cs_rank",
    "ema_by_code",
    "build_weights",
    "run_cs_portfolio",
    "ew_benchmark",
    "hac_ols",
    "regression_diagnostics",
    "daily_market_returns",
    "estimate_daily_betas",
    "newey_west_var",
    "hac_tstat",
    "summarize",
    "permutation_null",
    "ic_daily",
    "FOLD_BOUNDS",
    "N_TRIALS_AUDIT",
]

# fold name -> (first year, last year) inclusive; test calendars of the daily folds
FOLD_BOUNDS = {"f1": (2016, 2017), "f2": (2018, 2019), "f3": (2020, 2021), "f4": (2022, 2023), "f5": (2024, 2026)}

# distinct variants evaluated in the phase-1 reports (audit s04 section 7 / docs/TRIALS.md):
# 93 econ_1d + 15 econ_xsec + 20 xsec_variants + 45 meta_label.
N_TRIALS_AUDIT = 173


def _to_ns(values) -> np.ndarray:
    """Convert any datetime-like sequence to int64 nanoseconds UTC."""
    idx = pd.DatetimeIndex(pd.to_datetime(values))
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    else:
        idx = idx.tz_convert("UTC")
    return idx.as_unit("ns").asi8


def weekday_dates(ts_sorted) -> pd.DatetimeIndex:
    """Unique Mon-Fri dates (UTC, sorted) from a sequence of timestamps."""
    idx = pd.DatetimeIndex(pd.to_datetime(pd.Series(np.asarray(ts_sorted)).drop_duplicates()))
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    else:
        idx = idx.tz_convert("UTC")
    idx = idx.sort_values()
    return idx[idx.day_of_week < 5]


def rebalance_dates(dates, h: int) -> pd.DatetimeIndex:
    """Every h-th date of a (weekday) calendar."""
    idx = pd.DatetimeIndex(pd.to_datetime(pd.Series(np.asarray(dates)).drop_duplicates())).sort_values()
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    else:
        idx = idx.tz_convert("UTC")
    h = int(h)
    if h < 1:
        raise ValueError("h must be >= 1")
    return idx[::h]


def period_returns(panel_dir, codes, reb_dates):
    """Disjoint per-instrument period returns between consecutive rebalance dates.

    For each code and each rebalance date t_k (k = 0..K-2):
      ret_k = log(close_asof(t_{k+1}) / close_asof(t_k)),  close_asof(d) = last close <= d.
    Periods are disjoint: next_ts(k) == ts(k+1); the same asof close is both the exit of period k
    and the entry of period k+1, so period returns chain multiplicatively.

    Returns DataFrame[code, ts, next_ts, close_t, close_next, ret, ret_simple].
    """
    reb = pd.DatetimeIndex(pd.to_datetime(pd.Series(np.asarray(reb_dates)).drop_duplicates())).sort_values()
    if reb.tz is None:
        reb = reb.tz_localize("UTC")
    else:
        reb = reb.tz_convert("UTC")
    reb_ns = reb.as_unit("ns").asi8
    rows = []
    for code in codes:
        p = pd.read_parquet(Path(panel_dir) / f"{code}.parquet", columns=["ts", "close"])
        p = p.sort_values("ts")
        ts_ns = _to_ns(p["ts"])
        close = p["close"].to_numpy(dtype=float)
        if len(close) == 0:
            continue
        pos = np.searchsorted(ts_ns, reb_ns, side="right") - 1
        valid = pos >= 0
        c = np.full(len(reb_ns), np.nan)
        c[valid] = close[pos[valid]]
        for k in range(len(reb) - 1):
            c0, c1 = c[k], c[k + 1]
            if not (np.isfinite(c0) and np.isfinite(c1) and c0 > 0 and c1 > 0):
                continue
            ret = math.log(c1 / c0)
            rows.append((code, reb[k], reb[k + 1], float(c0), float(c1), float(ret), float(math.expm1(ret))))
    return pd.DataFrame(rows, columns=["code", "ts", "next_ts", "close_t", "close_next", "ret", "ret_simple"])


def cs_rank(df, col, by="ts") -> pd.Series:
    """Cross-sectional percentile rank minus 0.5 within each group (aligned to df.index)."""
    return df.groupby(by, observed=True)[col].rank(pct=True) - 0.5


def ema_by_code(df, col, halflife, by="code", time_col="ts") -> pd.Series:
    """Per-instrument EMA over time (daily observations), aligned to df.index."""
    if halflife is None or halflife <= 0:
        return df[col].astype(float)
    d = df.sort_values([by, time_col])
    out = d.groupby(by, observed=True)[col].transform(lambda s: s.ewm(halflife=float(halflife), adjust=False).mean())
    return out.reindex(df.index)


def build_weights(scores, q=0.15, weight_mode="invvol", min_names=10, scale_col="scale",
                  beta_col="beta", beta_clip=0.1):
    """Long/short weights from a per-date score.

    scores: DataFrame with columns ts, code, score and (for invvol) scale.
    Per date: k = max(1, floor(n*q)) names per side; each leg gross 0.5 (dollar-neutral, gross 1).
    weight_mode:
      - "invvol" / anything else: inv-vol within each leg (or equal when not invvol);
      - "beta_neutral": signed inv-vol weight divided by beta_i (scores needs a beta column,
        missing betas -> 1.0), |beta| clipped at beta_clip, then the minimal orthogonal correction
        in span{1, beta} enforces sum(w) = 0 while keeping sum(w*beta) = sum(a*beta)/beta = sum(a) = 0,
        finally rescaled to gross exposure 1.
    Returns long DataFrame[ts, code, w].
    """
    q = float(q)
    if not (0 < q < 0.5):
        raise ValueError("q must be in (0, 0.5)")
    parts = []
    for ts, g in scores.groupby("ts", sort=True):
        score = g["score"].to_numpy(dtype=float)
        ok = np.isfinite(score)
        if ok.sum() < min_names:
            continue
        gg = g.loc[ok]
        n = len(gg)
        k = max(1, int(math.floor(n * q)))
        s = score[ok]
        order = np.argsort(s, kind="mergesort")
        long_i, short_i = order[-k:], order[:k]
        w = np.zeros(n, dtype=float)
        if weight_mode == "beta_neutral":
            sc = np.clip(gg[scale_col].to_numpy(dtype=float), 1e-8, None)
            inv = 1.0 / sc
            a = np.zeros(n, dtype=float)
            a[long_i] = 0.5 * inv[long_i] / inv[long_i].sum()
            a[short_i] = -0.5 * inv[short_i] / inv[short_i].sum()
            if beta_col in gg.columns:
                b = gg[beta_col].to_numpy(dtype=float)
            else:
                b = np.ones(n, dtype=float)
            b = np.where(np.isfinite(b), b, 1.0)
            b = np.where(np.abs(b) < beta_clip, np.where(b < 0, -beta_clip, float(beta_clip)), b)
            sel = np.zeros(n, dtype=bool)
            sel[long_i] = True
            sel[short_i] = True
            u = np.zeros(n, dtype=float)
            u[sel] = a[sel] / b[sel]
            # On the selected names u . b = sum(a) = 0 exactly up to rounding; project out the
            # constant component within the selected set to get sum(w)=0 without touching beta.
            bs = b[sel]
            sb = float(bs.sum())
            sb2 = float((bs * bs).sum())
            denom = float(sel.sum()) - sb * sb / sb2 if sb2 > 0 else float(sel.sum())
            if denom > 0 and abs(float(u[sel].sum())) > 0:
                alpha_p = -float(u[sel].sum()) / denom
                u[sel] = u[sel] + alpha_p * (1.0 - (sb / sb2) * bs)
            gross = float(np.abs(u).sum())
            w = u / gross if gross > 1e-12 else np.zeros(n, dtype=float)
        elif weight_mode == "invvol":
            sc = np.clip(gg[scale_col].to_numpy(dtype=float), 1e-8, None)
            inv = 1.0 / sc
            w[long_i] = 0.5 * inv[long_i] / inv[long_i].sum()
            w[short_i] = -0.5 * inv[short_i] / inv[short_i].sum()
        else:
            w[long_i] = 0.5 / k
            w[short_i] = -0.5 / k
        parts.append(pd.DataFrame({"ts": ts, "code": gg["code"].to_numpy(), "w": w}))
    if not parts:
        return pd.DataFrame(columns=["ts", "code", "w"])
    return pd.concat(parts, ignore_index=True)


def _cost_rate(spreads, slippage_bps) -> float:
    """Validate the per-side slippage (bps) added to half the spread in the cost formula."""
    slip = float(slippage_bps)
    if not math.isfinite(slip) or slip < 0:
        raise ValueError("slippage_bps must be finite and >= 0")
    return slip


def _pnl_from_weights(w, pret, spreads=None, cost_mult=1.0, slippage_bps=0.0):
    """P&L accounting for explicit weights DataFrame[ts, code, w] (gross exposure as given)."""
    slip = _cost_rate(spreads, slippage_bps)
    w = w.sort_values(["code", "ts"]).copy()
    # weight held during the period that starts at ts: the weight set at the previous rebalance date
    w["ts_next"] = w.groupby("code", observed=True)["ts"].shift(-1)
    w_prev = (w.loc[w["ts_next"].notna(), ["code", "ts_next", "w"]]
              .rename(columns={"ts_next": "ts", "w": "w_prev"}))
    m = w.merge(pret, on=["ts", "code"], how="inner")
    if m.empty:
        return pd.Series(dtype=float), pd.DataFrame()
    m = m.merge(w_prev, on=["code", "ts"], how="left")
    m["w_prev"] = m["w_prev"].fillna(0.0)
    m["turn"] = (m["w"] - m["w_prev"]).abs()
    if spreads is not None:
        sp = pd.Series(spreads, dtype=float) if not isinstance(spreads, pd.Series) else spreads.astype(float)
        fill = float(sp.median()) if sp.notna().any() else 0.0
        m["spread_bps"] = m["code"].map(sp).astype(float)
        m["spread_bps"] = m["spread_bps"].fillna(fill)
    else:
        m["spread_bps"] = 0.0
    m["cost"] = m["turn"] * (0.5 * m["spread_bps"] + slip) * 1e-4 * float(cost_mult)
    m["gross"] = m["w"] * m["ret_simple"]
    m["net"] = m["gross"] - m["cost"]
    detail = m.sort_values(["ts", "code"]).reset_index(drop=True)
    pnl = detail.groupby("ts")["net"].sum().sort_index()
    return pnl, detail


def run_weight_portfolio(weights, pret, spreads=None, cost_mult=1.0, slippage_bps=0.0):
    """Evaluate explicit long/short weights DataFrame[ts, code, w] on disjoint period returns.

    Same accounting as ``run_cs_portfolio`` (turnover = sum |w_t - w_{t-1}|, cost = turnover *
    (0.5 * spread_bps + slippage_bps) * 1e-4 * cost_mult, net = sum(w * ret_simple) - cost).
    """
    if weights is None or len(weights) == 0:
        return pd.Series(dtype=float), pd.DataFrame()
    return _pnl_from_weights(weights[["ts", "code", "w"]].copy(), pret, spreads, cost_mult, slippage_bps)


def run_cs_portfolio(scores, pret, q=0.15, weight_mode="invvol", spreads=None, cost_mult=1.0,
                     min_names=10, scale_col="scale", beta_col="beta", beta_clip=0.1,
                     slippage_bps=0.0):
    """Build and evaluate a cross-sectional long/short portfolio on disjoint period returns.

    scores: DataFrame[ts, code, score, scale] (+ beta for weight_mode="beta_neutral");
    pret: output of period_returns (code, ts, ret_simple...).
    spreads: Series or dict code -> spread_bps (median); missing codes get the median of given spreads.
    slippage_bps: optional extra cost per side on |turnover| (default 0).
    Returns (pnl Series indexed by ts, detail DataFrame).
    """
    w = build_weights(scores, q=q, weight_mode=weight_mode, min_names=min_names, scale_col=scale_col,
                      beta_col=beta_col, beta_clip=beta_clip)
    if w.empty:
        return pd.Series(dtype=float), pd.DataFrame()
    return _pnl_from_weights(w, pret, spreads, cost_mult, slippage_bps)


def project_weights(w0, constraints):
    """Minimal-norm adjustment keeping a weight vector orthogonal to the given constraint columns.

    Returns ``w0 - X lstsq(X, w0)``: the closest w to w0 such that ``X.T @ w = 0`` for the matrix
    X of constraint columns (e.g. [1, beta] to impose sum(w)=0 and sum(w*beta)=0, plus class
    dummies for class neutrality). No constraint is applied when X has no columns.
    """
    w0 = np.asarray(w0, dtype=float)
    if not constraints:
        return w0.copy()
    X = np.column_stack([np.asarray(c, dtype=float) for c in constraints])
    coef, *_ = np.linalg.lstsq(X, w0, rcond=None)
    return w0 - X @ coef


def ew_benchmark(scores, pret, spreads=None, cost_mult=1.0, slippage_bps=0.0):
    """Passive equal-weight long-only benchmark of the same per-date universe.

    scores defines the filtered universe (rows ts, code; score/scale ignored): at each rebalance
    date t every code present gets weight 1/N_t; the portfolio is re-equal-weighted at each
    rebalance date; turnover is charged with the same formula as the strategy:
    sum_i |w_{i,t} - w_{i,t-1}| * (0.5 * spread_bps_i + slippage_bps) * 1e-4 * cost_mult.
    Returns (pnl Series indexed by ts, detail DataFrame).
    """
    slip = _cost_rate(spreads, slippage_bps)
    u = scores[["ts", "code"]].drop_duplicates()
    m = u.merge(pret[["ts", "code", "ret_simple"]], on=["ts", "code"], how="inner")
    if m.empty:
        return pd.Series(dtype=float), pd.DataFrame()
    m["n_names"] = m.groupby("ts", observed=True)["code"].transform("count")
    m["w"] = 1.0 / m["n_names"].astype(float)
    m = m.sort_values(["code", "ts"]).copy()
    m["ts_next"] = m.groupby("code", observed=True)["ts"].shift(-1)
    w_prev = (m.loc[m["ts_next"].notna(), ["code", "ts_next", "w"]]
              .rename(columns={"ts_next": "ts", "w": "w_prev"}))
    m = m.merge(w_prev, on=["code", "ts"], how="left")
    m["w_prev"] = m["w_prev"].fillna(0.0)
    m["turn"] = (m["w"] - m["w_prev"]).abs()
    if spreads is not None:
        sp = pd.Series(spreads, dtype=float) if not isinstance(spreads, pd.Series) else spreads.astype(float)
        fill = float(sp.median()) if sp.notna().any() else 0.0
        m["spread_bps"] = m["code"].map(sp).astype(float).fillna(fill)
    else:
        m["spread_bps"] = 0.0
    m["cost"] = m["turn"] * (0.5 * m["spread_bps"] + slip) * 1e-4 * float(cost_mult)
    m["gross"] = m["w"] * m["ret_simple"]
    m["net"] = m["gross"] - m["cost"]
    detail = m.sort_values(["ts", "code"]).reset_index(drop=True)
    pnl = detail.groupby("ts")["net"].sum().sort_index()
    return pnl, detail


def hac_ols(y, x, lag=0) -> dict:
    """OLS y = alpha + beta*x with Newey-West HAC standard errors (Bartlett, lag + 1).

    Returns n, alpha, beta, t_alpha, t_beta, r2. The HAC covariance follows the same
    convention as newey_west_var: Var(beta) = (X'X)^-1 (n * Omega) (X'X)^-1 with
    Omega = S'S/n + sum_l (1 - l/(lag+1)) (S_l'S_0 + S_0'S_l)/n, S = diag(resid) X.
    """
    y = np.asarray(y, dtype=float).ravel()
    x = np.asarray(x, dtype=float).ravel()
    ok = np.isfinite(y) & np.isfinite(x)
    y, x = y[ok], x[ok]
    n = int(y.size)
    nan = float("nan")
    if n < 3:
        return {"n": n, "alpha": nan, "beta": nan, "t_alpha": nan, "t_beta": nan, "r2": nan}
    X = np.column_stack([np.ones(n, dtype=float), x])
    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ (X.T @ y)
    resid = y - X @ beta
    S = X * resid[:, None]
    Om = S.T @ S / n
    lag = int(max(0, lag))
    for l in range(1, min(lag, n - 1) + 1):
        G = S[l:].T @ S[:-l] / n
        Om += (1.0 - l / (lag + 1.0)) * (G + G.T)
    V = xtx_inv @ (n * Om) @ xtx_inv
    se = np.sqrt(np.maximum(np.diag(V), 0.0))
    sst = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - float(np.sum(resid ** 2)) / sst if sst > 0 else nan
    return {
        "n": n,
        "alpha": float(beta[0]),
        "beta": float(beta[1]),
        "t_alpha": float(beta[0] / se[0]) if se[0] > 0 else nan,
        "t_beta": float(beta[1] / se[1]) if se[1] > 0 else nan,
        "r2": float(r2),
    }


def _perf_stats(x, h=5) -> dict:
    """Compact performance statistics of a per-period P&L series (no bootstrap)."""
    s = pd.Series(x).dropna().sort_index()
    r = s.to_numpy(dtype=float)
    n = int(r.size)
    if n < 3:
        return {"n_periods": n}
    ppy = 252.0 / float(h)
    mu = float(r.mean())
    sd = float(r.std(ddof=1))
    eq = (1.0 + r).cumprod()
    return {
        "n_periods": n,
        "sharpe": float(mu / sd * math.sqrt(ppy)) if sd > 0 else float("nan"),
        "t_hac": float(hac_tstat(r, lag=int(h) - 1)),
        "ann_ret": float((1.0 + r).prod() ** (ppy / n) - 1.0),
        "ann_vol": float(sd * math.sqrt(ppy)),
        "maxdd": float((eq / np.maximum.accumulate(eq) - 1.0).min()),
        "cum": float(np.prod(1.0 + r) - 1.0),
    }


def regression_diagnostics(pnl, bench, h=5, min_periods=26, lag=None) -> dict:
    """Beta/alpha HAC regression of strategy P&L on the benchmark, plus hedged Sharpes.

    - Full-sample OLS (with intercept) of period P&L on benchmark P&L, Newey-West HAC with
      lag = h - 1 by default; per-fold OLS reported too.
    - Hedged rolling: beta_t estimated by expanding OLS on period returns strictly before t
      (minimum min_periods periods), hedged_t = strat_t - beta_t * bench_t; first min_periods
      periods are dropped. This is the primary "Sharpe couvert".
    - Hedged full-sample: strat - beta_full * bench (in-sample beta) as a diagnostic only.
    """
    df = pd.DataFrame({"strat": pd.Series(pnl), "bench": pd.Series(bench)}).dropna().sort_index()
    n = len(df)
    lag = int(h) - 1 if lag is None else int(lag)
    if n < 3:
        return {"n": int(n)}
    y = df["strat"].to_numpy(dtype=float)
    x = df["bench"].to_numpy(dtype=float)
    reg = hac_ols(y, x, lag=lag)
    by_fold = {}
    year_idx = pd.DatetimeIndex(df.index).year
    for f in FOLD_BOUNDS:
        sel = np.array([_fold_of_year(int(yy)) == f for yy in year_idx])
        if int(sel.sum()) >= 3:
            by_fold[f] = hac_ols(y[sel], x[sel], lag=lag)
        else:
            by_fold[f] = {"n": int(sel.sum())}
    hedged = np.full(n, np.nan, dtype=float)
    betas = np.full(n, np.nan, dtype=float)
    for i in range(int(min_periods), n):
        xx = x[:i]
        vx = float(np.var(xx, ddof=1))
        if vx > 0:
            b = float(np.cov(y[:i], xx, ddof=1)[0, 1] / vx)
            betas[i] = b
            hedged[i] = y[i] - b * x[i]
    hedge_full = pd.Series(y - reg["beta"] * x, index=df.index)
    run = {"method": f"expanding OLS beta on period returns, periods < t, min_periods={int(min_periods)}",
           "min_periods": int(min_periods)}
    hser = pd.Series(hedged, index=df.index).dropna()
    run.update(_perf_stats(hser, h=h))
    if np.isfinite(betas).any():
        run["beta_rolling_mean"] = float(np.nanmean(betas))
        run["beta_rolling_min"] = float(np.nanmin(betas))
        run["beta_rolling_max"] = float(np.nanmax(betas))
    full = {"method": "strategy - full-sample beta * benchmark (in-sample beta, diagnostic)"}
    full.update(_perf_stats(hedge_full, h=h))
    return {
        "n": int(n),
        "alpha": reg["alpha"],
        "t_alpha": reg["t_alpha"],
        "beta": reg["beta"],
        "t_beta": reg["t_beta"],
        "r2": reg["r2"],
        "ann_alpha": float(reg["alpha"] * 252.0 / float(h)),
        "by_fold": by_fold,
        "hedged_rolling": run,
        "hedged_fullsample": full,
    }


def daily_market_returns(panel_dir):
    """Daily simple-return matrix (panel dates x codes) and equal-weight panel market return.

    Closes are forward-filled on the pooled panel calendar before pct_change, so a code
    missing a day (holiday) carries a zero return that day; the market is the cross-sectional
    mean of available daily returns on each panel date.
    """
    files = sorted(Path(panel_dir).glob("*.parquet"))
    frames = {}
    for f in files:
        p = pd.read_parquet(f, columns=["ts", "close"])
        p = p.dropna(subset=["ts"]).drop_duplicates("ts", keep="last").sort_values("ts")
        frames[f.stem] = pd.Series(p["close"].to_numpy(dtype=float), index=pd.DatetimeIndex(p["ts"]))
    px = pd.DataFrame(frames).sort_index().ffill()
    rets = px.pct_change(fill_method=None)
    mkt = rets.mean(axis=1, skipna=True)
    return rets, mkt


def estimate_daily_betas(panel_dir, codes, reb_dates, lookback=250, min_obs=60, beta_clip=0.1,
                         rets=None, mkt=None) -> pd.DataFrame:
    """Per-(rebalance date, code) beta on the EW panel benchmark.

    For each rebalance date t, beta_i is the OLS slope of instrument i's daily simple return on
    the equal-weight panel market daily return over the last ``lookback`` panel dates <= t
    (t included), requiring at least ``min_obs`` overlapping observations. |beta| is clipped
    from below at ``beta_clip`` (sign preserved, 0 -> +clip) to avoid explosive weights.
    Returns DataFrame[ts, code, beta].
    """
    if rets is None or mkt is None:
        rets, mkt = daily_market_returns(panel_dir)
    dates = pd.DatetimeIndex(rets.index)
    reb = pd.DatetimeIndex(pd.to_datetime(pd.Series(np.asarray(reb_dates)).drop_duplicates())).sort_values()
    if dates.tz is None and reb.tz is not None:
        dates = dates.tz_localize("UTC")
    elif dates.tz is not None and reb.tz is None:
        reb = reb.tz_localize("UTC")
    elif dates.tz is not None and reb.tz is not None:
        dates = dates.tz_convert("UTC")
        reb = reb.tz_convert("UTC")
    codes = [c for c in codes if c in rets.columns]
    R_all = rets[codes].to_numpy(dtype=float)
    m_all = mkt.to_numpy(dtype=float)
    rows = []
    for ts in reb:
        pos = int(dates.searchsorted(ts, side="right"))
        if pos <= 0:
            continue
        start = max(0, pos - int(lookback))
        R = R_all[start:pos]
        m = m_all[start:pos]
        mask = np.isfinite(R) & np.isfinite(m)[:, None]
        cnt = mask.sum(axis=0)
        Rm = np.where(mask, R, 0.0)
        Mm = np.where(mask, m[:, None], 0.0)
        sr = Rm.sum(axis=0)
        sm = Mm.sum(axis=0)
        c = np.maximum(cnt, 1).astype(float)
        cov = (Rm * Mm).sum(axis=0) - sr * sm / c
        var = (Mm * Mm).sum(axis=0) - sm * sm / c
        beta = np.full(len(codes), np.nan, dtype=float)
        ok = (cnt >= int(min_obs)) & (var > 0)
        beta[ok] = cov[ok] / var[ok]
        clipped = np.where(np.abs(beta) < beta_clip, np.where(beta < 0, -float(beta_clip), float(beta_clip)), beta)
        beta = np.where(np.isfinite(beta), clipped, np.nan)
        for code, b in zip(codes, beta):
            rows.append((ts, code, float(b)))
    return pd.DataFrame(rows, columns=["ts", "code", "beta"])


def newey_west_var(x, lag=0) -> float:
    """Newey-West long-run variance estimate of a series (Bartlett kernel, lag + 1)."""
    x = np.asarray(x, dtype=float).ravel()
    n = x.size
    if n < 2:
        return float("nan")
    xc = x - x.mean()
    v = float(np.dot(xc, xc) / n)
    lag = int(max(0, lag))
    for l in range(1, min(lag, n - 1) + 1):
        g = float(np.dot(xc[l:], xc[:-l]) / n)
        v += 2.0 * (1.0 - l / (lag + 1.0)) * g
    return v


def hac_tstat(x, lag=0) -> float:
    """t-stat of the mean with Newey-West HAC variance (lag = h - 1 for overlapping horizons)."""
    x = np.asarray(x, dtype=float).ravel()
    n = x.size
    if n < 3:
        return float("nan")
    v = newey_west_var(x, lag)
    if not np.isfinite(v) or v <= 0:
        return float("nan")
    return float(x.mean() / math.sqrt(v / n))


def _fold_of_year(year: int) -> str | None:
    for f, (a, b) in FOLD_BOUNDS.items():
        if a <= year <= b:
            return f
    return None


def summarize(pnl, detail=None, h=5, psr_trials=(15, 30, 50), boot_block=13, boot_n=1000, seed=7,
              n_trials=None, sr_sd=None) -> dict:
    """Headline statistics of a per-period P&L series.

    When ``n_trials`` is given, adds ``dsr_counted`` (DSR at that trial count, iid null SR sd)
    and, when ``sr_sd`` is also given, ``dsr_counted_emp`` (DSR with an empirical cross-trial
    per-period SR standard deviation).
    """
    pnl = pd.Series(pnl).dropna().sort_index()
    n = len(pnl)
    if n < 3:
        return {"n_periods": int(n)}
    ppy = 252.0 / float(h)
    mu = float(pnl.mean())
    sd = float(pnl.std(ddof=1))
    sharpe = mu / sd * math.sqrt(ppy) if sd > 0 else float("nan")
    t_hac = hac_tstat(pnl.to_numpy(), lag=int(h) - 1)
    t_naive = mu / (sd / math.sqrt(n)) if sd > 0 else float("nan")
    ann_ret = float((1.0 + pnl).prod() ** (ppy / n) - 1.0)
    ann_vol = float(sd * math.sqrt(ppy))
    eq = (1.0 + pnl).cumprod()
    mdd = float((eq / eq.cummax() - 1.0).min())
    r = pnl.to_numpy()
    year_idx = pd.DatetimeIndex(pnl.index).year
    fold_sharpe = {}
    for f in FOLD_BOUNDS:
        sel = np.array([_fold_of_year(int(y)) == f for y in year_idx])
        if sel.sum() > 5 and np.std(r[sel], ddof=1) > 0:
            fold_sharpe[f] = float(np.mean(r[sel]) / np.std(r[sel], ddof=1) * math.sqrt(ppy))
        else:
            fold_sharpe[f] = None
    yearly = {}
    for y in sorted(set(year_idx)):
        sel = year_idx == y
        yearly[str(int(y))] = {
            "ret": float(np.prod(1.0 + r[sel]) - 1.0),
            "sharpe": float(np.mean(r[sel]) / np.std(r[sel], ddof=1) * math.sqrt(ppy)) if np.std(r[sel], ddof=1) > 0 else None,
        }
    lo, hi = block_bootstrap_ci(r, stat=lambda a: float(np.mean(a) / np.std(a, ddof=1) * math.sqrt(ppy)),
                                block=boot_block, n=boot_n, seed=seed)
    out = {
        "n_periods": int(n),
        "sharpe": float(sharpe),
        "t_hac": float(t_hac),
        "t_naive": float(t_naive),
        "ann_ret": ann_ret,
        "ann_vol": ann_vol,
        "maxdd": mdd,
        "cum": float(np.prod(1.0 + r) - 1.0),
        "psr": float(psr(r)),
        "sharpe_ci95": [float(lo), float(hi)],
        "fold_sharpe": fold_sharpe,
        "yearly": yearly,
    }
    for nt in psr_trials:
        out[f"dsr{nt}"] = float(deflated_sharpe_ratio(r, int(nt)))
    if n_trials is not None:
        out["n_trials"] = int(n_trials)
        out["dsr_counted"] = float(deflated_sharpe_ratio(r, int(n_trials)))
        if sr_sd is not None:
            out["empirical_sr_sd"] = float(sr_sd)
            out["dsr_counted_emp"] = float(deflated_sharpe_ratio(r, int(n_trials), sr_sd=float(sr_sd)))
    if detail is not None and len(detail) > 0:
        per_ts_turn = detail.groupby("ts")["turn"].sum()
        out["turnover"] = float(per_ts_turn.mean())
        out["cost_per_period"] = float(detail.groupby("ts")["cost"].sum().mean())
        gross = detail.groupby("ts")["gross"].sum()
        out["gross_sharpe"] = float(gross.mean() / gross.std(ddof=1) * math.sqrt(ppy)) if gross.std(ddof=1) > 0 else None
    return out


def permutation_null(scores, pret, q=0.15, weight_mode="invvol", spreads=None, cost_mult=1.0,
                     min_names=10, scale_col="scale", n_perm=100, seed=0, h=5,
                     beta_col="beta", beta_clip=0.1) -> dict:
    """Null distribution of the Sharpe: shuffle scores within each date (same weights/costs)."""
    rng = np.random.default_rng(seed)
    sharpes = []
    for _ in range(int(n_perm)):
        x = scores.copy()
        x["score"] = x.groupby("ts", observed=True)["score"].transform(lambda s: rng.permutation(s.to_numpy()))
        pnl, _d = run_cs_portfolio(x, pret, q=q, weight_mode=weight_mode, spreads=spreads, cost_mult=cost_mult,
                                   min_names=min_names, scale_col=scale_col, beta_col=beta_col,
                                   beta_clip=beta_clip)
        if len(pnl) > 5 and pnl.std(ddof=1) > 0:
            sharpes.append(float(pnl.mean() / pnl.std(ddof=1) * math.sqrt(252.0 / h)))
    arr = np.asarray(sharpes, dtype=float)
    if arr.size == 0:
        return {"n": 0}
    return {"n": int(arr.size), "mean": float(arr.mean()), "p95": float(np.quantile(arr, 0.95)),
            "max": float(arr.max())}


def ic_daily(df, score_col="score", ret_col="ret", lag=0) -> dict:
    """Daily cross-sectional rank IC (Spearman) with HAC t-stat (lag = h-1 when overlapping)."""
    ics = []
    for _ts, g in df.groupby("ts", sort=True):
        g = g[[score_col, ret_col]].dropna()
        if len(g) < 5:
            continue
        r = g[score_col].rank().corr(g[ret_col].rank())
        if np.isfinite(r):
            ics.append(float(r))
    arr = np.asarray(ics, dtype=float)
    if arr.size == 0:
        return {"n": 0}
    return {"n": int(arr.size), "ic": float(arr.mean()), "t_hac": hac_tstat(arr, lag=lag),
            "t_naive": float(arr.mean() / (arr.std(ddof=1) / math.sqrt(arr.size))) if arr.std(ddof=1) > 0 else float("nan")}
