"""Clean evaluation harness for cross-sectional strategies (SKULD phase 2).

Fixes the phase-1 rebalance-grid defect:
- rebalance dates live on the weekday (Mon-Fri) calendar, spaced exactly h trading days apart;
- period returns are computed on actual closes from the panel (asof last close on holidays), so
  consecutive periods are disjoint and chain multiplicatively;
- portfolio P&L uses simple returns (weighted sum), not a sum of log returns;
- costs: turnover x 0.5 x spread_bps x 1e-4 x cost_mult;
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
    "newey_west_var",
    "hac_tstat",
    "summarize",
    "permutation_null",
    "ic_daily",
    "FOLD_BOUNDS",
]

# fold name -> (first year, last year) inclusive; test calendars of the daily folds
FOLD_BOUNDS = {"f1": (2016, 2017), "f2": (2018, 2019), "f3": (2020, 2021), "f4": (2022, 2023), "f5": (2024, 2026)}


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


def build_weights(scores, q=0.15, weight_mode="invvol", min_names=10, scale_col="scale"):
    """Long/short weights from a per-date score.

    scores: DataFrame with columns ts, code, score and (for invvol) scale.
    Per date: k = max(1, floor(n*q)) names per side; each leg gross 0.5 (dollar-neutral, gross 1).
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
        if weight_mode == "invvol":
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


def run_cs_portfolio(scores, pret, q=0.15, weight_mode="invvol", spreads=None, cost_mult=1.0,
                     min_names=10, scale_col="scale"):
    """Build and evaluate a cross-sectional long/short portfolio on disjoint period returns.

    scores: DataFrame[ts, code, score, scale]; pret: output of period_returns (code, ts, ret_simple...).
    spreads: Series or dict code -> spread_bps (median); missing codes get the median of given spreads.
    Returns (pnl Series indexed by ts, detail DataFrame).
    """
    w = build_weights(scores, q=q, weight_mode=weight_mode, min_names=min_names, scale_col=scale_col)
    if w.empty:
        return pd.Series(dtype=float), pd.DataFrame()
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
    m["cost"] = m["turn"] * 0.5 * m["spread_bps"] * 1e-4 * float(cost_mult)
    m["gross"] = m["w"] * m["ret_simple"]
    m["net"] = m["gross"] - m["cost"]
    detail = m.sort_values(["ts", "code"]).reset_index(drop=True)
    pnl = detail.groupby("ts")["net"].sum().sort_index()
    return pnl, detail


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


def summarize(pnl, detail=None, h=5, psr_trials=(15, 30, 50), boot_block=13, boot_n=1000, seed=7) -> dict:
    """Headline statistics of a per-period P&L series."""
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
    if detail is not None and len(detail) > 0:
        per_ts_turn = detail.groupby("ts")["turn"].sum()
        out["turnover"] = float(per_ts_turn.mean())
        out["cost_per_period"] = float(detail.groupby("ts")["cost"].sum().mean())
        gross = detail.groupby("ts")["gross"].sum()
        out["gross_sharpe"] = float(gross.mean() / gross.std(ddof=1) * math.sqrt(ppy)) if gross.std(ddof=1) > 0 else None
    return out


def permutation_null(scores, pret, q=0.15, weight_mode="invvol", spreads=None, cost_mult=1.0,
                     min_names=10, scale_col="scale", n_perm=100, seed=0, h=5) -> dict:
    """Null distribution of the Sharpe: shuffle scores within each date (same weights/costs)."""
    rng = np.random.default_rng(seed)
    sharpes = []
    for _ in range(int(n_perm)):
        x = scores.copy()
        x["score"] = x.groupby("ts", observed=True)["score"].transform(lambda s: rng.permutation(s.to_numpy()))
        pnl, _d = run_cs_portfolio(x, pret, q=q, weight_mode=weight_mode, spreads=spreads, cost_mult=cost_mult,
                                   min_names=min_names, scale_col=scale_col)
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
