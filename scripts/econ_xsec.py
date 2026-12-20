"""Cross-sectional evaluation: daily rank-IC and dollar-neutral long/short quantile portfolios (net of spreads).

Usage: python scripts/econ_xsec.py --tf 1d --horizons 1 5 20
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from skuld.metrics import deflated_sharpe_ratio, psr  # noqa: E402
from skuld.panel import load_panel  # noqa: E402

PRED_DIR = ROOT / "out" / "preds"
REP_DIR = ROOT / "reports"
SPREADS = ROOT / "data" / "spreads.csv"


def load_preds(tf: str, h: int, seed: int = 0) -> pd.DataFrame:
    files = sorted((PRED_DIR / tf / f"h{h}").glob(f"f*_s{seed}.parquet"))
    fr = []
    for f in files:
        d = pd.read_parquet(f)
        d["fold"] = f.stem.split("_s")[0]
        fr.append(d)
    return pd.concat(fr, ignore_index=True)


def hac_t(x, lag: int = 0) -> float:
    """t-stat of the mean with Newey-West HAC variance (lag l)."""
    x = np.asarray(x, dtype="float64")
    n = x.size
    if n < 3:
        return float("nan")
    xc = x - x.mean()
    var = float(np.dot(xc, xc) / n)
    for k in range(1, lag + 1):
        if k >= n:
            break
        var += 2.0 * (1.0 - k / (lag + 1.0)) * float(np.dot(xc[k:], xc[:-k]) / n)
    if var <= 0:
        return float("nan")
    return float(x.mean() / np.sqrt(var / n))


def rank_ic(df: pd.DataFrame, score_col: str, y: str, min_n: int = 10, lag: int = 0) -> dict:
    """Daily cross-sectional Spearman IC series (HAC t-stat with `lag`)."""
    ics, n_days = [], 0
    for _, g in df.groupby("ts"):
        g = g[[score_col, y]].replace([np.inf, -np.inf], np.nan).dropna()
        if len(g) < min_n:
            continue
        r = g[score_col].rank().corr(g[y].rank())
        if np.isfinite(r):
            ics.append(r)
            n_days += 1
    ics = np.array(ics)
    t = hac_t(ics, lag) if len(ics) > 2 else float("nan")
    return {"ic_mean": float(ics.mean()) if len(ics) else np.nan, "ic_t": float(t),
            "ic_ir": float(ics.mean() / ics.std(ddof=1)) if len(ics) > 2 and ics.std(ddof=1) > 0 else np.nan,
            "n_days": int(n_days), "share_pos": float((ics > 0).mean()) if len(ics) else np.nan}


def quantile_ls(df: pd.DataFrame, score_col: str, h: int, tf: str, q: float = 0.2, min_n: int = 10) -> dict:
    """Dollar-neutral long top-q / short bottom-q cross-sectional portfolio, net of spread costs."""
    d = df[np.isfinite(df["r_h"].to_numpy("float64"))].copy()
    # non-overlapping periods at calendar level: rebalance every h-th date of the test calendar
    dates = np.sort(d["ts"].unique())
    rebal = set(dates[::h])
    d = d[d["ts"].isin(rebal)].copy()
    d = d[np.isfinite(d[score_col].to_numpy("float64")) & d["spread_bps_med"].notna()]
    rows = []
    for ts, g in d.groupby("ts"):
        n = len(g)
        if n < min_n:
            continue
        k = max(1, int(np.floor(n * q)))
        s = g.sort_values(score_col)
        short = s.iloc[:k]
        long = s.iloc[-k:]
        w = pd.Series(0.0, index=g.index)
        w.loc[long.index] = 0.5 / k
        w.loc[short.index] = -0.5 / k
        rows.append(pd.DataFrame({"ts": ts, "code": g["code"], "ix": g["ix"], "w": w, "r_h": g["r_h"],
                                  "spread": g["spread_bps_med"]}))
    if not rows:
        return {"sharpe": np.nan, "n_periods": 0}
    p = pd.concat(rows, ignore_index=True).sort_values(["code", "ix"])
    p["w_prev"] = p.groupby("code")["w"].shift(1).fillna(0.0)
    p["turn"] = (p["w"] - p["w_prev"]).abs()
    p["gross"] = p["w"] * p["r_h"]
    p["cost"] = p["turn"] * 0.5 * p["spread"] * 1e-4
    p["net"] = p["gross"] - p["cost"]
    port = p.groupby("ts")["net"].sum().sort_index()
    gp = p.groupby("ts")["gross"].sum().sort_index()
    ppy = (252 if tf == "1d" else 252 * 24) / h
    n = len(port)
    sd = port.std(ddof=1)
    mu = port.mean()
    sharpe = mu / sd * np.sqrt(ppy) if sd > 0 else np.nan
    t = mu / (sd / np.sqrt(n)) if sd > 0 else np.nan
    return {
        "sharpe": float(sharpe), "tstat": float(t), "gross_sharpe": float(gp.mean() / gp.std(ddof=1) * np.sqrt(ppy)) if gp.std(ddof=1) > 0 else np.nan,
        "ann_ret": float(mu * ppy), "ann_vol": float(sd * np.sqrt(ppy)), "n_periods": int(n),
        "avg_turn": float(p["turn"].sum() / n), "psr": float(psr(port.to_numpy())),
        "dsr1": float(deflated_sharpe_ratio(port.to_numpy(), 1)), "cum": float(np.expm1(np.log1p(port).sum())),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tf", default="1d", choices=["1d", "1h"])
    ap.add_argument("--horizons", nargs="+", type=int, default=[1, 5, 20])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--q", type=float, default=0.2)
    args = ap.parse_args()

    spreads = pd.read_csv(SPREADS)[["code", "spread_bps_med"]]
    panel_ctx = None
    if args.tf == "1d":
        ctx = load_panel("1d", columns=["code", "ix", "close"])
        ctx = ctx.sort_values(["code", "ix"]).reset_index(drop=True)
        ctx["mom252"] = ctx.groupby("code", observed=True)["close"].transform(lambda s: s / s.shift(252) - 1.0)
        panel_ctx = ctx[["code", "ix", "mom252"]]

    results = {}
    for h in args.horizons:
        df = load_preds(args.tf, h, args.seed).merge(spreads, on="code", how="left")
        df["s_dir"] = 2.0 * df["p_dir"] - 1.0
        df["s_tb"] = df["p_tb_bull"] - df["p_tb_bear"]
        df["s_mu"] = df["mu_z"]
        df["s_q50"] = df["qz_50"]
        if panel_ctx is not None:
            df = df.merge(panel_ctx, on=["code", "ix"], how="left")
            df["s_mom"] = df["mom252"]

        print(f"\n=== XS {args.tf} h={h} q={args.q} rows={len(df)}")
        out = {}
        for sc in ["s_dir", "s_tb", "s_mu", "s_q50", "s_mom"]:
            if sc not in df.columns:
                continue
            ic = rank_ic(df, sc, "r_h", lag=h - 1)
            ls = quantile_ls(df, sc, h, args.tf, q=args.q)
            out[sc] = {"ic": ic, "ls": ls}
            print(f" {sc:6s} IC {ic['ic_mean']:+.4f} (t={ic['ic_t']:+.2f}, IR={ic['ic_ir']:+.3f}, days={ic['n_days']})"
                  f" | LS Sharpe {ls.get('sharpe', float('nan')):+.3f} t={ls.get('tstat', float('nan')):+.2f}"
                  f" gross_sh={ls.get('gross_sharpe', float('nan')):+.3f} turn={ls.get('avg_turn', float('nan')):.3f}"
                  f" ann={ls.get('ann_ret', float('nan')):+.4f} psr={ls.get('psr', float('nan')):.3f}")
        results[f"h{h}"] = out

    REP_DIR.mkdir(exist_ok=True)
    (REP_DIR / f"econ_xsec_{args.tf}.json").write_text(json.dumps(results, indent=1))
    print("\nwrote", REP_DIR / f"econ_xsec_{args.tf}.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
