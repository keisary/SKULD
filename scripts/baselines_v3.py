"""SKULD v3 — Phase 1.1: naive baselines to beat (h=20, 31-instrument panel, folds v3).

Baselines (cross-sectional, q=0.15, invvol weights, costs from data/spreads_v3.csv):
  - ew_long       : equal-weight long the 31 names (the passive benchmark)
  - mom_12_1      : 12-month momentum skipping the last month
  - meanrev_5     : minus the 5-day return (short-term reversal)
  - trend_20_60   : sma_ratio_20_60 (20d SMA vs 60d SMA, long/short)
  - lowvol        : minus rv_20 (long low-vol / short high-vol)
  - ew_voltarget  : ew_long scaled to 10% annualised vol (trailing 12-period vol, cap 3x)

Each evaluated with evalp harness: Sharpe, t_hac, alpha t vs the EW benchmark,
fold sharpe (folds v3), DSR at 15/30/50, costs x2 / x3.

Writes reports/baselines_v3.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from skuld import evalp  # noqa: E402
from skuld.splits_v3 import FOLD_BOUNDS_V3  # noqa: E402
from skuld.universe_v3 import CODES_V3  # noqa: E402

PD = ROOT / "data" / "panel_v3" / "1d"
H = 20
Q = 0.15
evalp.FOLD_BOUNDS = FOLD_BOUNDS_V3

KEEP = ("n_periods", "sharpe", "t_hac", "ann_ret", "ann_vol", "maxdd", "turnover", "psr",
        "dsr15", "dsr30", "dsr50", "fold_sharpe", "gross_sharpe", "sharpe_ci95")


def load() -> pd.DataFrame:
    cols = ["ts", "code", "cls", "close", "ret_5", "rv_20", "sma_ratio_20_60", "z_h20"]
    df = pd.concat([pd.read_parquet(PD / f"{c}.parquet", columns=cols) for c in CODES_V3],
                   ignore_index=True)
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    df = df.sort_values(["code", "ts"]).reset_index(drop=True)
    logc = np.log(df["close"].to_numpy("float64"))
    df["logc"] = logc
    g = df.groupby("code")["logc"]
    df["mom_12_1"] = g.shift(20) - g.shift(272)
    df["meanrev_5"] = -df["ret_5"]
    df["trend_20_60"] = df["sma_ratio_20_60"]
    df["lowvol"] = -df["rv_20"]
    return df


def main() -> int:
    df = load()
    dates = evalp.weekday_dates(df["ts"])
    reb = evalp.rebalance_dates(dates, H)[:-1]          # drop the last (no next period)
    pret = evalp.period_returns(PD, CODES_V3, reb)
    spreads = pd.read_csv(ROOT / "data" / "spreads_v3.csv").set_index("code")["spread_bps_med"].astype(float)

    out: dict = {"meta": {"h": H, "q": Q, "n_reb": int(len(reb)), "n_codes": len(CODES_V3),
                          "cost_mult": 1.0, "spreads": "data/spreads_v3.csv"},
                 "baselines": {}}

    # ---------------- EW long (weight portfolio, constant weights)
    w = pd.DataFrame({"ts": np.repeat(reb, len(CODES_V3)), "code": np.tile(CODES_V3, len(reb))})
    w["w"] = 1.0 / len(CODES_V3)
    pnl_ew, det_ew = evalp.run_weight_portfolio(w, pret, spreads=spreads, cost_mult=1.0)
    st_ew = evalp.summarize(pnl_ew, det_ew, h=H)
    out["baselines"]["ew_long"] = {k: st_ew.get(k) for k in KEEP}
    out["baselines"]["ew_long"]["costs"] = {}
    for cm in (1, 2, 3):
        p, d = evalp.run_weight_portfolio(w, pret, spreads=spreads, cost_mult=float(cm))
        out["baselines"]["ew_long"]["costs"][f"x{cm}"] = evalp.summarize(p, d, h=H).get("sharpe")

    # ---------------- vol-target EW: scale by 10% / trailing vol (12 periods = 240d)
    ppy = 252.0 / H
    rv = pnl_ew.rolling(12, min_periods=6).std() * np.sqrt(ppy)
    scale = (0.10 / rv).clip(upper=3.0).shift(1).fillna(1.0)
    pnl_vt = (pnl_ew * scale).dropna()
    st_vt = evalp.summarize(pnl_vt, None, h=H)
    out["baselines"]["ew_voltarget"] = {k: st_vt.get(k) for k in KEEP if k in st_vt}

    bench, _ = evalp.ew_benchmark(w[["ts", "code"]].drop_duplicates(), pret, spreads=spreads,
                                  cost_mult=1.0)

    # ---------------- cross-sectional score baselines
    sub = df[df["ts"].isin(set(reb))].copy()
    for name in ("mom_12_1", "meanrev_5", "trend_20_60", "lowvol"):
        sc = sub[["ts", "code", name, "rv_20"]].rename(columns={name: "score"}).dropna()
        sc["scale"] = sc["rv_20"].astype(float) * np.sqrt(H)
        sc = sc[np.isfinite(sc["score"]) & np.isfinite(sc["scale"])]
        pnl, det = evalp.run_cs_portfolio(sc, pret, q=Q, weight_mode="invvol", spreads=spreads,
                                          cost_mult=1.0, min_names=10, scale_col="scale")
        st = evalp.summarize(pnl, det, h=H)
        diag = evalp.regression_diagnostics(pnl, bench, h=H)
        rec = {k: st.get(k) for k in KEEP}
        rec.update({"alpha": diag.get("alpha"), "t_alpha": diag.get("t_alpha"),
                    "beta": diag.get("beta"),
                    "hedged_rolling_sharpe": (diag.get("hedged_rolling") or {}).get("sharpe")})
        rec["costs"] = {}
        for cm in (2, 3):
            p2, _ = evalp.run_cs_portfolio(sc, pret, q=Q, weight_mode="invvol", spreads=spreads,
                                           cost_mult=float(cm), min_names=10, scale_col="scale")
            rec["costs"][f"x{cm}"] = evalp.summarize(p2, None, h=H).get("sharpe")
        out["baselines"][name] = rec
        print(f"{name:14s} SR {st['sharpe']:+.3f} t {st['t_hac']:+.2f} a_t {diag.get('t_alpha'):+.2f} "
              f"turn {st.get('turnover', float('nan')):.2f} folds "
              f"{[round(v, 2) if v else None for v in (st.get('fold_sharpe') or {}).values()]}", flush=True)

    p = ROOT / "reports" / "baselines_v3.json"
    p.write_text(json.dumps(out, default=str, indent=1), encoding="utf-8")
    print("ew_long        SR %+.3f t %+.2f" % (st_ew["sharpe"], st_ew["t_hac"]))
    print("wrote", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
