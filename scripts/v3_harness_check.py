"""SKULD v3 harness check (step 0.3): the evaluation harness runs on the v3 panel.

- equal-weight long portfolio on the 31 names (P&L net, h=20)
- a demo score (cs_ret_20) through evalp.run_cs_portfolio (invvol weights, q=0.15)
- EW benchmark, regression diagnostics, summarize (Sharpe, t_hac, DSR, folds)
- fold coverage table for FOLDS_1D_V3 (reb dates inside each test window)

Writes reports/v3_harness_check.json.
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
from skuld.splits_v3 import FOLDS_1D_V3, FOLD_BOUNDS_V3  # noqa: E402
from skuld.universe_v3 import CODES_V3  # noqa: E402

PD = ROOT / "data" / "panel_v3" / "1d"
H = 20
evalp.FOLD_BOUNDS = FOLD_BOUNDS_V3   # v3 folds (2017-2026), not the phase-2 boundaries


def main() -> int:
    frames = [pd.read_parquet(PD / f"{c}.parquet", columns=["ts", "code", "cls", "close", "cs_ret_20",
                                                             "rv_20", "z_h20"])
              for c in CODES_V3]
    df = pd.concat(frames, ignore_index=True)
    df["ts"] = pd.to_datetime(df["ts"], utc=True)

    dates = evalp.weekday_dates(df["ts"])
    reb = evalp.rebalance_dates(dates, H)
    pret = evalp.period_returns(PD, CODES_V3, reb)
    spreads = pd.read_csv(ROOT / "data" / "spreads_v3.csv").set_index("code")["spread_bps_med"].astype(float)

    # ---- 1) equal-weight long portfolio
    w = pd.DataFrame({"ts": np.repeat(reb[:-1], len(CODES_V3)),
                      "code": np.tile(CODES_V3, len(reb) - 1)})
    w["w"] = 1.0 / len(CODES_V3)
    pnl_ew, det_ew = evalp.run_weight_portfolio(w, pret, spreads=spreads, cost_mult=1.0)
    st_ew = evalp.summarize(pnl_ew, det_ew, h=H)

    # ---- 2) demo score (cs_ret_20) through the cross-sectional chain
    sc = df[df["ts"].isin(set(reb))][["ts", "code", "cs_ret_20", "rv_20"]].copy()
    sc = sc.rename(columns={"cs_ret_20": "score"})
    sc["scale"] = sc["rv_20"].astype(float) * np.sqrt(H)
    sc = sc.dropna(subset=["score", "scale"])
    pnl, det = evalp.run_cs_portfolio(sc, pret, q=0.15, weight_mode="invvol", spreads=spreads,
                                      cost_mult=1.0, min_names=10, scale_col="scale")
    st = evalp.summarize(pnl, det, h=H)
    bench, _ = evalp.ew_benchmark(sc[["ts", "code"]], pret, spreads=spreads, cost_mult=1.0)
    diag = evalp.regression_diagnostics(pnl, bench, h=H)

    # ---- 3) fold coverage (reb dates in test windows)
    folds = {}
    for f in FOLDS_1D_V3:
        a, b = pd.Timestamp(f.test_start, tz="UTC"), pd.Timestamp(f.test_end, tz="UTC")
        folds[f.name] = int(((reb[:-1] >= a) & (reb[:-1] <= b)).sum())

    out = {
        "h": H, "n_dates": int(len(dates)), "n_reb": int(len(reb)), "n_periods": int(len(pnl)),
        "ew_long": {k: st_ew.get(k) for k in ("sharpe", "t_hac", "ann_ret", "ann_vol", "maxdd",
                                              "turnover", "n_periods", "fold_sharpe")},
        "demo_score_cs_ret_20": {"sharpe": st.get("sharpe"), "t_hac": st.get("t_hac"),
                                 "ann_ret": st.get("ann_ret"), "maxdd": st.get("maxdd"),
                                 "turnover": st.get("turnover"), "n_periods": st.get("n_periods"),
                                 "fold_sharpe": st.get("fold_sharpe"),
                                 "dsr": st.get("dsr_15"), "alpha": diag.get("alpha"),
                                 "t_alpha": diag.get("t_alpha"), "beta": diag.get("beta"),
                                 "hedged_rolling_sharpe": (diag.get("hedged_rolling") or {}).get("sharpe")},
        "folds_reb_dates": folds,
    }
    p = ROOT / "reports" / "v3_harness_check.json"
    p.write_text(json.dumps(out, default=str, indent=1), encoding="utf-8")
    print(json.dumps(out, default=str, indent=1)[:2500])
    print("wrote", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
