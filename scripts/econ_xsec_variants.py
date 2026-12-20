"""Cross-sectional strategy variants: smoothing, universe filters, quantiles, buffer/hysteresis.

Outputs reports/xsec_variants_{tf}.json and prints a summary table.
Usage: python scripts/econ_xsec_variants.py --tf 1d --horizons 1 5 20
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


def build_portfolio(df: pd.DataFrame, score_col: str, h: int, tf: str, q: float, max_spread: float | None,
                    smooth_hl: float | None) -> dict:
    d = df.copy()
    d = d[np.isfinite(d["r_h"].to_numpy("float64")) & np.isfinite(d[score_col].to_numpy("float64"))]
    if max_spread is not None:
        d = d[d["spread_bps_med"] <= max_spread]
    d = d[np.isfinite(d["spread_bps_med"])].copy()
    if smooth_hl:
        d = d.sort_values(["code", "ts"])
        d["score"] = d.groupby("code")[score_col].transform(lambda s: s.ewm(halflife=smooth_hl, adjust=False).mean())
    else:
        d["score"] = d[score_col]

    dates = np.sort(d["ts"].unique())
    rebal = dates[::h]
    d = d[d["ts"].isin(set(rebal))].copy()

    parts = []
    for ts, g in d.groupby("ts"):
        n = len(g)
        if n < 10:
            continue
        k = max(1, int(np.floor(n * q)))
        s = g.sort_values("score")
        w = pd.Series(0.0, index=g.index)
        w.loc[s.index[-k:]] = 0.5 / k
        w.loc[s.index[:k]] = -0.5 / k
        parts.append(pd.DataFrame({"ts": ts, "code": g["code"], "fold": g["fold"], "ix": g["ix"], "w": w,
                                   "r_h": g["r_h"], "spread": g["spread_bps_med"]}))
    if not parts:
        return {"sharpe": np.nan}
    p = pd.concat(parts, ignore_index=True).sort_values(["code", "ts"])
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
    out = {
        "sharpe": float(mu / sd * np.sqrt(ppy)) if sd > 0 else np.nan,
        "tstat": float(mu / (sd / np.sqrt(n))) if sd > 0 else np.nan,
        "gross_sharpe": float(gp.mean() / gp.std(ddof=1) * np.sqrt(ppy)) if gp.std(ddof=1) > 0 else np.nan,
        "ann_ret": float(mu * ppy), "ann_vol": float(sd * np.sqrt(ppy)),
        "n_periods": int(n), "avg_turn": float(p["turn"].sum() / n),
        "psr": float(psr(port.to_numpy())), "dsr1": float(deflated_sharpe_ratio(port.to_numpy(), 1)),
        "cum": float(np.expm1(np.log1p(port).sum())),
    }
    # per-fold sharpe from the net series
    ts_fold = p.groupby("ts")["fold"].first()
    pf = {}
    for fn in p["fold"].unique():
        idx = ts_fold[ts_fold == fn].index
        ser = port.reindex(idx).dropna()
        if len(ser) > 5 and ser.std(ddof=1) > 0:
            pf[str(fn)] = float(ser.mean() / ser.std(ddof=1) * np.sqrt(ppy))
    out["fold_sharpe"] = pf
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tf", default="1d", choices=["1d", "1h"])
    ap.add_argument("--horizons", nargs="+", type=int, default=[1, 5, 20])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    spreads = pd.read_csv(SPREADS)[["code", "spread_bps_med"]]

    results = {}
    for h in args.horizons:
        df = load_preds(args.tf, h, args.seed).merge(spreads, on="code", how="left")
        df["s_dir"] = 2.0 * df["p_dir"] - 1.0
        df["s_mu"] = df["mu_z"]
        df["s_q50"] = df["qz_50"]

        rows = []
        variants = [
            # score, q, max_spread, smooth_hl
            ("s_q50", 0.20, None, None),
            ("s_q50", 0.20, 15.0, None),
            ("s_q50", 0.20, None, 5.0),
            ("s_q50", 0.20, 15.0, 5.0),
            ("s_q50", 0.10, 15.0, 5.0),
            ("s_q50", 0.33, 15.0, 5.0),
            ("s_q50", 0.20, 15.0, 10.0),
            ("s_dir", 0.20, 15.0, 5.0),
            ("s_dir", 0.20, None, None),
            ("s_mu", 0.20, 15.0, 5.0),
        ]
        for sc, q, ms, hl in variants:
            r = build_portfolio(df, sc, h, args.tf, q, ms, hl)
            r.update({"score": sc, "q": q, "max_spread": ms, "smooth_hl": hl})
            rows.append(r)
        tab = pd.DataFrame(rows)
        print(f"\n=== XSEC VARIANTS {args.tf} h={h}")
        cols = ["score", "q", "max_spread", "smooth_hl", "sharpe", "tstat", "gross_sharpe", "ann_ret", "ann_vol",
                "avg_turn", "psr", "cum"]
        with pd.option_context("display.width", 250, "display.max_rows", 100):
            print(tab[cols].round(3).to_string(index=False))
        print("fold sharpes (last variant):", tab.iloc[-1]["fold_sharpe"])
        results[f"h{h}"] = rows

    REP_DIR.mkdir(exist_ok=True)
    (REP_DIR / f"xsec_variants_{args.tf}.json").write_text(json.dumps(results, indent=1))
    print("\nwrote", REP_DIR / f"xsec_variants_{args.tf}.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
