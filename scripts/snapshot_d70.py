"""SKULD v3 — snapshot D70 (lecture seule, zéro entraînement).

Reconstruit les scores D70 (0,7 x rank Transformer A1 + 0,3 x rank specialists_pooled) depuis
out/night2_A1/*.parquet et out/preds_v3_spec_s0/h20/*.parquet, puis calcule depuis les séries :
  - ann_ret, ann_vol, maxDD, Calmar, win_rate (périodes), profit_factor, n_periods ;
  - exposition nette et brute moyenne par classe ;
  - top 5 / bottom 5 actifs contributeurs (net) ;
  - décomposition factorielle HAC (ew_long, sp500, usd_leg, gold, lowvol, trend, mom, meanrev) ;
  - performance par tercile de volatilité (cs_mkt_vol_20) et par année.
Écrit reports/snapshot_d70_metrics.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "src"), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import exp_v3_panel_mlp as E  # noqa: E402
import night_eval as NE  # noqa: E402
from skuld import evalp  # noqa: E402
from skuld.splits_v3 import FOLD_BOUNDS_V3  # noqa: E402
from skuld.universe_v3 import CLASS_OF_V3, CODES_V3  # noqa: E402

evalp.FOLD_BOUNDS = FOLD_BOUNDS_V3
PD = ROOT / "data" / "panel_v3" / "1d"
H = 20
Q = 0.15
W_T = 0.7
W_S = 0.3


def build_d70():
    fs = sorted((ROOT / "out" / "night2_A1").glob("*.parquet"))
    pr = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    pr["ts"] = pd.to_datetime(pr["ts"], utc=True)
    pr["r"] = pr.groupby(["seed", "ts"], observed=True)["score"].rank(pct=True) - 0.5
    t = pr.groupby(["ts", "code"], observed=True)["r"].mean().rename("T").reset_index()
    base = pr.drop_duplicates(["ts", "code"])[["ts", "code", "r_h20", "scale"]].copy()

    fs2 = sorted((ROOT / "out" / "preds_v3_spec_s0" / "h20").glob("*.parquet"))
    sp = pd.concat([pd.read_parquet(f) for f in fs2], ignore_index=True)
    sp["ts"] = pd.to_datetime(sp["ts"], utc=True)
    sp["S"] = sp.groupby("ts", observed=True)["spec"].rank(pct=True) - 0.5
    s = sp[["ts", "code", "S", "scale"]].drop_duplicates(["ts", "code"])

    m = t.merge(s, on=["ts", "code"], how="inner").merge(base[["ts", "code", "r_h20"]],
                                                         on=["ts", "code"], how="left")
    m["score"] = W_T * m["T"] + W_S * m["S"]
    return m, t, s, base


def fmt(x):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else float(x)


def main() -> int:
    m, t, s, base = build_d70()
    print("rows", len(m), "dates", m["ts"].nunique(), flush=True)

    ts_all = pd.concat([pd.read_parquet(PD / f"{c}.parquet", columns=["ts"]) for c in CODES_V3],
                       ignore_index=True)["ts"]
    dates = evalp.weekday_dates(ts_all)
    reb = evalp.rebalance_dates(dates, H)[:-1]
    pret = evalp.period_returns(PD, CODES_V3, reb)
    spreads = pd.read_csv(ROOT / "data" / "spreads_v3.csv").set_index("code")["spread_bps_med"].astype(float)

    sc = m[m["ts"].isin(set(reb))].copy()
    sc = sc[np.isfinite(sc["score"]) & np.isfinite(sc["scale"]) & (sc["scale"] > 0)]
    sc = sc[["ts", "code", "score", "scale"]].reset_index(drop=True)

    pnl, det = evalp.run_cs_portfolio(sc, pret, q=Q, weight_mode="invvol", spreads=spreads,
                                      cost_mult=1.0, min_names=10, scale_col="scale")
    st = evalp.summarize(pnl, det, h=H, n_trials=63)
    bench, _ = evalp.ew_benchmark(sc[["ts", "code"]], pret, spreads=spreads, cost_mult=1.0)
    diag = evalp.regression_diagnostics(pnl, bench, h=H)

    ppy = 252.0 / H
    det = det.copy()
    det["cls"] = det["code"].map(CLASS_OF_V3)

    out: dict = {"meta": {"source": "D70 = 0.7*rank(T A1 5 seeds) + 0.3*rank(specialists_pooled spec)",
                          "n_score_rows": int(len(sc)), "n_score_dates": int(sc["ts"].nunique())}}
    out["headline"] = {"ann_ret": fmt(st.get("ann_ret")), "ann_vol": fmt(st.get("ann_vol")),
                       "maxDD": fmt(st.get("maxdd")), "sharpe": fmt(st.get("sharpe")),
                       "t_hac": fmt(st.get("t_hac")), "calmar": fmt(st["ann_ret"] / abs(st["maxdd"])) if st.get("maxdd") else None,
                       "n_periods": int(len(pnl)),
                       "win_rate_periods": fmt(float((pnl > 0).mean())),
                       "profit_factor": fmt(float(pnl[pnl > 0].sum() / abs(pnl[pnl < 0].sum()))) if (pnl < 0).any() else None,
                       "turnover": fmt(st.get("turnover")),
                       "dsr63": fmt(st.get("dsr_counted")),
                       "t_alpha": fmt(diag.get("t_alpha")), "beta": fmt(diag.get("beta")),
                       "t_beta": fmt(diag.get("t_beta")),
                       "hedged_rolling_sharpe": fmt((diag.get("hedged_rolling") or {}).get("sharpe"))}

    # expositions par classe (moyenne par période)
    g = det.groupby(["ts", "cls"])["w"]
    net = g.sum().unstack(fill_value=0.0)
    gross = g.apply(lambda x: float(x.abs().sum())).unstack(fill_value=0.0)
    out["exposure_by_class_mean"] = {
        c: {"net": fmt(float(net[c].mean())) if c in net.columns else None,
            "gross": fmt(float(gross[c].mean())) if c in gross.columns else None}
        for c in ("fx", "index", "metal")}
    out["exposure_total_mean_net"] = fmt(float(net.sum(axis=1).mean()))
    out["exposure_total_mean_gross"] = fmt(float(gross.sum(axis=1).mean()))

    # attribution par actif
    per_code = det.groupby("code")[["gross", "cost", "net"]].sum().sort_values("net", ascending=False)
    out["top5_net"] = {c: fmt(float(per_code.loc[c, "net"])) for c in per_code.index[:5]}
    out["bottom5_net"] = {c: fmt(float(per_code.loc[c, "net"])) for c in per_code.index[-5:]}
    out["per_class_net"] = {c: fmt(float(det[det["cls"] == c]["net"].sum())) for c in ("fx", "index", "metal")}

    # facteurs (même construction que audit_a2.py)
    factors = {"ew_long": bench.reindex(pnl.index).astype(float)}
    cols = ["ts", "code", "ret_5", "rv_20", "sma_ratio_20_60", "close"]
    df = pd.concat([pd.read_parquet(PD / f"{c}.parquet", columns=cols) for c in CODES_V3], ignore_index=True)
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    df = df.sort_values(["code", "ts"]).reset_index(drop=True)
    df["logc"] = np.log(df["close"].to_numpy("float64"))
    g2 = df.groupby("code")["logc"]
    df["mom_12_1"] = g2.shift(20) - g2.shift(272)
    df["meanrev_5"] = -df["ret_5"]
    df["trend_20_60"] = df["sma_ratio_20_60"]
    df["lowvol"] = -df["rv_20"]
    sub = df[df["ts"].isin(set(reb))].copy()
    for name in ("mom_12_1", "meanrev_5", "trend_20_60", "lowvol"):
        ssc = sub[["ts", "code", name, "rv_20"]].rename(columns={name: "score"}).dropna()
        ssc["scale"] = ssc["rv_20"].astype(float) * np.sqrt(H)
        ssc = ssc[np.isfinite(ssc["score"]) & np.isfinite(ssc["scale"])]
        pf, _ = evalp.run_cs_portfolio(ssc, pret, q=Q, weight_mode="invvol", spreads=spreads,
                                       cost_mult=1.0, min_names=10, scale_col="scale")
        factors[name] = pf.reindex(pnl.index).astype(float)
    for name, codes in (("sp500", ["USA500.IDX-USD"]),
                        ("usd_leg", ["USD-JPY", "USD-CAD", "USD-CHF"]),
                        ("gold", ["XAU-USD"])):
        factors[name] = pret[pret["code"].isin(codes)].groupby("ts")["ret_simple"].mean().reindex(pnl.index).astype(float)
    fe = {}
    for name, f in factors.items():
        mm = pd.concat([pnl.rename("y"), f.rename("x")], axis=1).dropna()
        if len(mm) < 10 or mm["x"].std() == 0:
            continue
        r = evalp.hac_ols(mm["y"].to_numpy(), mm["x"].to_numpy(), lag=H - 1)
        fe[name] = {"corr": fmt(float(mm["y"].corr(mm["x"]))), "beta": fmt(r.get("beta")),
                    "t_beta": fmt(r.get("t_beta")), "r2": fmt(r.get("r2")), "n": int(len(mm))}
    out["factor_exposures"] = fe

    # terciles de volatilité (cs_mkt_vol_20)
    pv = pd.concat([pd.read_parquet(PD / f"{c}.parquet", columns=["ts", "cs_mkt_vol_20"]) for c in CODES_V3],
                   ignore_index=True)
    pv["ts"] = pd.to_datetime(pv["ts"], utc=True)
    vmap = pv.drop_duplicates("ts").set_index("ts")["cs_mkt_vol_20"].astype(float)
    vol_p = vmap.reindex(pnl.index)
    terc = vol_p.quantile([1 / 3, 2 / 3]).to_numpy()
    reg = {}
    for lab, mask in (("low", vol_p <= terc[0]), ("mid", (vol_p > terc[0]) & (vol_p <= terc[1])),
                      ("high", vol_p > terc[1])):
        x = pnl[mask.to_numpy()]
        reg[lab] = {"n": int(mask.sum()),
                    "sharpe": fmt(float(x.mean() / x.std(ddof=1) * np.sqrt(ppy))) if len(x) > 2 else None,
                    "ann_ret": fmt(float(x.mean() * ppy)), "vol": fmt(float(x.std(ddof=1) * np.sqrt(ppy))) if len(x) > 1 else None}
    out["vol_regime_terciles"] = {"thresholds": [float(x) for x in terc], "buckets": reg}

    # par année
    yr = {}
    for y, x in pnl.groupby(pnl.index.year):
        yr[str(int(y))] = {"n": int(len(x)), "sum_ret": fmt(float(x.sum())),
                           "mean": fmt(float(x.mean())),
                           "sharpe": fmt(float(x.mean() / x.std(ddof=1) * np.sqrt(ppy))) if len(x) > 2 else None}
    out["by_year"] = yr

    outp = ROOT / "reports" / "snapshot_d70_metrics.json"
    outp.write_text(json.dumps(out, indent=1, allow_nan=False), encoding="utf-8")
    print(json.dumps(out["headline"], indent=1), flush=True)
    print("wrote", outp, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
