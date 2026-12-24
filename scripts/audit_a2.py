"""Audit A2 — Transformer MSE ensemble : DSR au vrai N, attribution, coûts, sensibilités.

Lit les prédictions out/preds_v3_panel_tf_torch_mse/h20 (5 folds x 3 seeds) → ensemble
(moyenne des rangs percentiles par date), puis :
  - DSR à N=45 (essais v3) et N=248 (v3 + phase 2)
  - attribution par actif / classe (brut, coût, net), part du net
  - test sans les 3 actifs les plus chers (GAS, XPT, XAG)
  - régimes de volatilité (terciles de cs_mkt_vol_20)
  - expositions factorielles (EW, S&P, USD, mom_12_1, meanrev_5, trend_20_60, lowvol)
  - win rate, profit factor, frais moyens bps/période
  - sensibilité q ∈ {0.10, 0.15, 0.20, 0.25}
  - scénarios de swap (0/1/2/3/5 %/an) et grille par classe ; commissions 0/0.5/1/2 bps
Sortie : reports/audit_a2_metrics.json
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
from skuld import evalp  # noqa: E402
from skuld.metrics import deflated_sharpe_ratio  # noqa: E402
from skuld.splits_v3 import FOLD_BOUNDS_V3  # noqa: E402
from skuld.universe_v3 import CLASS_OF_V3, CODES_V3  # noqa: E402

evalp.FOLD_BOUNDS = FOLD_BOUNDS_V3

PD = ROOT / "data" / "panel_v3" / "1d"
PRED = ROOT / "out" / "preds_v3_panel_tf_torch_mse"
OUT = ROOT / "reports" / "audit_a2_metrics.json"
H = 20
Q = 0.15
EXPENSIVE3 = ["GAS.CMD-USD", "XPT.CMD-USD", "XAG-USD"]


def load_preds() -> pd.DataFrame:
    fs = sorted(PRED.glob("panel_tf_torch_*.parquet")) or sorted((PRED / "h20").glob("panel_tf_torch_*.parquet"))
    if not fs:
        raise FileNotFoundError(f"no preds under {PRED}")
    pr = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    pr["ts"] = pd.to_datetime(pr["ts"], utc=True)
    return pr


def harness(sc: pd.DataFrame, pret, spreads, q=Q, n_trials=45, tag="") -> dict:
    """Standard harness on a score frame [ts, code, score, scale]."""
    pnl, det = evalp.run_cs_portfolio(sc, pret, q=q, weight_mode="invvol", spreads=spreads,
                                      cost_mult=1.0, min_names=10, scale_col="scale")
    st = evalp.summarize(pnl, det, h=H, n_trials=n_trials)
    bench, _ = evalp.ew_benchmark(sc[["ts", "code"]], pret, spreads=spreads, cost_mult=1.0)
    diag = evalp.regression_diagnostics(pnl, bench, h=H)
    costs = {}
    for cm in (2, 3):
        p2, _ = evalp.run_cs_portfolio(sc, pret, q=q, weight_mode="invvol", spreads=spreads,
                                       cost_mult=float(cm), min_names=10, scale_col="scale")
        costs[f"x{cm}"] = evalp.summarize(p2, None, h=H).get("sharpe")
    return {"tag": tag, "pnl": pnl, "detail": det, "st": st, "bench": bench, "diag": diag,
            "costs": costs}


def main() -> int:
    pr = load_preds()
    print(f"preds: {len(pr)} rows, seeds {sorted(pr['seed'].unique())}, folds {sorted(pr['fold'].unique())}", flush=True)
    ens = E.ensemble_frame(pr)
    d = ens.drop_duplicates(["ts", "code"], keep="last").sort_values(["ts", "code"]).reset_index(drop=True)

    _ts_all = pd.concat([pd.read_parquet(PD / f"{c}.parquet", columns=["ts"]) for c in CODES_V3],
                        ignore_index=True)["ts"]
    dates = evalp.weekday_dates(_ts_all)
    reb = evalp.rebalance_dates(dates, H)[:-1]
    pret = evalp.period_returns(PD, CODES_V3, reb)
    spreads = pd.read_csv(ROOT / "data" / "spreads_v3.csv").set_index("code")["spread_bps_med"].astype(float)

    sc = d[d["ts"].isin(set(reb))].copy()
    sc = sc[np.isfinite(sc["score"]) & np.isfinite(sc["scale"]) & (sc["scale"] > 0)]
    sc = sc[["ts", "code", "score", "scale"]].reset_index(drop=True)

    out: dict = {"meta": {"date": "2026-12-24", "preds": str(PRED), "h": H, "q": Q,
                          "n_pred_rows": int(len(pr)), "n_score_rows": int(len(sc)),
                          "n_score_dates": int(sc["ts"].nunique()),
                          "ensemble": "mean of per-date percentile ranks of seeds 0/1/2",
                          "holdout": "none sealed: all 5 OOS folds (2017-2026) were evaluated"},
                 "sections": {}}

    base = harness(sc, pret, spreads, q=Q, n_trials=45, tag="ensemble_q015")
    pnl, det, st = base["pnl"], base["detail"], base["st"]
    print(f"ens SR {st['sharpe']:.3f} t {st['t_hac']:.2f} a_t {base['diag'].get('t_alpha'):.2f} n {st['n_periods']}", flush=True)

    # ---------------- DSR at true N
    dsr = {"dsr_counted_report_N22": st.get("dsr_counted"),
           "dsr_N45": float(deflated_sharpe_ratio(pnl.to_numpy(), 45)),
           "dsr_N248": float(deflated_sharpe_ratio(pnl.to_numpy(), 248)),
           "dsr15": st.get("dsr15"), "dsr30": st.get("dsr30"), "dsr50": st.get("dsr50")}
    out["sections"]["dsr"] = dsr
    print("DSR", dsr, flush=True)

    # ---------------- attribution
    det = det.copy()
    det["cls"] = det["code"].map(CLASS_OF_V3)
    per_code = (det.groupby("code")[["gross", "cost", "net"]].sum()
                .sort_values("net", ascending=False))
    per_code["cls"] = [CLASS_OF_V3.get(c, "") for c in per_code.index]
    per_code["share_net"] = per_code["net"] / per_code["net"].sum() if per_code["net"].sum() != 0 else np.nan
    per_class = det.groupby("cls")[["gross", "cost", "net"]].sum()
    per_class["share_net"] = per_class["net"] / per_class["net"].sum()
    out["sections"]["attribution"] = {
        "per_code": {c: {k: float(v) for k, v in r.items() if k != "cls"} for c, r in per_code.iterrows()},
        "per_class": {c: {k: float(v) for k, v in r.items()} for c, r in per_class.iterrows()},
        "top5": {c: float(per_code.loc[c, "net"]) for c in per_code.index[:5]},
        "bottom5": {c: float(per_code.loc[c, "net"]) for c in per_code.index[-5:]},
    }
    print("per class net:", {c: round(float(per_class.loc[c, 'net']), 4) for c in per_class.index}, flush=True)

    # ---------------- exclude 3 most expensive
    sc_no3 = sc[~sc["code"].isin(EXPENSIVE3)].reset_index(drop=True)
    no3 = harness(sc_no3, pret, spreads, q=Q, n_trials=45, tag="no_expensive3")
    out["sections"]["no_expensive3"] = {
        "codes": EXPENSIVE3, "n_periods": no3["st"].get("n_periods"),
        "sharpe": no3["st"].get("sharpe"), "t_hac": no3["st"].get("t_hac"),
        "t_alpha": no3["diag"].get("t_alpha"), "beta": no3["diag"].get("beta"),
        "ic": evalp.ic_daily(d[~d["code"].isin(EXPENSIVE3)], score_col="score", ret_col="r_h20", lag=H - 1),
        "turnover": no3["st"].get("turnover"), "costs": no3["costs"],
        "dsr45": float(deflated_sharpe_ratio(no3["pnl"].to_numpy(), 45)),
    }
    print("no-expensive3 SR", out["sections"]["no_expensive3"]["sharpe"], flush=True)

    # ---------------- volatility regime terciles
    pv = pd.concat([pd.read_parquet(PD / f"{c}.parquet", columns=["ts", "cs_mkt_vol_20"]) for c in CODES_V3],
                   ignore_index=True)
    pv["ts"] = pd.to_datetime(pv["ts"], utc=True)
    vmap = pv.drop_duplicates("ts").set_index("ts")["cs_mkt_vol_20"].astype(float)
    vol_p = vmap.reindex(pnl.index)
    terc = vol_p.quantile([1 / 3, 2 / 3]).to_numpy()
    ppy = 252.0 / H
    reg = {}
    for lab, mask in (("low", vol_p <= terc[0]), ("mid", (vol_p > terc[0]) & (vol_p <= terc[1])),
                      ("high", vol_p > terc[1])):
        x = pnl[mask.to_numpy()]
        reg[lab] = {"n": int(mask.sum()), "sharpe": float(x.mean() / x.std(ddof=1) * np.sqrt(ppy)) if len(x) > 2 else None,
                    "ann_ret": float(x.mean() * ppy), "vol": float(x.std(ddof=1) * np.sqrt(ppy)) if len(x) > 1 else None}
    out["sections"]["vol_regime_terciles"] = {"thresholds": [float(t) for t in terc], "buckets": reg}
    print("vol terciles", reg, flush=True)

    # ---------------- factor exposures
    factors = {}
    # EW benchmark already computed
    b = base["bench"]
    factors["ew_long"] = b.reindex(pnl.index).astype(float)
    # cross-sectional factor scores (same construction as scripts/baselines_v3.py)
    cols = ["ts", "code", "ret_5", "rv_20", "sma_ratio_20_60", "close"]
    df = pd.concat([pd.read_parquet(PD / f"{c}.parquet", columns=cols) for c in CODES_V3], ignore_index=True)
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    df = df.sort_values(["code", "ts"]).reset_index(drop=True)
    logc = np.log(df["close"].to_numpy("float64"))
    df["logc"] = logc
    g = df.groupby("code")["logc"]
    df["mom_12_1"] = g.shift(20) - g.shift(272)
    df["meanrev_5"] = -df["ret_5"]
    df["trend_20_60"] = df["sma_ratio_20_60"]
    df["lowvol"] = -df["rv_20"]
    sub = df[df["ts"].isin(set(reb))].copy()
    for name in ("mom_12_1", "meanrev_5", "trend_20_60", "lowvol"):
        s = sub[["ts", "code", name, "rv_20"]].rename(columns={name: "score"}).dropna()
        s["scale"] = s["rv_20"].astype(float) * np.sqrt(H)
        s = s[np.isfinite(s["score"]) & np.isfinite(s["scale"])]
        pf, _ = evalp.run_cs_portfolio(s, pret, q=Q, weight_mode="invvol", spreads=spreads,
                                       cost_mult=1.0, min_names=10, scale_col="scale")
        factors[name] = pf.reindex(pnl.index).astype(float)
    # S&P and USD leg period returns
    for name, codes in (("sp500", ["USA500.IDX-USD"]),
                        ("usd_leg", ["USD-JPY", "USD-CAD", "USD-CHF"]),
                        ("gold", ["XAU-USD"])):
        p = pret[pret["code"].isin(codes)].groupby("ts")["ret_simple"].mean().reindex(pnl.index).astype(float)
        factors[name] = p
    fe = {}
    for name, f in factors.items():
        m = pd.concat([pnl.rename("y"), f.rename("x")], axis=1).dropna()
        if len(m) < 10 or m["x"].std() == 0:
            continue
        r = evalp.hac_ols(m["y"].to_numpy(), m["x"].to_numpy(), lag=H - 1)
        fe[name] = {"corr": float(m["y"].corr(m["x"])), "beta": float(r.get("beta", np.nan)),
                    "t_beta": float(r.get("t_beta", np.nan)), "r2": float(r.get("r2", np.nan)),
                    "n": int(len(m))}
    out["sections"]["factor_exposures"] = fe
    print("factors", {k: round(v["corr"], 3) for k, v in fe.items()}, flush=True)

    # ---------------- win rate / profit factor / costs bps
    wr = float((pnl > 0).mean())
    pf = float(pnl[pnl > 0].sum() / abs(pnl[pnl < 0].sum())) if (pnl < 0).any() else None
    cost_per_period = det.groupby("ts")["cost"].sum()
    turn_per_period = det.groupby("ts")["turn"].sum()
    gross_per_period = det.groupby("ts")["w"].apply(lambda s: float(s.abs().sum()))
    out["sections"]["trading_stats"] = {
        "win_rate_periods": wr, "profit_factor": pf,
        "n_periods": int(len(pnl)),
        "mean_cost_bps_per_period": float(cost_per_period.mean() * 1e4),
        "mean_turnover_per_period": float(turn_per_period.mean()),
        "mean_gross_exposure": float(gross_per_period.mean()),
        "max_cost_bps_period": float(cost_per_period.max() * 1e4),
    }
    print("trading stats", out["sections"]["trading_stats"], flush=True)

    # ---------------- q sensitivity
    qs = {}
    for q in (0.10, 0.15, 0.20, 0.25):
        r = harness(sc, pret, spreads, q=q, n_trials=45, tag=f"q{q:.2f}")
        qs[f"{q:.2f}"] = {"sharpe": r["st"].get("sharpe"), "t_hac": r["st"].get("t_hac"),
                          "t_alpha": r["diag"].get("t_alpha"), "turnover": r["st"].get("turnover"),
                          "dsr45": float(deflated_sharpe_ratio(r["pnl"].to_numpy(), 45)),
                          "n_periods": r["st"].get("n_periods")}
    out["sections"]["q_sensitivity"] = qs
    print("q sensitivity", {k: round(v["sharpe"], 3) for k, v in qs.items()}, flush=True)

    # ---------------- swap / commission scenarios
    days_per_year = 252.0
    hold_frac = H / days_per_year
    base_sharpe = float(st["sharpe"])
    swap = {}
    for rate in (0.0, 0.01, 0.02, 0.03, 0.05):
        adj = pnl - rate * hold_frac * gross_per_period.reindex(pnl.index).fillna(1.0)
        swap[f"{int(rate * 100)}pct"] = {"sharpe": float(adj.mean() / adj.std(ddof=1) * np.sqrt(ppy)),
                                         "ann_ret": float(adj.mean() * ppy)}
    # class grid scenarios (annual rates)
    gcls = det.groupby(["ts", "cls"])["w"].apply(lambda s: float(s.abs().sum())).unstack(fill_value=0.0)
    grid = {"S1": {"fx": 0.005, "index": 0.02, "metal": 0.03},
            "S2": {"fx": 0.01, "index": 0.03, "metal": 0.04},
            "S3": {"fx": 0.02, "index": 0.04, "metal": 0.06}}
    swap_cls = {}
    for name, rates in grid.items():
        adj = pnl.copy()
        for c, rr in rates.items():
            if c in gcls.columns:
                adj = adj - rr * hold_frac * gcls[c].reindex(pnl.index).fillna(0.0)
        swap_cls[name] = {"rates_pct_ann": {k: v * 100 for k, v in rates.items()},
                          "sharpe": float(adj.mean() / adj.std(ddof=1) * np.sqrt(ppy)),
                          "ann_ret": float(adj.mean() * ppy)}
    comm = {}
    for cb in (0.0, 0.5, 1.0, 2.0):
        adj = pnl - turn_per_period.reindex(pnl.index).fillna(0.0) * cb * 1e-4
        comm[f"{cb}bps"] = {"sharpe": float(adj.mean() / adj.std(ddof=1) * np.sqrt(ppy)),
                            "ann_ret": float(adj.mean() * ppy)}
    # combo: S2 swap + 1bp commission
    adj = pnl.copy()
    for c, rr in grid["S2"].items():
        if c in gcls.columns:
            adj = adj - rr * hold_frac * gcls[c].reindex(pnl.index).fillna(0.0)
    adj = adj - turn_per_period.reindex(pnl.index).fillna(0.0) * 1.0 * 1e-4
    combo = {"sharpe": float(adj.mean() / adj.std(ddof=1) * np.sqrt(ppy)), "ann_ret": float(adj.mean() * ppy)}
    out["sections"]["swap_commission"] = {"base_sharpe": base_sharpe, "hold_frac": hold_frac,
                                           "swap_uniform": swap, "swap_by_class": swap_cls,
                                           "commission": comm, "combo_S2_plus_1bp": combo}
    print("swap", swap, swap_cls, comm, combo, flush=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(E.clean(out), indent=1, allow_nan=False), encoding="utf-8")
    print("wrote", OUT, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
