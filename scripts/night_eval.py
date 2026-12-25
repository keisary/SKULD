"""SKULD v3 — NUIT 2 : évaluation obligatoire (SR net, SR swap S1/S2, α t, β, IC/IC reb, folds, turnover, DSR@N, par classe).

Usage:
  python scripts/night_eval.py --preds-dir out/night2_A1_5s --tag A1 --n-trials 54 --out reports/night2_A1_eval.json
"""
from __future__ import annotations

import argparse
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
from skuld.splits_v3 import FOLD_BOUNDS_V3  # noqa: E402
from skuld.universe_v3 import CLASS_OF_V3, CODES_V3  # noqa: E402

evalp.FOLD_BOUNDS = FOLD_BOUNDS_V3

PD = ROOT / "data" / "panel_v3" / "1d"
H = 20
Q = 0.15
S1 = {"fx": 0.005, "index": 0.02, "metal": 0.03}
S2 = {"fx": 0.01, "index": 0.03, "metal": 0.04}


def load_preds(pred_dir: Path) -> pd.DataFrame:
    fs = sorted(pred_dir.glob("*.parquet"))
    if not fs:
        raise FileNotFoundError(pred_dir)
    pr = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    pr["ts"] = pd.to_datetime(pr["ts"], utc=True)
    return pr


def evaluate(preds: pd.DataFrame, tag: str, n_trials: int) -> dict:
    seeds = sorted(preds["seed"].unique())
    if len(seeds) > 1:
        ens = E.ensemble_frame(preds)
        ens["cls"] = ens["code"].map(CLASS_OF_V3)
    else:
        ens = preds.copy()
        if "cls" not in ens.columns:
            ens["cls"] = ens["code"].map(CLASS_OF_V3)
    d = ens.drop_duplicates(["ts", "code"], keep="last").sort_values(["ts", "code"]).reset_index(drop=True)

    ts_all = pd.concat([pd.read_parquet(PD / f"{c}.parquet", columns=["ts"]) for c in CODES_V3],
                       ignore_index=True)["ts"]
    dates = evalp.weekday_dates(ts_all)
    reb = evalp.rebalance_dates(dates, H)[:-1]
    pret = evalp.period_returns(PD, CODES_V3, reb)
    spreads = pd.read_csv(ROOT / "data" / "spreads_v3.csv").set_index("code")["spread_bps_med"].astype(float)

    sc = d[d["ts"].isin(set(reb))].copy()
    sc = sc[np.isfinite(sc["score"]) & np.isfinite(sc["scale"]) & (sc["scale"] > 0)]
    sc = sc[["ts", "code", "score", "scale"]].reset_index(drop=True)

    pnl, det = evalp.run_cs_portfolio(sc, pret, q=Q, weight_mode="invvol", spreads=spreads,
                                      cost_mult=1.0, min_names=10, scale_col="scale")
    st = evalp.summarize(pnl, det, h=H, n_trials=n_trials)
    bench, _ = evalp.ew_benchmark(sc[["ts", "code"]], pret, spreads=spreads, cost_mult=1.0)
    diag = evalp.regression_diagnostics(pnl, bench, h=H)

    ic = evalp.ic_daily(d, score_col="score", ret_col="r_h20", lag=H - 1)
    ic_reb = evalp.ic_daily(d[d["ts"].isin(set(reb))], score_col="score", ret_col="r_h20", lag=H - 1)

    # swap grids
    det = det.copy()
    det["cls"] = det["code"].map(CLASS_OF_V3)
    gcls = det.groupby(["ts", "cls"])["w"].apply(lambda s: float(s.abs().sum())).unstack(fill_value=0.0)
    ppy = 252.0 / H
    swap = {}
    for name, grid in (("S1", S1), ("S2", S2)):
        adj = pnl.copy()
        for c, rr in grid.items():
            if c in gcls.columns:
                adj = adj - rr * (H / 252.0) * gcls[c].reindex(pnl.index).fillna(0.0)
        swap[name] = float(adj.mean() / adj.std(ddof=1) * np.sqrt(ppy))
        swap[name + "_ann_ret"] = float(adj.mean() * ppy)

    per_class = det.groupby("cls")[["gross", "cost", "net"]].sum()
    cls_net = {c: float(per_class.loc[c, "net"]) for c in per_class.index}

    rec = {"tag": tag, "n_trials": n_trials, "n_periods": st.get("n_periods"),
           "sharpe": st.get("sharpe"), "t_hac": st.get("t_hac"), "t_alpha": diag.get("t_alpha"),
           "beta": diag.get("beta"), "t_beta": diag.get("t_beta"),
           "hedged_rolling_sharpe": (diag.get("hedged_rolling") or {}).get("sharpe"),
           "ic": ic, "ic_reb": ic_reb, "fold_sharpe": st.get("fold_sharpe"),
           "turnover": st.get("turnover"), "maxdd": st.get("maxdd"), "ann_ret": st.get("ann_ret"),
           "ann_vol": st.get("ann_vol"), "dsr_counted": st.get("dsr_counted"),
           "swap": swap, "class_net": cls_net, "n_seeds": int(len(seeds))}
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds-dir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--n-trials", type=int, default=54)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    pr = load_preds(Path(args.preds_dir))
    rec = evaluate(pr, args.tag, args.n_trials)
    print(json.dumps({k: rec[k] for k in ("sharpe", "t_hac", "t_alpha", "beta", "dsr_counted")}, indent=0), flush=True)
    print("swap", rec["swap"], "class_net", rec["class_net"], flush=True)
    outp = Path(args.out) if args.out else ROOT / "reports" / f"night2_{args.tag}_eval.json"
    outp.write_text(json.dumps(E.clean(rec), indent=1, allow_nan=False), encoding="utf-8")
    print("wrote", outp, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
