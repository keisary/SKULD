"""CHANTIER 3 — évaluation avec les coûts réels Exness (dès que data/exness_costs_template.csv est rempli).

Usage :
  python scripts/eval_with_exness_costs.py [--costs data/exness_costs_template.csv]
                                           [--out reports/exness_costs_eval.json]

Lit le CSV (code, cls, priority, spread_bps_standard, spread_bps_raw, commission_bps_rt,
swap_long_bps_day, swap_short_bps_day, triple_swap_day, source_date ; valeur NON_MESURE = non remplie).
Si le CSV est vide (tout NON_MESURE), le script le signale et ne calcule rien.

Formules :
  - spread effectif par côté (bps) : mode "standard" -> 0.5 * spread_bps_standard ;
                                     mode "raw"      -> 0.5 * spread_bps_raw + 0.5 * commission_bps_rt ;
  - coût spread_i = turn_i * eff_i * 1e-4               (turn = |w_t - w_{t-1}|)
  - swap_i = |w_i| * rate_i * jours_i * 1e-4            (rate = swap_long si w>0 sinon swap_short ; bps/jour)
  - jours_i = somme sur les jours calendaires d de (ts, next_ts] de (3 si d.weekday()==triple_swap_day sinon 1).
  - net = somme(gross) - somme(coût spread) - somme(swap)
Le résultat est comparé au backtest proxy (spread Dukascopy + grilles S1/S2/S3).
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

NUM_COLS = ["spread_bps_standard", "spread_bps_raw", "commission_bps_rt",
            "swap_long_bps_day", "swap_short_bps_day", "triple_swap_day"]
S_GRID = {"S1": {"fx": 0.005, "index": 0.02, "metal": 0.03},
          "S2": {"fx": 0.01, "index": 0.03, "metal": 0.04},
          "S3": {"fx": 0.02, "index": 0.04, "metal": 0.06}}


def load_exness_costs(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "code" not in df.columns:
        raise KeyError("costs CSV must have a 'code' column")
    for c in NUM_COLS:
        if c not in df.columns:
            df[c] = np.nan
        df[c] = pd.to_numeric(df[c].replace("NON_MESURE", np.nan), errors="coerce")
    if "cls" not in df.columns:
        df["cls"] = ""
    return df.set_index("code")


def swap_days(start, end, triple_day) -> float:
    """Swap charge units for a holding starting at `start` (rollover nights) up to `end`."""
    ts = pd.Timestamp(start)
    te = pd.Timestamp(end)
    if pd.isna(ts) or pd.isna(te) or te <= ts:
        return 0.0
    days = pd.date_range(ts + pd.Timedelta(days=1), te, freq="D")
    if len(days) == 0:
        return 0.0
    if triple_day is None or pd.isna(triple_day):
        return float(len(days))
    fac = np.where(days.weekday == int(triple_day), 3.0, 1.0)
    return float(fac.sum())


def apply_exness_costs(detail: pd.DataFrame, pret: pd.DataFrame, costs: pd.DataFrame,
                       mode: str = "standard") -> pd.DataFrame:
    """Retourne un DataFrame [ts, code, w, gross, cost_spread, cost_swap, net] par (ts, code)."""
    d = detail.merge(pret[["code", "ts", "next_ts"]], on=["code", "ts"], how="left")
    c = costs.reindex(d["code"].unique())
    if mode == "standard":
        eff = 0.5 * c["spread_bps_standard"]
    elif mode == "raw":
        eff = 0.5 * c["spread_bps_raw"] + 0.5 * c["commission_bps_rt"]
    else:
        raise ValueError(f"unknown mode {mode}")
    eff = eff.reindex(d["code"]).to_numpy("float64")
    d["eff_bps"] = eff
    d["cost_spread"] = d["turn"].to_numpy("float64") * np.nan_to_num(eff, nan=0.0) * 1e-4

    sl = c["swap_long_bps_day"].reindex(d["code"]).to_numpy("float64")
    ss = c["swap_short_bps_day"].reindex(d["code"]).to_numpy("float64")
    td = c["triple_swap_day"].reindex(d["code"]).to_numpy("float64")
    w = d["w"].to_numpy("float64")
    rate = np.where(w > 0, sl, ss)
    nd = np.array([swap_days(a, b, t) for a, b, t in zip(d["ts"].to_numpy(), d["next_ts"].to_numpy(), td)],
                  dtype="float64")
    d["cost_swap"] = np.abs(w) * np.nan_to_num(rate, nan=0.0) * nd * 1e-4
    d["net"] = d["gross"].to_numpy("float64") - d["cost_spread"].to_numpy("float64") - d["cost_swap"].to_numpy("float64")
    return d[["ts", "code", "w", "gross", "turn", "cost_spread", "cost_swap", "net"]]


def sharpe_from_pnl(pnl: pd.Series, h: int = 20) -> dict:
    pnl = pd.Series(pnl).dropna().sort_index()
    if len(pnl) < 3 or pnl.std(ddof=1) == 0:
        return {"sharpe": None}
    ppy = 252.0 / h
    return {"sharpe": float(pnl.mean() / pnl.std(ddof=1) * np.sqrt(ppy)),
            "ann_ret": float((1 + pnl).prod() ** (ppy / len(pnl)) - 1),
            "ann_vol": float(pnl.std(ddof=1) * np.sqrt(ppy)),
            "n_periods": int(len(pnl))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--costs", default=str(ROOT / "data" / "exness_costs_template.csv"))
    ap.add_argument("--out", default=str(ROOT / "reports" / "exness_costs_eval.json"))
    ap.add_argument("--h", type=int, default=20)
    ap.add_argument("--q", type=float, default=0.15)
    args = ap.parse_args()

    costs = load_exness_costs(args.costs)
    filled = costs[NUM_COLS].notna().any(axis=1)
    print(f"costs: {len(costs)} rows, {int(filled.sum())} avec au moins une valeur remplie", flush=True)
    if not bool(filled.any()):
        print("CSV vide (tout NON_MESURE) — rien à calculer : remplir depuis MT5 Exness d'abord.", flush=True)
        return 0

    # D70 ::20 (mêmes prédictions OOF que ch0_diag)
    import ch0_diag as C0
    from skuld import evalp
    from skuld.splits_v3 import FOLD_BOUNDS_V3
    from skuld.universe_v3 import CODES_V3
    evalp.FOLD_BOUNDS = FOLD_BOUNDS_V3
    m = C0.load_scores()
    dates, spreads, _df = C0.load_aux()
    reb = evalp.rebalance_dates(dates, args.h)[:-1]
    pret = evalp.period_returns(C0.PD, CODES_V3, reb)
    sc = m[m["ts"].isin(set(reb))][["ts", "code", "D70", "scale"]].rename(columns={"D70": "score"})
    sc = sc[np.isfinite(sc["score"]) & np.isfinite(sc["scale"]) & (sc["scale"] > 0)]
    w = evalp.build_weights(sc, q=args.q, weight_mode="invvol", min_names=10, scale_col="scale")
    pnl0, det = evalp._pnl_from_weights(w, pret, spreads, cost_mult=1.0)

    out = {"costs_csv": args.costs, "filled_rows": int(filled.sum()),
           "proxy": sharpe_from_pnl(pnl0), "exness": {}}
    for mode in ("standard", "raw"):
        try:
            e = apply_exness_costs(det, pret, costs, mode=mode)
            pnl = e.groupby("ts")["net"].sum()
            out["exness"][mode] = {**sharpe_from_pnl(pnl),
                                   "cost_spread_bps_per_period": float(e.groupby("ts")["cost_spread"].sum().mean() * 1e4),
                                   "cost_swap_bps_per_period": float(e.groupby("ts")["cost_swap"].sum().mean() * 1e4)}
        except Exception as ex:  # noqa: BLE001
            out["exness"][mode] = {"error": str(ex)}
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
