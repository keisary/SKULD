"""CHANTIER 3 / XL — évaluation avec les coûts Exness (Standard / Raw Spread) en portefeuille TRANCHÉ 1/20.

Lit data/exness_costs_dec2026.csv (valeurs en bps ; NON_MESURE = non mesuré).
Trois portefeuilles : A1 pur (score T), D70 (0.7 T + 0.3 S), D70 beta_neutral.
Trois modèles de coûts : proxy (spread Dukascopy médian, sans commission), exness_standard, exness_raw.
Deux scénarios de swap : swapfree (0 partout), stress (mesuré si dispo, sinon −3 %/an sur chaque jambe NON_MESURE).

Rappels de conversion (documentés dans le rapport) :
  bps = unités_de_prix / prix × 1e4 ;  bps($) = $ / notionnel_lot × 1e4 ;
  notionnel_lot = cs × prix (indices cs=1), 100 oz × prix (XAU), 100k × prix (FX, en devise cotée).
"""
from __future__ import annotations

import argparse
import json
import math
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
STRESS_BPS_DAY = 3.0 / 365.0 * 100.0   # −3 %/an en bps par jour calendaire = 0.8219


# --------------------------------------------------------------------------- loading
def load_exness_costs(path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str)
    for c in NUM_COLS + ["priority"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c].replace("NON_MESURE", np.nan), errors="coerce")
    if "cls" not in df.columns:
        df["cls"] = ""
    df["code"] = df["code"].astype(str)
    return df.set_index("code")


# --------------------------------------------------------------------------- (legacy ::20 helpers, kept for history)
def swap_days(start, end, triple_day) -> float:
    ts = pd.Timestamp(start); te = pd.Timestamp(end)
    if pd.isna(ts) or pd.isna(te) or te <= ts:
        return 0.0
    days = pd.date_range(ts + pd.Timedelta(days=1), te, freq="D")
    if len(days) == 0:
        return 0.0
    if triple_day is None or pd.isna(triple_day):
        return float(len(days))
    return float(np.where(days.weekday == int(triple_day), 3.0, 1.0).sum())


def apply_exness_costs(detail: pd.DataFrame, pret: pd.DataFrame, costs: pd.DataFrame,
                       mode: str = "standard") -> pd.DataFrame:
    """(legacy ::20) détail (ts, code, w, turn, gross) → coût spread + swap signés."""
    d = detail.merge(pret[["code", "ts", "next_ts"]], on=["code", "ts"], how="left")
    c = costs.reindex(d["code"].unique())
    if mode == "standard":
        eff = 0.5 * c["spread_bps_standard"]
    elif mode == "raw":
        eff = 0.5 * c["spread_bps_raw"] + 0.5 * c["commission_bps_rt"]
    else:
        raise ValueError(mode)
    eff = eff.reindex(d["code"]).to_numpy("float64")
    d["cost_spread"] = d["turn"].to_numpy("float64") * np.nan_to_num(eff, nan=0.0) * 1e-4
    sl = c["swap_long_bps_day"].reindex(d["code"]).to_numpy("float64")
    ss = c["swap_short_bps_day"].reindex(d["code"]).to_numpy("float64")
    td = c["triple_swap_day"].reindex(d["code"]).to_numpy("float64")
    w = d["w"].to_numpy("float64")
    rate = np.where(w > 0, sl, ss)
    nd = np.array([swap_days(a, b, t) for a, b, t in zip(d["ts"].to_numpy(), d["next_ts"].to_numpy(), td)], dtype="float64")
    # convention signée : dans le CSV, négatif = le trader paie ; cost_swap = coût positif
    d["cost_swap"] = -(np.abs(w) * np.nan_to_num(rate, nan=0.0) * nd * 1e-4)
    d["net"] = d["gross"].to_numpy("float64") - d["cost_spread"].to_numpy("float64") - d["cost_swap"].to_numpy("float64")
    return d[["ts", "code", "w", "gross", "turn", "cost_spread", "cost_swap", "net"]]


def sharpe_from_pnl(pnl: pd.Series, h: int = 20) -> dict:
    pnl = pd.Series(pnl).dropna().sort_index()
    if len(pnl) < 3 or pnl.std(ddof=1) == 0:
        return {"sharpe": None}
    ppy = 252.0 / h
    return {"sharpe": float(pnl.mean() / pnl.std(ddof=1) * np.sqrt(ppy)),
            "ann_ret": float((1 + pnl).prod() ** (ppy / len(pnl)) - 1),
            "ann_vol": float(pnl.std(ddof=1) * np.sqrt(ppy)), "n_periods": int(len(pnl))}


# --------------------------------------------------------------------------- tranched 1/20
def build_tranched_weights(m: pd.DataFrame, score_col: str, q: float = 0.15, variant: str = "base",
                           n_tranche: int = 20) -> pd.DataFrame:
    """Poids quotidiens du portefeuille tranché 1/20 (moyenne glissante 20 des poids frais)."""
    import ch0_diag as C0
    df = m.copy()
    df["score"] = df[score_col].astype("float64")
    w = None
    if variant == "base":
        w = C0.build_fresh_weights_all_dates(df, "score", q, "base", 0.0, None)
    elif variant == "beta_neutral":
        w = C0.build_fresh_weights_all_dates(df, "score", q, "beta_neutral", 0.0, None)
    else:
        raise ValueError(variant)
    all_dates = pd.DatetimeIndex(sorted(df["ts"].unique()))
    W = w.pivot_table(index="ts", columns="code", values="w", aggfunc="sum").reindex(all_dates).fillna(0.0)
    Wt = W.rolling(n_tranche, min_periods=n_tranche).mean()
    return Wt


def _eff_spread_bps(codes: pd.Index, costs: pd.DataFrame, proxy: pd.Series, mode: str) -> tuple[np.ndarray, np.ndarray]:
    """(eff_bps_par_côté, comm_bps_par_côté) pour chaque code, avec les replis documentés."""
    std = costs["spread_bps_standard"].reindex(codes).astype(float)
    raw = costs["spread_bps_raw"].reindex(codes).astype(float)
    comm = costs["commission_bps_rt"].reindex(codes).astype(float)
    px = proxy.reindex(codes).astype(float).fillna(float(proxy.median())).to_numpy("float64")
    std_v = std.to_numpy("float64"); raw_v = raw.to_numpy("float64"); comm_v = comm.to_numpy("float64")
    if mode == "proxy":
        return 0.5 * px, np.zeros(len(codes))
    if mode == "exness_standard":
        # standard manquant -> all-in raw (spread raw + commission rt) si dispo, sinon proxy
        fill = np.where(np.isfinite(raw_v) & np.isfinite(comm_v), raw_v + comm_v, px)
        sp = np.where(np.isfinite(std_v), std_v, fill)
        return 0.5 * sp, np.zeros(len(codes))
    if mode == "exness_raw":
        # raw manquant -> spread std si dispo, sinon proxy ; commission manquante -> 0
        fallback = np.where(np.isfinite(std_v), std_v, px)
        sp = np.where(np.isfinite(raw_v), raw_v, fallback)
        c = np.where(np.isfinite(comm_v), comm_v, 0.0)
        return 0.5 * sp + 0.5 * c, 0.5 * c
    raise ValueError(mode)


def _swap_cost_daily(Wv: pd.DataFrame, dates: pd.DatetimeIndex, costs: pd.DataFrame,
                     scenario: str) -> pd.Series:
    """Coût swap quotidien (série, signée : négatif = on paie) pour le livre tranché."""
    if scenario == "swapfree":
        return pd.Series(0.0, index=dates)
    codes = Wv.columns
    sl = costs["swap_long_bps_day"].reindex(codes).astype(float).to_numpy("float64")
    ss = costs["swap_short_bps_day"].reindex(codes).astype(float).to_numpy("float64")
    td = costs["triple_swap_day"].reindex(codes).astype(float).to_numpy("float64")
    if scenario == "stress":
        sl = np.where(np.isfinite(sl), sl, -STRESS_BPS_DAY)
        ss = np.where(np.isfinite(ss), ss, -STRESS_BPS_DAY)
    else:
        raise ValueError(scenario)
    td = np.where(np.isfinite(td), td, 2.0)   # défaut : mercredi (convention FX/métaux)
    W = Wv.to_numpy("float64")
    absW = np.abs(W)
    long = (W > 0).astype(float) * absW
    short = (W < 0).astype(float) * absW
    wd = dates.day_of_week.to_numpy()
    fac = np.where(wd[:, None] == td[None, :], 3.0, 1.0)
    flow = ((long * sl[None, :] + short * ss[None, :]) * fac).sum(axis=1) * 1e-4
    # convention signée : négatif = le trader paie -> coût positif = -flow
    return pd.Series(-flow, index=dates)


def eval_tranched(Wt: pd.DataFrame, ret_next: pd.DataFrame, costs: pd.DataFrame, proxy: pd.Series,
                  mode: str, scenario: str) -> dict:
    valid = Wt.dropna(how="all").index
    ret_next = ret_next.reindex(valid)
    keep = ~ret_next.isna().all(axis=1)
    valid = valid[keep.to_numpy()]
    Wv = Wt.reindex(valid).fillna(0.0)
    rn = ret_next.loc[valid].fillna(0.0)
    gross = (Wv * rn).sum(axis=1)
    dW = (Wv - Wt.shift(1).reindex(valid).fillna(0.0)).abs()
    eff, _c = _eff_spread_bps(Wv.columns, costs, proxy, mode)
    cost_spread = (dW.to_numpy("float64") * eff[None, :]).sum(axis=1) * 1e-4
    cost_swap = _swap_cost_daily(Wv, valid, costs, scenario).to_numpy("float64")   # positif = coût
    net = gross.to_numpy("float64") - cost_spread - cost_swap
    net = pd.Series(net, index=valid)
    mu, sd = float(net.mean()), float(net.std(ddof=1))
    eq = (1 + net).cumprod()
    mdd = float((eq / eq.cummax() - 1).min())
    ann_ret = float((1 + net).prod() ** (252.0 / len(net)) - 1)
    ann_vol = float(sd * math.sqrt(252))
    return {"sharpe": mu / sd * math.sqrt(252) if sd > 0 else None, "ann_ret": ann_ret, "ann_vol": ann_vol,
            "maxdd": mdd, "calmar": (ann_ret / abs(mdd)) if mdd < 0 else None,
            "turnover_daily": float(dW.sum(axis=1).mean()),
            "cost_spread_bps_day": float(np.mean(cost_spread) * 1e4),
            "cost_swap_bps_day": float(np.mean(cost_swap) * 1e4),
            "n_days": int(len(net)), "start": str(valid.min().date()), "end": str(valid.max().date())}


def run_tranched_all(costs_path: str, out_path: str, q: float = 0.15) -> int:
    import ch0_diag as C0
    import ch_eval as CE

    costs = load_exness_costs(costs_path)
    dates, spreads, df = C0.load_aux()
    m = C0.load_scores()   # ts, code, T, S, D70, r_h20, scale
    m = m.merge(df[["ts", "code", "beta_60"]].rename(columns={"beta_60": "beta"}), on=["ts", "code"], how="left")
    m["cls"] = m["code"].map(C0.CLASS_OF_V3)

    all_dates = pd.DatetimeIndex(sorted(m["ts"].unique()))
    d = df.pivot_table(index="ts", columns="code", values="close").reindex(all_dates)
    ret_next = d.pct_change(fill_method=None).shift(-1)

    ports = {"A1": ("T", "base"), "D70": ("D70", "base"), "D70_beta_neutral": ("D70", "beta_neutral")}
    out = {"costs_csv": costs_path, "q": q, "portfolios": {}}
    for pname, (col, variant) in ports.items():
        Wt = build_tranched_weights(m, col, q=q, variant=variant)
        recs = {}
        for mode in ("proxy", "exness_standard", "exness_raw"):
            for scen in ("swapfree", "stress"):
                recs[f"{mode}|{scen}"] = eval_tranched(Wt, ret_next, costs, spreads, mode, scen)
        out["portfolios"][pname] = recs
        for k, v in recs.items():
            print(f"{pname:18s} {k:26s} SR {v['sharpe']:.3f} ann {v['ann_ret']*100:5.2f}% vol {v['ann_vol']*100:5.2f}% "
                  f"mdd {v['maxdd']*100:6.2f}% spread {v['cost_spread_bps_day']:.3f} swap {v['cost_swap_bps_day']:.3f} bps/j",
                  flush=True)
    Path(out_path).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote", out_path, flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--costs", default=str(ROOT / "data" / "exness_costs_dec2026.csv"))
    ap.add_argument("--out", default=str(ROOT / "reports" / "exness_tranched_eval.json"))
    ap.add_argument("--q", type=float, default=0.15)
    ap.add_argument("--legacy20", action="store_true", help="ancien mode ::20 (historique)")
    args = ap.parse_args()

    costs = load_exness_costs(args.costs)
    filled = costs[["spread_bps_standard", "spread_bps_raw", "commission_bps_rt", "swap_long_bps_day",
                    "swap_short_bps_day"]].notna().any(axis=1)
    print(f"costs: {len(costs)} rows, {int(filled.sum())} avec au moins une valeur remplie", flush=True)

    if args.legacy20:
        if not bool(filled.any()):
            print("CSV vide — rien à calculer", flush=True); return 0
        import ch0_diag as C0
        from skuld import evalp
        from skuld.splits_v3 import FOLD_BOUNDS_V3
        from skuld.universe_v3 import CODES_V3
        evalp.FOLD_BOUNDS = FOLD_BOUNDS_V3
        m = C0.load_scores()
        dates, spreads, _df = C0.load_aux()
        reb = evalp.rebalance_dates(dates, 20)[:-1]
        pret = evalp.period_returns(C0.PD, CODES_V3, reb)
        sc = m[m["ts"].isin(set(reb))][["ts", "code", "D70", "scale"]].rename(columns={"D70": "score"})
        sc = sc[np.isfinite(sc["score"]) & np.isfinite(sc["scale"]) & (sc["scale"] > 0)]
        w = evalp.build_weights(sc, q=args.q, weight_mode="invvol", min_names=10, scale_col="scale")
        pnl0, det = evalp._pnl_from_weights(w, pret, spreads, cost_mult=1.0)
        out = {"costs_csv": args.costs, "proxy": sharpe_from_pnl(pnl0), "exness": {}}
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

    if not bool(filled.any()):
        print("CSV vide — rien à calculer", flush=True)
        return 0
    return run_tranched_all(args.costs, args.out, q=args.q)


if __name__ == "__main__":
    raise SystemExit(main())
