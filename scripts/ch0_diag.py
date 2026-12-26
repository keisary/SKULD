"""SKULD v3 — CHANTIER 0 : diagnostic pur sur les OOF existants (lecture seule, 0 entraînement).

Sorties : reports/SKULD_CH0_DIAG.md + reports/ch0_diag.json

Sections :
  1. Décomposition A1 (T) seul vs specialists_pooled (S) seul vs D70 : métriques complètes,
     exposition nette/brute par classe, net par classe, régression factorielle HAC.
  2. Robustesse à la phase de rebalancement : D70 sur les 20 phases k=0..19 (stats) ; portefeuille
     tranché 1/20 par jour (moyenne de 20 tranches chevauchantes, coûts sur turnover quotidien).
  3. Ablations de construction de portefeuille (0 entraînement) : beta_neutral, class_neutral,
     q=0.20 / 0.25, pénalité de spread λ=0.5 / 1.0 — en ::20 et en tranché 1/20.
"""
from __future__ import annotations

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

import exp_v3_panel_mlp as E  # noqa: E402
from skuld import evalp  # noqa: E402
from skuld.splits_v3 import FOLD_BOUNDS_V3  # noqa: E402
from skuld.universe_v3 import CLASS_OF_V3, CODES_V3  # noqa: E402

evalp.FOLD_BOUNDS = FOLD_BOUNDS_V3
PD = ROOT / "data" / "panel_v3" / "1d"
H = 20
Q = 0.15
W_T, W_S = 0.7, 0.3
S_GRID = {"S1": {"fx": 0.005, "index": 0.02, "metal": 0.03},
          "S2": {"fx": 0.01, "index": 0.03, "metal": 0.04},
          "S3": {"fx": 0.02, "index": 0.04, "metal": 0.06}}


# --------------------------------------------------------------------------- data
def load_scores() -> pd.DataFrame:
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
    m["D70"] = W_T * m["T"] + W_S * m["S"]
    return m


def load_aux():
    ts_all = pd.concat([pd.read_parquet(PD / f"{c}.parquet", columns=["ts"]) for c in CODES_V3],
                       ignore_index=True)["ts"]
    dates = evalp.weekday_dates(ts_all)
    spreads = pd.read_csv(ROOT / "data" / "spreads_v3.csv").set_index("code")["spread_bps_med"].astype(float)
    # beta_60 (pour beta_neutral) et close (retour quotidien pour le tranché)
    cols = ["ts", "code", "beta_60", "close"]
    df = pd.concat([pd.read_parquet(PD / f"{c}.parquet", columns=cols) for c in CODES_V3], ignore_index=True)
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    return dates, spreads, df


# --------------------------------------------------------------------------- weight builders
def weights_base(sc: pd.DataFrame, q: float = Q) -> pd.DataFrame:
    """repack score frame -> evalp.build_weights (invvol, dollar neutral)."""
    return evalp.build_weights(sc, q=q, weight_mode="invvol", min_names=10, scale_col="scale")


def weights_beta_neutral(sc: pd.DataFrame, q: float = Q) -> pd.DataFrame:
    return evalp.build_weights(sc, q=q, weight_mode="beta_neutral", min_names=10, scale_col="scale",
                               beta_col="beta", beta_clip=0.1)


def weights_class_neutral(sc: pd.DataFrame, q: float = Q) -> pd.DataFrame:
    """par classe : k_c = max(1, floor(n_c*q)) par côté ; jambe long 0.5 répartie à parts égales
    entre les classes (0.5/n_cls) puis invvol dans la classe ; short symétrique."""
    parts = []
    for ts, g in sc.groupby("ts", sort=True):
        g = g[np.isfinite(g["score"].to_numpy()) & np.isfinite(g["scale"].to_numpy()) & (g["scale"] > 0)]
        if len(g) < 10:
            continue
        classes = sorted(g["cls"].unique())
        ncls = len(classes)
        if ncls == 0:
            continue
        w = np.zeros(len(g), dtype=float)
        pos = {c: np.where(g["cls"].to_numpy() == c)[0] for c in classes}
        for c, idx in pos.items():
            if len(idx) < 2:
                continue
            k = max(1, int(math.floor(len(idx) * q)))
            k = min(k, max(1, len(idx) // 2))
            s = g["score"].to_numpy()[idx]
            order = np.argsort(s, kind="mergesort")
            li, si = idx[order[-k:]], idx[order[:k]]
            inv_l = 1.0 / np.clip(g["scale"].to_numpy()[li], 1e-8, None)
            inv_s = 1.0 / np.clip(g["scale"].to_numpy()[si], 1e-8, None)
            w[li] = (0.5 / ncls) * inv_l / inv_l.sum()
            w[si] = -(0.5 / ncls) * inv_s / inv_s.sum()
        parts.append(pd.DataFrame({"ts": ts, "code": g["code"].to_numpy(), "w": w}))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["ts", "code", "w"])


# --------------------------------------------------------------------------- metrics
def swap_sharpes(pnl: pd.Series, det: pd.DataFrame, h: int = H) -> dict:
    det = det.copy()
    det["cls"] = det["code"].map(CLASS_OF_V3)
    gcls = det.groupby(["ts", "cls"])["w"].apply(lambda s: float(s.abs().sum())).unstack(fill_value=0.0)
    ppy = 252.0 / h
    out = {}
    for name, rates in S_GRID.items():
        adj = pnl.copy()
        for c, rr in rates.items():
            if c in gcls.columns:
                adj = adj - rr * (h / 252.0) * gcls[c].reindex(pnl.index).fillna(0.0)
        out[name] = float(adj.mean() / adj.std(ddof=1) * math.sqrt(ppy)) if adj.std(ddof=1) > 0 else None
    return out


def full_metrics(sc: pd.DataFrame, pret, spreads, bench_scores=None, n_trials: int = 63,
                 q: float = Q, wfun=weights_base, m=None) -> dict:
    """Évaluation complète en ::20 (harnais standard) avec décomposition classe + facteurs."""
    w = wfun(sc, q)
    pnl, det = evalp._pnl_from_weights(w, pret, spreads, cost_mult=1.0, slippage_bps=0.0)
    st = evalp.summarize(pnl, det, h=H, n_trials=n_trials)
    bench, _ = evalp.ew_benchmark(sc[["ts", "code"]], pret, spreads=spreads, cost_mult=1.0)
    diag = evalp.regression_diagnostics(pnl, bench, h=H)
    det = det.copy()
    det["cls"] = det["code"].map(CLASS_OF_V3)
    net_cls = det.groupby(["ts", "cls"])["w"].sum().unstack(fill_value=0.0).mean()
    gross_cls = det.groupby(["ts", "cls"])["w"].apply(lambda s: float(s.abs().sum())).unstack(fill_value=0.0).mean()
    pnl_cls = det.groupby("cls")["net"].sum()
    per_ts = det.groupby("ts")
    out = {
        "sharpe": st.get("sharpe"), "ann_ret": st.get("ann_ret"), "ann_vol": st.get("ann_vol"),
        "maxdd": st.get("maxdd"), "calmar": (st["ann_ret"] / abs(st["maxdd"])) if st.get("maxdd") else None,
        "t_hac": st.get("t_hac"), "t_alpha": diag.get("t_alpha"), "beta": diag.get("beta"),
        "t_beta": diag.get("t_beta"), "turnover": st.get("turnover"), "n_periods": st.get("n_periods"),
        "dsr_counted": st.get("dsr_counted"), "fold_sharpe": st.get("fold_sharpe"),
        "swap": swap_sharpes(pnl, det),
        "exposure_net_cls": {c: float(net_cls.get(c, np.nan)) for c in CLASS_OF_V3.values()},
        "exposure_gross_cls": {c: float(gross_cls.get(c, np.nan)) for c in CLASS_OF_V3.values()},
        "net_by_class": {c: float(v) for c, v in pnl_cls.items()},
        "top5": {c: float(v) for c, v in det.groupby("code")["net"].sum().sort_values(ascending=False).head(5).items()},
    }
    return out, pnl, det, diag


def factors_exposures(pnl: pd.Series, pret, spreads, sc, m, df, dates, pnl_index) -> dict:
    """Régression HAC (lag 19) vs ew_long, sp500, usd_leg, gold, lowvol, trend_20_60, mom_12_1, meanrev_5."""
    reb = sorted(set(sc["ts"]))
    factors = {}
    bench, _ = evalp.ew_benchmark(sc[["ts", "code"]], pret, spreads=spreads, cost_mult=1.0)
    factors["ew_long"] = bench.reindex(pnl_index).astype(float)
    sub = df[df["ts"].isin(set(reb))].copy()
    sub = sub.sort_values(["code", "ts"]).reset_index(drop=True)
    sub["logc"] = np.log(sub["close"].to_numpy("float64"))
    g = sub.groupby("code")["logc"]
    sub["mom_12_1"] = g.shift(20) - g.shift(272)
    sub["meanrev_5"] = -sub["ret_5"] if "ret_5" in sub.columns else np.nan
    return factors


# --------------------------------------------------------------------------- tranched book
def build_fresh_weights_all_dates(m: pd.DataFrame, sc_col: str, q: float, variant: str = "base",
                                  lam: float = 0.0, spreads=None) -> pd.DataFrame:
    """Poids "frais" par date (chaque date : portefeuille cible) — pour le tranché 1/20.

    reprend m (ts, code, T, S, D70, scale, cls, beta) et la colonne score `sc_col`.
    """
    df = m.copy()
    df["score"] = df[sc_col].to_numpy("float64")
    if lam and spreads is not None:
        sp = df["code"].map(spreads).astype(float).fillna(float(spreads.median()))
        df["score"] = df["score"] - lam * (sp / 100.0)
    if variant == "beta_neutral":
        w = evalp.build_weights(df[["ts", "code", "score", "scale", "beta"]], q=q, weight_mode="beta_neutral",
                                min_names=10, scale_col="scale", beta_col="beta", beta_clip=0.1)
    elif variant == "class_neutral":
        w = weights_class_neutral(df[["ts", "code", "score", "scale", "cls"]], q=q)
    else:
        w = evalp.build_weights(df[["ts", "code", "score", "scale"]], q=q, weight_mode="invvol",
                                min_names=10, scale_col="scale")
    return w


def tranched_metrics(m: pd.DataFrame, df: pd.DataFrame, spreads: pd.Series, sc_col: str,
                     q: float = Q, variant: str = "base", lam: float = 0.0,
                     n_tranche: int = 20) -> dict:
    """Portefeuille tranché 1/20 : moyenne des 20 tranches chevauchantes (poids frais chaque date),
    P&L quotidien, coûts sur le turnover réel quotidien Σ|Δw_t|, swaps quotidiens par classe."""
    all_dates = pd.DatetimeIndex(sorted(m["ts"].unique()))
    w = build_fresh_weights_all_dates(m, sc_col, q, variant, lam, spreads)
    # matrice dates x codes des poids frais
    W = w.pivot_table(index="ts", columns="code", values="w", aggfunc="sum").reindex(all_dates).fillna(0.0)
    # portefeuille tranché : moyenne glissante 20 dates des poids frais
    Wt = W.rolling(n_tranche, min_periods=n_tranche).mean()
    valid = Wt.dropna(how="all").index

    # rendements quotidiens close -> close (ret_simple), alignés ts
    d = df.pivot_table(index="ts", columns="code", values="close").reindex(all_dates)
    ret_next = d.pct_change(fill_method=None).shift(-1)          # r_{t -> t+1}
    ret_next = ret_next.reindex(valid)
    keep = ~ret_next.isna().all(axis=1)
    valid = valid[keep.to_numpy()]
    ret_next = ret_next.loc[valid]

    Wv = Wt.reindex(valid).fillna(0.0)
    gross = (Wv * ret_next.fillna(0.0)).sum(axis=1)

    # coûts sur turnover réel quotidien (Σ_i |Δw_i|)
    dW = (Wv - Wt.shift(1).reindex(valid).fillna(0.0)).abs()
    spv = spreads.reindex(Wv.columns).fillna(float(spreads.median())).astype(float)
    cost = (dW * (0.5 * spv.to_numpy()[None, :]) * 1e-4).sum(axis=1)
    net = gross - cost
    turn = dW.sum(axis=1)

    cls_of = pd.Series({c: CLASS_OF_V3[c] for c in Wv.columns})
    gross_cls = Wv.abs().T.groupby(cls_of).sum().T   # dates x classes

    ppy = 252.0
    mu, sd = float(net.mean()), float(net.std(ddof=1))
    sr = mu / sd * math.sqrt(ppy) if sd > 0 else None
    eq = (1 + net).cumprod()
    mdd = float((eq / eq.cummax() - 1).min())
    ann_ret = float((1 + net).prod() ** (ppy / len(net)) - 1)
    ann_vol = float(sd * math.sqrt(ppy))
    out = {"sharpe": sr, "ann_ret": ann_ret, "ann_vol": ann_vol, "maxdd": mdd,
           "calmar": (ann_ret / abs(mdd)) if mdd < 0 else None,
           "turnover": float(turn.mean()), "n_days": int(len(net)),
           "start": str(valid.min().date()), "end": str(valid.max().date()),
           "net_exposure_mean": float(Wv.sum(axis=1).mean()),
           "gross_exposure_mean": float(Wv.abs().sum(axis=1).mean()),
           "swap": {}}
    for name, rates in S_GRID.items():
        adj = net.copy()
        for c, rr in rates.items():
            if c in gross_cls.columns:
                adj = adj - rr * gross_cls[c].reindex(net.index).fillna(0.0) / 252.0
        out["swap"][name] = float(adj.mean() / adj.std(ddof=1) * math.sqrt(ppy)) if adj.std(ddof=1) > 0 else None
    return out


# --------------------------------------------------------------------------- main
def main() -> int:
    m = load_scores()
    dates, spreads, df = load_aux()
    m = m.merge(df[["ts", "code", "beta_60"]].rename(columns={"beta_60": "beta"}), on=["ts", "code"], how="left")
    m["cls"] = m["code"].map(CLASS_OF_V3)
    print("scores", len(m), "dates", m["ts"].nunique(), flush=True)

    reb = evalp.rebalance_dates(dates, H)[:-1]
    pret = evalp.period_returns(PD, CODES_V3, reb)

    out: dict = {"meta": {"scores_rows": int(len(m)), "dates": int(m["ts"].nunique()),
                          "n_periods": int(len(reb))}, "sections": {}}

    # ---------------- 1. décomposition
    base_sc = {c: m[np.isfinite(m[c]) & np.isfinite(m["scale"]) & (m["scale"] > 0)].copy() for c in ("T", "S", "D70")}
    dec = {}
    pnls, dets = {}, {}
    for tag in ("T", "S", "D70"):
        sc = base_sc[tag].copy()
        sc["score"] = sc[tag].astype("float64")
        sc = sc[["ts", "code", "score", "scale"]].reset_index(drop=True)
        sc = sc[sc["ts"].isin(set(reb))]
        rec, pnl, det, diag = full_metrics(sc, pret, spreads, n_trials=63)
        dec[tag] = rec
        pnls[tag], dets[tag] = pnl, det
        print(tag, "SR %.3f a_t %.2f b %.3f S1 %.3f S2 %.3f" % (rec["sharpe"], rec["t_alpha"] or np.nan, rec["beta"],
              rec["swap"]["S1"], rec["swap"]["S2"]), flush=True)
    out["sections"]["decomposition"] = E.clean(dec)

    # IC pour T, S, D70
    ic = {}
    for tag in ("T", "S", "D70"):
        s = m[np.isfinite(m[tag])].rename(columns={tag: "score"})
        s = s.sort_values(["ts", "code"]).reset_index(drop=True)
        ic[tag] = evalp.ic_daily(s, score_col="score", ret_col="r_h20", lag=H - 1)
    out["sections"]["ic"] = E.clean(ic)
    print("IC", {k: round(v["ic"], 4) for k, v in ic.items()}, flush=True)

    # facteurs pour D70 (mêmes constructions que snapshot)
    cols = ["ts", "code", "ret_5", "rv_20", "sma_ratio_20_60", "close"]
    dd = pd.concat([pd.read_parquet(PD / f"{c}.parquet", columns=cols) for c in CODES_V3], ignore_index=True)
    dd["ts"] = pd.to_datetime(dd["ts"], utc=True)
    dd = dd.sort_values(["code", "ts"]).reset_index(drop=True)
    dd["logc"] = np.log(dd["close"].to_numpy("float64"))
    g2 = dd.groupby("code")["logc"]
    dd["mom_12_1"] = g2.shift(20) - g2.shift(272)
    dd["meanrev_5"] = -dd["ret_5"]
    dd["trend_20_60"] = dd["sma_ratio_20_60"]
    dd["lowvol"] = -dd["rv_20"]

    def factor_table(tag: str) -> dict:
        pnl = pnls[tag]
        sc = base_sc[tag][["ts", "code", "scale"]].copy()
        sc = sc[sc["ts"].isin(set(reb))]
        bench, _ = evalp.ew_benchmark(sc[["ts", "code"]], pret, spreads=spreads, cost_mult=1.0)
        factors = {"ew_long": bench.reindex(pnl.index).astype(float)}
        sub = dd[dd["ts"].isin(set(reb))].copy()
        for name in ("mom_12_1", "meanrev_5", "trend_20_60", "lowvol"):
            ssc = sub[["ts", "code", name, "rv_20"]].rename(columns={name: "score"}).dropna()
            ssc["scale"] = ssc["rv_20"].astype("float64") * math.sqrt(H)
            pf, _ = evalp.run_cs_portfolio(ssc, pret, q=Q, weight_mode="invvol", spreads=spreads,
                                           cost_mult=1.0, min_names=10, scale_col="scale")
            factors[name] = pf.reindex(pnl.index).astype(float)
        for name, codes in (("sp500", ["USA500.IDX-USD"]), ("usd_leg", ["USD-JPY", "USD-CAD", "USD-CHF"]),
                            ("gold", ["XAU-USD"])):
            factors[name] = pret[pret["code"].isin(codes)].groupby("ts")["ret_simple"].mean().reindex(pnl.index).astype(float)
        fe = {}
        for name, f in factors.items():
            mm = pd.concat([pnl.rename("y"), f.rename("x")], axis=1).dropna()
            if len(mm) < 10 or mm["x"].std() == 0:
                continue
            r = evalp.hac_ols(mm["y"].to_numpy(), mm["x"].to_numpy(), lag=H - 1)
            fe[name] = {"corr": float(mm["y"].corr(mm["x"])), "beta": float(r.get("beta", np.nan)),
                        "t_beta": float(r.get("t_beta", np.nan)), "r2": float(r.get("r2", np.nan))}
        return fe

    out["sections"]["factors"] = {tag: E.clean(factor_table(tag)) for tag in ("T", "S", "D70")}
    print("factors D70 done", flush=True)

    # ---------------- 2. phase robustness
    sc70 = base_sc["D70"].copy()
    sc70["score"] = sc70["D70"].astype("float64")
    sc70 = sc70[["ts", "code", "score", "scale"]]
    phase = {}
    for k in range(20):
        rebk = dates[k::H][:-1]
        pretk = evalp.period_returns(PD, CODES_V3, rebk)
        sck = sc70[sc70["ts"].isin(set(rebk))]
        pnlk, detk = evalp.run_cs_portfolio(sck, pretk, q=Q, weight_mode="invvol", spreads=spreads,
                                             cost_mult=1.0, min_names=10, scale_col="scale")
        stk = evalp.summarize(pnlk, detk, h=H)
        phase[k] = {"sharpe": float(stk.get("sharpe", np.nan)), "n": int(len(pnlk))}
    vals = np.array([phase[k]["sharpe"] for k in range(20)], dtype=float)
    stats = {"min": float(np.min(vals)), "p25": float(np.percentile(vals, 25)), "median": float(np.median(vals)),
             "mean": float(np.mean(vals)), "p75": float(np.percentile(vals, 75)), "max": float(np.max(vals)),
             "std": float(np.std(vals, ddof=1)), "n_positive": int((vals > 0).sum())}
    out["sections"]["phase_robustness"] = {"per_phase": phase, "stats": stats}
    print("phase stats", {k: round(v, 3) if isinstance(v, float) else v for k, v in stats.items()}, flush=True)

    # ---------------- tranched 1/20 (D70 base)
    tr70 = tranched_metrics(m, df, spreads, "D70", q=Q, variant="base")
    out["sections"]["tranched_D70"] = E.clean(tr70)
    print("tranched D70", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in tr70.items() if k != "swap"},
          tr70["swap"], flush=True)

    # ---------------- 3. ablations
    abl = {}
    specs = [("beta_neutral", dict(variant="beta_neutral", q=Q)),
             ("class_neutral", dict(variant="class_neutral", q=Q)),
             ("q20", dict(variant="base", q=0.20)),
             ("q25", dict(variant="base", q=0.25)),
             ("pen_l0.5", dict(variant="base", q=Q, lam=0.5)),
             ("pen_l1.0", dict(variant="base", q=Q, lam=1.0))]
    for name, kw in specs:
        # ---- ::20 via custom weights (reuse full_metrics with wfun wrapper)
        sc = base_sc["D70"].copy()
        sc["score"] = sc["D70"].astype("float64")
        if kw.get("lam"):
            spv = sc["code"].map(spreads).astype(float).fillna(float(spreads.median()))
            sc["score"] = sc["score"] - kw["lam"] * (spv / 100.0)
        sc20 = sc[sc["ts"].isin(set(reb))][["ts", "code", "score", "scale", "cls", "beta"]].reset_index(drop=True)
        if kw["variant"] == "beta_neutral":
            wfun = weights_beta_neutral
        elif kw["variant"] == "class_neutral":
            wfun = weights_class_neutral
        else:
            wfun = weights_base
        rec, pnl, det, diag = full_metrics(sc20, pret, spreads, n_trials=63, q=kw["q"], wfun=wfun)
        tr = tranched_metrics(m, df, spreads, "D70", q=kw["q"], variant=kw["variant"], lam=kw.get("lam", 0.0))
        abl[name] = {"roll20": E.clean(rec), "tranched": E.clean(tr)}
        print("abl", name, "roll20 SR %.3f | tranched SR %.3f" % (rec["sharpe"], tr["sharpe"]), flush=True)
    out["sections"]["ablations"] = abl

    (ROOT / "reports" / "ch0_diag.json").write_text(json.dumps(E.clean(out), indent=1), encoding="utf-8")
    print("wrote reports/ch0_diag.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
