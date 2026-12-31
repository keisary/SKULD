"""SKULD v4 — Phase A : audits D5 (beta_neutral 1.55x), D6 (lag t+1/t+2), D7 (cs_* & dow/month),
D3 (DSR sur tranché 1/20, N=72 & N_eff=73, + USA30 corrigé + financement point-in-time).

0 entraînement, 0 essai. Sortie : reports/v4_phase_a_audits.json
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

import ch0_diag as C0  # noqa: E402
from exp_v3_panel_mlp import clean  # noqa: E402
from skuld import evalp  # noqa: E402
from skuld.metrics import deflated_sharpe_ratio  # noqa: E402
from skuld.splits_v3 import FOLD_BOUNDS_V3  # noqa: E402
from skuld.universe_v3 import CLASS_OF_V3, CODES_V3  # noqa: E402
from skuld_v4 import costs_v4 as CV  # noqa: E402
from skuld_v4 import funding_pit as FP  # noqa: E402

evalp.FOLD_BOUNDS = FOLD_BOUNDS_V3
H = 20
Q = 0.15
N_CUMULE = 72
N_EFF = 73
TRIPLE_DEFAULT = 2
STRESS3_BPS_DAY = 3.0 / 365.0 * 100.0  # −3 %/an = −0.8219 bps/j


# --------------------------------------------------------------------------- data
def load_all():
    dates, spreads, df = C0.load_aux()
    m = C0.load_scores()
    m = m.merge(df[["ts", "code", "beta_60"]].rename(columns={"beta_60": "beta"}), on=["ts", "code"], how="left")
    m["cls"] = m["code"].map(CLASS_OF_V3)
    all_dates = pd.DatetimeIndex(sorted(m["ts"].unique()))
    d = df.pivot_table(index="ts", columns="code", values="close").reindex(all_dates)
    ret1 = d.pct_change(fill_method=None).shift(-1)
    return dates, spreads, df, m, all_dates, ret1


def fresh_weights(m, col, variant):
    return C0.build_fresh_weights_all_dates(m, col, Q, variant, 0.0, None)


def tranched_from_fresh(w, all_dates, n=20):
    W = w.pivot_table(index="ts", columns="code", values="w", aggfunc="sum").reindex(all_dates).fillna(0.0)
    return W.rolling(n, min_periods=n).mean()


# --------------------------------------------------------------------------- D5 reconciliation
def d5_reconciliation(dates, spreads, m, all_dates, ret1, portfolios):
    out = {}
    for pname, col, variant in portfolios:
        recs = []
        for k in range(20):
            reb = dates[k::H][:-1]
            pret = evalp.period_returns(C0.PD, CODES_V3, reb)
            sc = m[m["ts"].isin(set(reb))].copy()
            sc = sc[np.isfinite(sc[col]) & np.isfinite(sc["scale"]) & (sc["scale"] > 0)]
            sc["score"] = sc[col].astype("float64")
            sc = sc[["ts", "code", "score", "scale", "beta"]].reset_index(drop=True)
            w = evalp.build_weights(sc, q=Q, weight_mode=("beta_neutral" if variant == "beta_neutral" else "invvol"),
                                    min_names=10, scale_col="scale", beta_col="beta", beta_clip=0.1)
            pnl, det = evalp._pnl_from_weights(w, pret, spreads, cost_mult=1.0)
            ppy = 252.0 / H
            recs.append(dict(k=k,
                             ann=float((1 + pnl).prod() ** (ppy / len(pnl)) - 1),
                             vol=float(pnl.std(ddof=1) * np.sqrt(ppy)),
                             sr=float(pnl.mean() / pnl.std(ddof=1) * np.sqrt(ppy)),
                             mu=float(pnl.mean()),
                             gross_mean=float(det.groupby("ts")["gross"].sum().mean()),
                             cost_mean=float(det.groupby("ts")["cost"].sum().mean()),
                             turn=float(det.groupby("ts")["turn"].sum().mean()),
                             exposure=float(det.groupby("ts")["w"].apply(lambda s: s.abs().sum()).mean())))
        ph = pd.DataFrame(recs)
        wf = fresh_weights(m, col, variant)
        Wt = tranched_from_fresh(wf, all_dates)
        valid = Wt.dropna(how="all").index
        rn = ret1.reindex(valid)
        keep = ~rn.isna().all(axis=1)
        valid = valid[keep.to_numpy()]
        rn = rn.loc[valid]
        Wv = Wt.reindex(valid).fillna(0.0)
        gross = (Wv * rn.fillna(0.0)).sum(axis=1)
        dW = (Wv - Wt.shift(1).reindex(valid).fillna(0.0)).abs()
        spv = spreads.reindex(Wv.columns).fillna(float(spreads.median())).astype(float)
        cost = (dW * (0.5 * spv.to_numpy()[None, :]) * 1e-4).sum(axis=1)
        net = gross - cost
        ann_t = float((1 + net).prod() ** (252.0 / len(net)) - 1)
        vol_t = float(net.std(ddof=1) * np.sqrt(252))
        sr_t = float(net.mean() / net.std(ddof=1) * np.sqrt(252))
        # réconciliation arithmétique (par période de 20j vs quotidien×20)
        mu_p = float(ph["mu"].mean())
        mu_t20 = float(net.mean() * H)
        g_p = float(ph["gross_mean"].mean()); c_p = float(ph["cost_mean"].mean())
        g_t = float(gross.mean() * H); c_t = float(cost.mean() * H)
        ppy = 252.0 / H
        out[pname] = {
            "phases": {"ann_mean": float(ph["ann"].mean()), "ann_median": float(ph["ann"].median()),
                       "vol_mean": float(ph["vol"].mean()), "sr_mean": float(ph["sr"].mean()),
                       "sr_min": float(ph["sr"].min()), "sr_max": float(ph["sr"].max()),
                       "sr_std": float(ph["sr"].std(ddof=1)), "turn_mean": float(ph["turn"].mean()),
                       "exposure_mean": float(ph["exposure"].mean()), "gross_mean": g_p, "cost_mean": c_p},
            "tranched": {"ann": ann_t, "vol": vol_t, "sr": sr_t, "turnover_daily": float(dW.sum(axis=1).mean()),
                         "exposure_mean": float(Wv.abs().sum(axis=1).mean()), "net_mean_daily": float(net.mean()),
                         "gross_daily": float(gross.mean()), "cost_daily": float(cost.mean())},
            "ratio_sr_tranched_over_phase_mean": sr_t / float(ph["sr"].mean()),
            "ratio_ann": ann_t / float(ph["ann"].mean()),
            "ratio_vol": vol_t / float(ph["vol"].mean()),
            "reconciliation": {"mu_phase_per_period": mu_p, "mu_tranched_per_20d": mu_t20,
                               "diff_per_20d": mu_t20 - mu_p,
                               "diff_ann_pp": (mu_t20 - mu_p) * ppy * 100.0,
                               "gross_phase_per_20d": g_p, "gross_tranched_per_20d": g_t,
                               "cost_phase_per_20d": c_p, "cost_tranched_per_20d": c_t,
                               "gross_diff_per_20d": g_t - g_p, "cost_diff_per_20d": c_t - c_p},
        }
        r = out[pname]
        print(f"D5 {pname:10s} phase SR mean {r['phases']['sr_mean']:.3f} | tranched SR {sr_t:.3f} | ratio {r['ratio_sr_tranched_over_phase_mean']:.3f} "
              f"| ann ratio {r['ratio_ann']:.3f} vol ratio {r['ratio_vol']:.3f} | exposure ph {r['phases']['exposure_mean']:.3f} tr {r['tranched']['exposure_mean']:.3f} "
              f"| mu phase {mu_p*1e4:.2f}bp tr {mu_t20*1e4:.2f}bp diff {r['reconciliation']['diff_ann_pp']:.2f}pp/yr", flush=True)
    # diagnostic mécanisme beta_neutral : poids sur les noms au beta clippé
    wbn = fresh_weights(m, "D70", "beta_neutral")
    wb = fresh_weights(m, "D70", "base")
    d = wbn.merge(m[["ts", "code", "beta", "cls"]], on=["ts", "code"], how="left")
    d["absb"] = d["beta"].abs()
    share_clip = float(d.loc[d["absb"] <= 0.1001, "w"].abs().sum() / d["w"].abs().sum())
    mean_absb = float((d["w"].abs() * d["absb"]).sum() / d["w"].abs().sum())
    expo_daily_l1 = {}
    for nm, w in (("base", wb), ("beta_neutral", wbn)):
        W = w.pivot_table(index="ts", columns="code", values="w", aggfunc="sum").reindex(all_dates).fillna(0.0)
        expo_daily_l1[nm] = float((W - W.shift(1)).abs().sum(axis=1).mean())
    out["_mechanism"] = {
        "bn_share_gross_on_clipped_beta(|b|<=0.1001)": share_clip,
        "bn_weighted_mean_abs_beta": mean_absb,
        "daily_L1_weight_change_base": expo_daily_l1["base"],
        "daily_L1_weight_change_beta_neutral": expo_daily_l1["beta_neutral"],
        "verdict": "beta_neutral weights are far more unstable (w ~ a/beta, |beta| clipped at 0.1): the 1/20 "
                   "tranche averaging cancels that weight noise -> vol falls 37.5% while mean return is unchanged -> SR x1.55. "
                   "Not a bug; the ::20 single-cohort metric is the one that penalises beta_neutral.",
    }
    print("D5 mechanism:", json.dumps(out["_mechanism"], indent=1), flush=True)
    return out


# --------------------------------------------------------------------------- D6 execution lag
def d6_lag(dates, spreads, m, all_dates, ret1, portfolios):
    out = {}
    for pname, col, variant in portfolios:
        wf = fresh_weights(m, col, variant)
        Wt = tranched_from_fresh(wf, all_dates)
        base_valid = Wt.dropna(how="all").index
        res = {}
        for lag in (0, 1, 2):
            rn = ret1.shift(-lag).reindex(base_valid)
            keep = ~rn.isna().all(axis=1)
            valid = base_valid[keep.to_numpy()]
            Wv = Wt.reindex(valid).fillna(0.0)
            rnn = rn.loc[valid]
            gross = (Wv * rnn.fillna(0.0)).sum(axis=1)
            dW = (Wv - Wt.shift(1).reindex(valid).fillna(0.0)).abs()
            spv = spreads.reindex(Wv.columns).fillna(float(spreads.median())).astype(float)
            cost = (dW * (0.5 * spv.to_numpy()[None, :]) * 1e-4).sum(axis=1)
            net = gross - cost
            res[f"lag{lag}"] = {
                "sr_gross": float(gross.mean() / gross.std(ddof=1) * np.sqrt(252)),
                "sr_net": float(net.mean() / net.std(ddof=1) * np.sqrt(252)),
                "ann_ret_net": float((1 + net).prod() ** (252.0 / len(net)) - 1),
                "n_days": int(len(net)),
            }
        out[pname] = res
        print(f"D6 {pname:10s} SR net lag0 {res['lag0']['sr_net']:.3f} lag1 {res['lag1']['sr_net']:.3f} lag2 {res['lag2']['sr_net']:.3f} "
              f"| gross lag0 {res['lag0']['sr_gross']:.3f} lag1 {res['lag1']['sr_gross']:.3f} lag2 {res['lag2']['sr_gross']:.3f}", flush=True)
    return out


# --------------------------------------------------------------------------- D7 cs_* identity
def d7_cs_identity():
    from skuld.features_v3 import CS_RANK_COLS_V3, CS_RANK_V3
    import exp_v3_panel_mlp as E
    panel = E.load_panel()
    out = {"pairs": {}, "dow_month": {}}
    for base, cs in zip(CS_RANK_V3, CS_RANK_COLS_V3):
        if base not in panel.columns or cs not in panel.columns:
            continue
        xf = panel[base].to_numpy("float64"); xc = panel[cs].to_numpy("float64")
        ok = np.isfinite(xf) & np.isfinite(xc)
        # après transformation de rang (comme build_inputs)
        rf = (pd.Series(xf).groupby(panel["ts"].to_numpy()).rank(pct=True)).to_numpy("float64")
        rc = (pd.Series(xc).groupby(panel["ts"].to_numpy()).rank(pct=True)).to_numpy("float64")
        okr = np.isfinite(rf) & np.isfinite(rc)
        out["pairs"][base] = {
            "raw": {"corr": float(np.corrcoef(xf[ok], xc[ok])[0, 1]) if ok.sum() > 2 else None,
                    "max_abs_diff": float(np.max(np.abs(xf[ok] - xc[ok]))) if ok.sum() else None,
                    "pr_equal": float(np.mean(np.isclose(xf[ok], xc[ok], atol=1e-12))) if ok.sum() else None},
            "ranked": {"corr": float(np.corrcoef(rf[okr], rc[okr])[0, 1]) if okr.sum() > 2 else None,
                       "max_abs_diff": float(np.max(np.abs(rf[okr] - rc[okr]))) if okr.sum() else None,
                       "pr_equal": float(np.mean(np.isclose(rf[okr], rc[okr], atol=1e-12))) if okr.sum() else None},
        }
    for c in ("dow", "month"):
        v = panel[c].to_numpy("float64")
        g = panel.groupby("ts")[c]
        r = g.rank(pct=True).to_numpy("float64")
        out["dow_month"][c] = {"var_within_date_mean_raw": float(g.var(ddof=0).mean()),
                               "var_within_date_mean_ranked": float(pd.Series(r).groupby(panel["ts"].to_numpy()).var(ddof=0).mean()),
                               "unique_rank_values_ranked": int(pd.Series(r).nunique())}
    agg = out["pairs"]
    out["summary"] = {
        "n_pairs": len(agg),
        "ranked_pr_equal_min": min(v["ranked"]["pr_equal"] for v in agg.values()),
        "ranked_pr_equal_max": max(v["ranked"]["pr_equal"] for v in agg.values()),
        "ranked_max_abs_diff_max": max(v["ranked"]["max_abs_diff"] for v in agg.values()),
        "raw_pr_equal_max": max(v["raw"]["pr_equal"] for v in agg.values()),
        "raw_corr_min": min(v["raw"]["corr"] for v in agg.values()),
    }
    print("D7 summary:", json.dumps(out["summary"], indent=1), flush=True)
    print("D7 dow/month:", json.dumps(out["dow_month"], indent=1), flush=True)
    return out


# --------------------------------------------------------------------------- D3 DSR + cost recalc
def _eval_book(Wt, ret_next, spreads, cost_eff_bps=None, swap_cost=None):
    """cost_eff_bps: Series (par code, bps par unité de turnover = demi-spread déjà inclus) ou None→proxy."""
    valid = Wt.dropna(how="all").index
    rn = ret_next.reindex(valid)
    keep = ~rn.isna().all(axis=1)
    valid = valid[keep.to_numpy()]
    Wv = Wt.reindex(valid).fillna(0.0)
    rnn = rn.loc[valid]
    gross = (Wv * rnn.fillna(0.0)).sum(axis=1)
    dW = (Wv - Wt.shift(1).reindex(valid).fillna(0.0)).abs()
    if cost_eff_bps is None:
        eff = 0.5 * spreads.reindex(Wv.columns).fillna(float(spreads.median())).astype(float)
    else:
        eff = cost_eff_bps.reindex(Wv.columns).astype(float)
    cost = (dW * eff.to_numpy()[None, :] * 1e-4).sum(axis=1)
    net = gross - cost
    if swap_cost is not None:
        net = net - swap_cost.reindex(valid).fillna(0.0)
    mu, sd = float(net.mean()), float(net.std(ddof=1))
    return {"sr": mu / sd * np.sqrt(252), "ann_ret": float((1 + net).prod() ** (252.0 / len(net)) - 1),
            "ann_vol": sd * np.sqrt(252),
            "maxdd": float(((1 + net).cumprod() / (1 + net).cumprod().cummax() - 1).min()),
            "n_days": int(len(net)), "turnover_daily": float(dW.sum(axis=1).mean())}, net


def d3_dsr_and_costs(dates, spreads, m, all_dates, ret1, portfolios):
    costs = CV.load_costs_v4()
    proxy = spreads
    std = costs["spread_bps_standard"].astype(float)
    raw = costs["spread_bps_raw"].astype(float)
    comm = costs["commission_bps_rt"].astype(float)
    codes_all = pd.Index(sorted(set(m["code"].unique())))
    # efficacité par côté (bps par unité de turnover), avec replis documentés
    eff_std = 0.5 * std.reindex(codes_all).where(std.reindex(codes_all).notna(),
                                                 (raw.reindex(codes_all) + comm.reindex(codes_all)).where(
                                                     raw.reindex(codes_all).notna(), proxy.reindex(codes_all)))
    eff_raw = 0.5 * raw.reindex(codes_all).where(raw.reindex(codes_all).notna(), std.reindex(codes_all)).where(
        std.reindex(codes_all).notna(), proxy.reindex(codes_all)) + 0.5 * comm.reindex(codes_all).fillna(0.0)

    # swaps : (a) règle stress v3 (−3 %/an si NON_MESURE) avec USA30 corrigé ; (b) point-in-time
    rates = FP.build_rates_daily(all_dates)
    margins = FP.estimate_margins(costs, rates)
    lg_pit, sh_pit = FP.daily_swap_bps(costs, rates, margins)

    def stress_swap_cost(Wv):
        codes = list(Wv.columns)
        sl = costs["swap_long_bps_day"].reindex(codes).astype(float).to_numpy()
        ss = costs["swap_short_bps_day"].reindex(codes).astype(float).to_numpy()
        sl = np.where(np.isfinite(sl), sl, -STRESS3_BPS_DAY)
        ss = np.where(np.isfinite(ss), ss, -STRESS3_BPS_DAY)
        td = costs["triple_swap_day"].reindex(codes).astype(float).to_numpy()
        td = np.where(np.isfinite(td), td, float(TRIPLE_DEFAULT))
        W = Wv.to_numpy("float64")
        long_w = np.where(W > 0, W, 0.0); short_w = np.where(W < 0, -W, 0.0)
        wd = pd.DatetimeIndex(Wv.index).day_of_week.to_numpy()
        fac = np.where(wd[:, None] == td[None, :], 3.0, 1.0)
        return pd.Series(-((long_w * sl[None, :] + short_w * ss[None, :]) * fac).sum(axis=1) * 1e-4, index=Wv.index)

    out = {}
    for pname, col, variant in portfolios:
        wf = fresh_weights(m, col, variant)
        Wt = tranched_from_fresh(wf, all_dates)
        valid = Wt.dropna(how="all").index
        rn = ret1.reindex(valid); keep = ~rn.isna().all(axis=1); valid = valid[keep.to_numpy()]
        Wv = Wt.reindex(valid).fillna(0.0)

        rec = {}
        # métrique officielle : proxy spread, sans swap (celle qui donne 0.577/0.718/0.839)
        m0, net0 = _eval_book(Wt, ret1, spreads, None, None)
        rec["official_proxy"] = {**m0, "dsr_n72": float(deflated_sharpe_ratio(net0.to_numpy(), N_CUMULE)),
                                 "dsr_n73": float(deflated_sharpe_ratio(net0.to_numpy(), N_EFF))}
        # Exness standard / raw, swap-free
        m1, net1 = _eval_book(Wt, ret1, spreads, eff_std, None)
        rec["exness_standard_swapfree"] = m1
        m2, net2 = _eval_book(Wt, ret1, spreads, eff_raw, None)
        rec["exness_raw_swapfree"] = m2
        # swaps mesurés 2026 (USA30 corrigé) + −3 %/an sur NON_MESURE (règle v3)
        sc = stress_swap_cost(Wv)
        m3, net3 = _eval_book(Wt, ret1, spreads, eff_std, sc)
        rec["exness_standard_stress_v3rule_usa30fix"] = {**m3,
            "dsr_n72": float(deflated_sharpe_ratio(net3.to_numpy(), N_CUMULE)),
            "dsr_n73": float(deflated_sharpe_ratio(net3.to_numpy(), N_EFF)),
            "swap_bps_day_mean": float(sc.mean() * 1e4)}
        # financement point-in-time (taux 3m FRED retardés, marges 2026 + médiane classe)
        pit = FP.swap_cost_daily(Wv, lg_pit, sh_pit, costs)
        m4, net4 = _eval_book(Wt, ret1, spreads, eff_std, pit)
        rec["exness_standard_pit_funding"] = {**m4,
            "dsr_n72": float(deflated_sharpe_ratio(net4.to_numpy(), N_CUMULE)),
            "dsr_n73": float(deflated_sharpe_ratio(net4.to_numpy(), N_EFF)),
            "swap_bps_day_mean": float(pit.mean() * 1e4)}
        out[pname] = rec
        print(f"D3 {pname:10s} official SR {m0['sr']:.3f} DSR72 {rec['official_proxy']['dsr_n72']:.3f} DSR73 {rec['official_proxy']['dsr_n73']:.3f} "
              f"| std {m1['sr']:.3f} | raw {m2['sr']:.3f} | stress30fix {m3['sr']:.3f} | PIT {m4['sr']:.3f} (swap {pit.mean()*1e4:.3f} bps/j)", flush=True)
    out["_meta"] = {"n_cumule": N_CUMULE, "n_eff": N_EFF,
                    "dsr_rule": "deflated_sharpe_ratio(daily net returns, n_trials) — iid null; annualised SR0 ≈ 0.69 at N=72",
                    "margins": {k: margins[k] for k in ("USA500.IDX-USD", "USA30.IDX-USD", "USATECH.IDX-USD", "USD-JPY", "EUR-USD", "XAU-USD") if k in margins}}
    return out


def main() -> int:
    dates, spreads, df, m, all_dates, ret1 = load_all()
    portfolios = [("A1", "T", "base"), ("D70", "D70", "base"), ("D70_beta_neutral", "D70", "beta_neutral")]
    res = {"meta": {"h": H, "q": Q, "n_cumule": N_CUMULE, "n_eff": N_EFF}}
    res["d5"] = d5_reconciliation(dates, spreads, m, all_dates, ret1, portfolios)
    res["d6"] = d6_lag(dates, spreads, m, all_dates, ret1, portfolios)
    res["d7"] = d7_cs_identity()
    res["d3"] = d3_dsr_and_costs(dates, spreads, m, all_dates, ret1, portfolios)
    out = ROOT / "reports" / "v4_phase_a_audits.json"
    out.write_text(json.dumps(clean(res), indent=1), encoding="utf-8")
    print("wrote", out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
