"""Module D (wave D1): barrier race, time-to-hit and barrier-exit rule P&L on the clean harness.

1. Barrier-race labels from ``skuld.barriers`` (side +1/-1/0/-2, time-to-hit tau, barrier-exit
   payoffs) for h in {5, 20}, k=1.0, cost floor = pre-2016 median spread (log units).
   Consistency check against the phase-1 ``tb_h{h}`` labels.
2. Race probability evaluation from the EXISTING phase-1 triple-barrier probabilities
   (p_tb_bull / p_tb_bear / p_tb_hold): among decided races (side +/-1), P(up first) =
   p_bull / (p_bull + p_bear): log-loss, Brier skill vs base rate, AUC, ECE, reliability table.
3. Time-to-hit model: LightGBM Huber on tau (decided rows), purged folds, FEATURE_COLS + CS + cls;
   MAE vs the constant baseline (train mean tau).
4. Decision layer: cross-sectional portfolio on score = p_tb_bull - p_tb_bear (wave-C projected
   beta+class weights) with BARRIER-EXIT payoffs (exit at first touch, else close at horizon)
   vs close-to-close, costs included; plus a simple time-series threshold rule.
5. New trials counted: N = 183 + 4 = 187 (2 barrier-exit portfolios + 2 ts rules at theta=0.1).

Writes reports/exp_barrier_v2.json and prints a summary.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from skuld import evalp  # noqa: E402
from skuld.barriers import barrier_race_labels  # noqa: E402
from skuld.features import FEATURE_COLS  # noqa: E402
from skuld.features_cs import add_cs_features  # noqa: E402
from skuld.metrics import brier, ece, log_loss_metric, roc_auc  # noqa: E402
from skuld.models.common import make_X  # noqa: E402
from skuld.panel import load_panel  # noqa: E402
from skuld.splits import FOLDS, inner_val_split, split_panel  # noqa: E402

N_TRIALS = 187
SR_SD_EMP = 0.0454
HL, Q = 5.0, 0.15


def _load_mod():
    spec = importlib.util.spec_from_file_location("exp_portfolio_v2", ROOT / "scripts" / "exp_portfolio_v2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MOD = _load_mod()

PARAMS = dict(num_leaves=63, learning_rate=0.05, n_estimators=600, min_child_samples=200,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, verbose=-1)


def load_work_panel(root: Path, horizons: list[int]) -> pd.DataFrame:
    cols = ["ts", "code", "cls", "ix", "open", "high", "low", "close", "volume", "rv_20"] + list(FEATURE_COLS)
    cols += [f"tb_h{h}" for h in horizons]
    p = load_panel("1d", columns=list(dict.fromkeys(cols)))
    p["ts"] = pd.to_datetime(p["ts"], utc=True).dt.as_unit("ns")
    p = p.sort_values(["code", "ix"]).reset_index(drop=True)
    p = add_cs_features(p)
    return p


def add_barrier_cols(panel: pd.DataFrame, h: int, k: float, cost_floor: dict) -> pd.DataFrame:
    n = len(panel)
    side = np.full(n, np.nan)
    tau = np.full(n, np.nan)
    b = np.full(n, np.nan)
    lp = np.full(n, np.nan)
    sp = np.full(n, np.nan)
    for code, idx in panel.groupby("code", sort=False).indices.items():
        g = panel.iloc[idx]
        out = barrier_race_labels(g, h=h, k=k, vol_window=20, cost_floor=float(cost_floor.get(code, 0.0)))
        side[idx] = out[f"br_side_h{h}"].to_numpy(dtype="float64", na_value=np.nan)
        tau[idx] = out[f"br_tau_h{h}"].to_numpy(dtype="float64", na_value=np.nan)
        b[idx] = out[f"br_b_h{h}"].to_numpy(dtype="float64")
        lp[idx] = out[f"br_long_h{h}"].to_numpy(dtype="float64")
        sp[idx] = out[f"br_short_h{h}"].to_numpy(dtype="float64")
    panel[f"br_side_h{h}"] = side
    panel[f"br_tau_h{h}"] = tau
    panel[f"br_b_h{h}"] = b
    panel[f"br_long_h{h}"] = lp
    panel[f"br_short_h{h}"] = sp
    return panel


def load_preds(root: Path, h: int, seed: int = 0) -> pd.DataFrame:
    frames = []
    for f in sorted((root / "out" / "preds" / "1d" / f"h{h}").glob(f"f*_s{seed}.parquet")):
        d = pd.read_parquet(f)
        d["fold"] = f.stem.split("_s")[0]
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    df["ts"] = pd.to_datetime(df["ts"], utc=True).dt.as_unit("ns")
    return df


def _logloss_multi(y: np.ndarray, P: np.ndarray) -> float:
    P = np.clip(P, 1e-12, 1.0)
    return float(-np.mean(np.log(P[np.arange(len(y)), y])))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="D:/SKULD")
    ap.add_argument("--horizons", nargs="+", type=int, default=[5, 20])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-tau", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    t0 = time.time()
    root = Path(args.root)

    sp = pd.read_csv(root / "data" / "spreads_pre2016.csv")
    spread_map = sp.set_index("code")["spread_bps_med"].astype(float)
    uni_codes = sorted(sp.loc[sp["spread_bps_med"] <= 15.0, "code"].unique())
    cost_floor = {c: float(spread_map.get(c, 0.0)) * 1e-4 for c in sp["code"].unique()}

    panel = load_work_panel(root, list(args.horizons))
    print(f"panel {len(panel)} rows, {panel['code'].nunique()} codes, load {round(time.time() - t0, 1)}s")

    out: dict = {"meta": {"root": str(root), "horizons": args.horizons, "seed": args.seed, "k": 1.0,
                          "n_trials": N_TRIALS, "universe": len(uni_codes),
                          "cost_floor": "pre-2016 median spread (log units)",
                          "trials_added": ["port_barrier_h5", "port_barrier_h20", "ts_rule_h5_theta0.1",
                                           "ts_rule_h20_theta0.1"]},
                 "labels": {}, "race": {}, "tau": {}, "decision": {}}

    panel_dir = root / "data" / "panel" / "1d"

    for h in args.horizons:
        t1 = time.time()
        panel = add_barrier_cols(panel, h, 1.0, cost_floor)
        # consistency with phase-1 tb labels
        tb = panel[f"tb_h{h}"].astype("float64")
        both = panel[f"br_side_h{h}"].notna() & tb.notna()
        agree = float((panel.loc[both, f"br_side_h{h}"] == tb[both]).mean())
        out["labels"][f"h{h}"] = {"n_valid": int(panel[f"br_side_h{h}"].notna().sum()), "tb_agreement": agree}
        print(f"h={h} labels: valid {int(both.sum())} tb agreement {agree:.4f}")

        # ---------- race evaluation from the existing phase-1 tb probabilities ----------
        pr = load_preds(root, h, args.seed)
        cols = ["ts", "code", "cls", "ix", "scale", "p_tb_bear", "p_tb_hold", "p_tb_bull"]
        pr = pr[cols + [c for c in pr.columns if c in ("fold",)]] if "fold" in pr.columns else pr[cols]
        pr = pr.merge(panel[["ts", "code", f"br_side_h{h}", f"br_tau_h{h}", f"br_b_h{h}",
                             f"br_long_h{h}", f"br_short_h{h}"]], on=["ts", "code"], how="left")
        s = pr[f"br_side_h{h}"].to_numpy(dtype="float64")
        dec = np.isin(s, [1.0, -1.0])
        y = (s[dec] == 1.0).astype(float)
        pb = pr.loc[dec, "p_tb_bull"].to_numpy(dtype="float64")
        prb = pr.loc[dec, "p_tb_bear"].to_numpy(dtype="float64")
        p_up = pb / np.clip(pb + prb, 1e-12, None)
        base = float(y.mean())
        # reliability table (10 bins)
        bins = np.clip((p_up * 10).astype(int), 0, 9)
        rel = []
        for b_ in range(10):
            m = bins == b_
            if m.sum() > 0:
                rel.append({"bin": b_, "n": int(m.sum()), "p_mean": float(p_up[m].mean()), "y_mean": float(y[m].mean())})
        race = {
            "n": int(len(pr)), "n_decided": int(dec.sum()), "share_decided": float(dec.mean()),
            "base_rate_up": base,
            "logloss": log_loss_metric(y, p_up), "logloss_base": log_loss_metric(y, np.full_like(y, base)),
            "brier": brier(y, p_up), "brier_base": brier(y, np.full_like(y, base)),
            "brier_skill": float(1.0 - brier(y, p_up) / brier(y, np.full_like(y, base))),
            "auc": roc_auc(y, p_up), "ece": ece(y, p_up), "reliability": rel,
        }
        # multiclass logloss vs prior baseline (pooled priors)
        y3 = np.where(s == 0, 0, np.where(s == 1, 1, np.where(s == -1, 2, -1)))
        m3 = y3 >= 0
        P = pr.loc[m3, ["p_tb_hold", "p_tb_bull", "p_tb_bear"]].to_numpy(dtype="float64")
        P = P / np.clip(P.sum(axis=1, keepdims=True), 1e-12, None)
        y3i = y3[m3].astype(int)
        prior = np.bincount(y3i, minlength=3) / len(y3i)
        P0 = np.tile(prior, (len(y3i), 1))
        race["multi_logloss"] = _logloss_multi(y3i, P)
        race["multi_logloss_prior"] = _logloss_multi(y3i, P0)
        race["share_none"] = float((s == 0).mean())
        race["share_ambiguous"] = float((s == -2).mean())
        out["race"][f"h{h}"] = race
        print(f"h={h} race: decided {dec.mean():.3f} base {base:.3f} ll {race['logloss']:.4f} vs {race['logloss_base']:.4f}"
              f" AUC {race['auc']:.4f} BSS {race['brier_skill']:+.4f} ECE {race['ece']:.4f}"
              f" | multi {race['multi_logloss']:.4f} vs prior {race['multi_logloss_prior']:.4f}")

        # ---------- time-to-hit stats ----------
        tau = pr[f"br_tau_h{h}"].to_numpy(dtype="float64")
        tt = {
            "tau_mean_decided": float(np.nanmean(tau[dec])),
            "tau_median_decided": float(np.nanmedian(tau[dec])),
            "tau_mean_up": float(np.nanmean(tau[s == 1.0])), "tau_mean_down": float(np.nanmean(tau[s == -1.0])),
            "p_tau_le_1_of_decided": float(np.mean(tau[dec] <= 1)) if dec.any() else None,
            "p_tau_le_2_of_decided": float(np.mean(tau[dec] <= 2)) if dec.any() else None,
        }
        out["tau"][f"h{h}"] = {"stats": tt}

        # ---------- time-to-hit model (LightGBM Huber on purged folds) ----------
        if not args.no_tau:
            mae_list, mae_base_list, n_eval = [], [], 0
            for fold in FOLDS["1d"]:
                tr, te = split_panel(panel, fold, h)
                tr = tr[tr[f"br_side_h{h}"].isin([1.0, -1.0]) & np.isfinite(tr[f"br_tau_h{h}"])]
                te = te[te[f"br_side_h{h}"].isin([1.0, -1.0]) & np.isfinite(te[f"br_tau_h{h}"])]
                if len(tr) < 1000 or len(te) < 100:
                    continue
                fit, val = inner_val_split(tr, 0.15)
                import lightgbm as lgb
                m = lgb.LGBMRegressor(**dict(PARAMS, objective="huber", random_state=args.seed, n_jobs=args.jobs))
                m.fit(make_X(fit), fit[f"br_tau_h{h}"].to_numpy("float64"),
                      eval_set=[(make_X(val), val[f"br_tau_h{h}"].to_numpy("float64"))],
                      eval_metric="l2", callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)])
                pred = m.predict(make_X(te))
                ytau = te[f"br_tau_h{h}"].to_numpy("float64")
                const = float(tr[f"br_tau_h{h}"].mean())
                mae_list.append(float(np.mean(np.abs(pred - ytau))))
                mae_base_list.append(float(np.mean(np.abs(const - ytau))))
                n_eval += len(te)
            if mae_list:
                out["tau"][f"h{h}"]["model"] = {"n_eval": n_eval, "mae": float(np.mean(mae_list)),
                                                "mae_const_baseline": float(np.mean(mae_base_list)),
                                                "mae_skill_pct": float(100 * (1 - np.mean(mae_list) / np.mean(mae_base_list)))}
                print(f"h={h} tau model: MAE {np.mean(mae_list):.3f} vs const {np.mean(mae_base_list):.3f}"
                      f" ({100 * (1 - np.mean(mae_list) / np.mean(mae_base_list)):+.1f} %) on {n_eval} rows")

        # ---------- decision layer: barrier-exit portfolio + ts rule ----------
        pr["score"] = pr["p_tb_bull"].to_numpy("float64") - pr["p_tb_bear"].to_numpy("float64")
        pr["score_n"] = pr["p_tb_bull"].to_numpy("float64") / np.clip(
            pr["p_tb_bull"].to_numpy("float64") + pr["p_tb_bear"].to_numpy("float64"), 1e-12, None) - 0.5
        x = pr[pr["code"].isin(uni_codes)].copy()
        x = x[np.isfinite(x["score"].to_numpy("float64"))]
        dates = evalp.weekday_dates(x["ts"])
        reb = evalp.rebalance_dates(dates, h)
        xr = x[x["ts"].isin(set(reb))].copy()
        beta_df = evalp.estimate_daily_betas(panel_dir, uni_codes, reb, lookback=250, min_obs=60, beta_clip=0.1)
        w = MOD.weights_projected(xr, "score", beta_df, "proj_beta_cls", q=Q)
        # P&L with barrier-exit payoffs
        ww = w.sort_values(["code", "ts"]).copy()
        ww["ts_next"] = ww.groupby("code", observed=True)["ts"].shift(-1)
        w_prev = ww.loc[ww["ts_next"].notna(), ["code", "ts_next", "w"]].rename(columns={"ts_next": "ts", "w": "w_prev"})
        lab = panel[["ts", "code", f"br_long_h{h}", f"br_short_h{h}", f"br_tau_h{h}", f"br_side_h{h}"]].rename(
            columns={f"br_long_h{h}": "long_pay", f"br_short_h{h}": "short_pay",
                     f"br_tau_h{h}": "tau", f"br_side_h{h}": "side"})
        m = ww.merge(lab, on=["ts", "code"], how="inner").merge(w_prev, on=["code", "ts"], how="left")
        m["w_prev"] = m["w_prev"].fillna(0.0)
        m["turn"] = (m["w"] - m["w_prev"]).abs()
        m["spread_bps"] = m["code"].map(spread_map).fillna(float(spread_map.median()))
        m["cost"] = m["turn"] * 0.5 * m["spread_bps"] * 1e-4
        m["gross"] = np.where(m["w"] > 0, m["w"] * m["long_pay"], m["w"] * m["short_pay"])
        m["net"] = m["gross"] - m["cost"]
        pnl_b = m.groupby("ts")["net"].sum().sort_index()
        stats_b = evalp.summarize(pnl_b, m, h=h, n_trials=N_TRIALS, sr_sd=SR_SD_EMP)
        # close-to-close comparison on the same weights
        pret = evalp.period_returns(panel_dir, uni_codes, reb)
        pnl_c, det_c = evalp.run_weight_portfolio(w, pret, spreads=spread_map)
        stats_c = evalp.summarize(pnl_c, det_c, h=h, n_trials=N_TRIALS, sr_sd=SR_SD_EMP)
        # time-series threshold rule (equal-weight, barrier exits, theta=0.1 on p_bull - p_bear)
        for theta in (0.05, 0.10, 0.20):
            rows = []
            for ts, g in xr.groupby("ts"):
                gl = g[g["score"] > theta]
                gs = g[g["score"] < -theta]
                if len(gl) == 0 and len(gs) == 0:
                    continue
                lg = gl.merge(lab[lab["ts"] == ts], on=["ts", "code"], how="left")
                sh = gs.merge(lab[lab["ts"] == ts], on=["ts", "code"], how="left")
                med = float(spread_map.median())
                ret = 0.0
                npos = 0
                if len(lg):
                    c = 0.5 * pd.to_numeric(lg["code"].map(spread_map), errors="coerce").fillna(med) * 1e-4
                    ret += float((lg["long_pay"] - c).sum()); npos += len(lg)
                if len(sh):
                    cs = 0.5 * pd.to_numeric(sh["code"].map(spread_map), errors="coerce").fillna(med) * 1e-4
                    ret += float((sh["short_pay"] - cs).sum()); npos += len(sh)
                rows.append({"ts": ts, "ret": ret / max(npos, 1), "n": npos})
            if rows:
                r = pd.DataFrame(rows).set_index("ts")["ret"].sort_index()
                sdv = float(r.std(ddof=1))
                out["decision"].setdefault(f"h{h}", {})[f"ts_rule_theta{theta}"] = {
                    "n_periods": int(len(r)), "mean_ret": float(r.mean()),
                    "sharpe": float(r.mean() / sdv * np.sqrt(252.0 / h)) if sdv > 0 else None,
                    "avg_positions": float(pd.DataFrame(rows)["n"].mean()),
                }
        out["decision"].setdefault(f"h{h}", {})["port_barrier_exit"] = {
            k: stats_b.get(k) for k in ("n_periods", "sharpe", "t_hac", "ann_ret", "ann_vol", "maxdd",
                                        "turnover", "dsr_counted", "sharpe_ci95", "fold_sharpe")}
        out["decision"][f"h{h}"]["port_close_to_close"] = {
            k: stats_c.get(k) for k in ("n_periods", "sharpe", "t_hac", "ann_ret", "ann_vol", "maxdd",
                                        "turnover", "dsr_counted", "sharpe_ci95", "fold_sharpe")}
        print(f"h={h} decision: barrier-exit SR {stats_b['sharpe']:+.3f} (t {stats_b['t_hac']:+.2f}, DD {100 * stats_b['maxdd']:.1f}%)"
              f" | c2c SR {stats_c['sharpe']:+.3f} (t {stats_c['t_hac']:+.2f}) | ts-rule@0.1"
              f" SR {out['decision'][f'h{h}'].get('ts_rule_theta0.1', {}).get('sharpe', float('nan')):+.2f}")
        print(f"   [{round(time.time() - t1, 1)}s for h={h}]")

    out["_elapsed_s"] = round(time.time() - t0, 1)
    outp = Path(args.out) if args.out else ROOT / "reports" / "exp_barrier_v2.json"
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, indent=1, default=str))
    print("wrote", outp, f"({out['_elapsed_s']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
