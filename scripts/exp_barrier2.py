"""Module D2 — barrier race on the σ_combo scale, calibrated race probability, P1 barrier-exit P&L.

For h in {5, 20}, purged folds 2016-2026, 93 instruments:

  1. Barriers ±k·σ_combo_h (k=1.0) : σ_combo is the HAR × GJR h-day sigma of the fold's test rows
     (same code path as scripts/exp_distrib_v3.py), cost floor = pre-2016 median spread (log units).
     Race labels from skuld.barriers.barrier_race_from_barrier (side, tau, long/short payoffs).
  2. Race probability P(upper first | decided) from the phase-1 triple-barrier probabilities
     p_tb_bull/(p_tb_bull+p_tb_bear): raw vs isotonic vs Platt, both fitted on the PREVIOUS
     calendar year's out-of-sample decided rows only (roll-forward). Metrics: log-loss, Brier,
     Brier skill vs base rate, AUC, ECE.
  3. Decision: wave-C P1 weights (mu_z_cs composite rank, EMA 5, projected beta+class, q=0.15,
     universe 59 pre-2016 names) scored with BARRIER-EXIT payoffs on the σ_combo barriers, net of
     costs, clean harness; close-to-close on the same weights as reference. 2 new counted trials
     (P1 barrier-exit h5, h20) -> N = 191.

Writes reports/exp_barrier2.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from skuld import evalp  # noqa: E402
from skuld.barriers import barrier_race_from_barrier  # noqa: E402
from skuld.metrics import brier, ece, log_loss_metric, roc_auc  # noqa: E402
from skuld.panel import load_panel  # noqa: E402
from skuld.volmodels import forward_variance  # noqa: E402
import exp_distrib_v3 as ED  # noqa: E402
import exp_cs_seed1 as CS1  # noqa: E402

N_TRIALS = 191
SR_SD_EMP = 0.0454
Q = 0.15
HL = 5.0


def _load(h: int) -> pd.DataFrame:
    cols = ["ts", "code", "cls", "ix", "high", "low", "close", "ret_1", "rv_5", "rv_10", "rv_20",
            "rv_60", "parkinson_20", "garman_klass_20", "atr_14_pct", f"r_h{h}"]
    p = load_panel("1d", columns=list(dict.fromkeys(cols)))
    p["ts"] = pd.to_datetime(p["ts"], utc=True).dt.as_unit("ns")
    return p.sort_values(["code", "ix"]).reset_index(drop=True)


def _load_tb(root: Path, h: int) -> pd.DataFrame:
    fr = []
    for f in sorted((root / "out" / "preds_v2" / "1d" / f"h{h}").glob("f*_s0.parquet")):
        d = pd.read_parquet(f, columns=["ts", "code", "p_tb_bull", "p_tb_bear"])
        fr.append(d)
    out = pd.concat(fr, ignore_index=True)
    out["ts"] = pd.to_datetime(out["ts"], utc=True).dt.as_unit("ns")
    return out


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _race_metrics(y, p) -> dict:
    base = float(np.mean(y))
    return {"n": int(len(y)), "base": base, "logloss": float(log_loss_metric(y, p)),
            "logloss_base": float(log_loss_metric(y, np.full_like(y, base))),
            "brier": float(brier(y, p)), "brier_base": float(brier(y, np.full_like(y, base))),
            "brier_skill": float(1 - brier(y, p) / brier(y, np.full_like(y, base))),
            "auc": float(roc_auc(y, p)), "ece": float(ece(y, p))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="D:/SKULD")
    ap.add_argument("--horizons", nargs="+", type=int, default=[5, 20])
    ap.add_argument("--k", type=float, default=1.0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    t0 = time.time()
    root = Path(args.root)

    sp = pd.read_csv(root / "data" / "spreads_pre2016.csv")
    spreads = sp.set_index("code")["spread_bps_med"].astype(float)
    codes = sorted(sp.loc[sp["spread_bps_med"] <= 15.0, "code"].unique())
    floor_map = (spreads * 1e-4).to_dict()
    panel_dir = root / "data" / "panel" / "1d"

    res = {"meta": {"root": str(root), "horizons": args.horizons, "k": args.k, "n_trials": N_TRIALS,
                    "universe": len(codes), "calib": "previous calendar year OOS decided rows",
                    "trials_added": ["P1_barrier_exit_sigma_combo_h5", "P1_barrier_exit_sigma_combo_h20"],
                    "counted_tr": 0}, "horizons": {}}

    # wave-C P1 frame (seed 0) and harness (identical to exp_cs_seed1)
    d0 = CS1.raw_scores(CS1.build_frame(root, root / "out" / "preds_v2" / "1d", 0))
    s0 = CS1.with_ema(d0, "raw_cs", "P1", HL)
    H = CS1.Harness(root, codes, spreads, panel_dir)

    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression

    for h in args.horizons:
        t1 = time.time()
        panel = _load(h)
        fwd = np.full(len(panel), np.nan)
        for _, idx in panel.groupby("code", sort=False).indices.items():
            fwd[idx] = forward_variance(panel["close"].to_numpy("float64")[idx], h)
        panel["fwd"] = fwd
        all_codes = sorted(panel["code"].unique())
        parts = [ED._forecast_fold(panel, fold, h, all_codes) for fold in ED.FOLDS["1d"]]
        ev = pd.concat(parts, ignore_index=True)
        sig = np.sqrt(h * np.sqrt(np.maximum(ev["har_var"].to_numpy("float64"), 1e-18)
                                  * np.maximum(ev["sig_mult"].to_numpy("float64") ** 2 / h, 1e-18)))
        smap = pd.DataFrame({"ts": ev["ts"].to_numpy(), "code": ev["code"].to_numpy(), "sigc": sig})
        panel = panel.merge(smap, on=["ts", "code"], how="left").sort_values(["code", "ix"]).reset_index(drop=True)

        # ---- barrier labels on the σ_combo scale ----
        n = len(panel)
        side = np.full(n, np.nan); tau = np.full(n, np.nan); lp = np.full(n, np.nan); spay = np.full(n, np.nan); bb = np.full(n, np.nan)
        sigc = panel["sigc"].to_numpy("float64")
        for code, idx in panel.groupby("code", sort=False).indices.items():
            b = np.maximum(float(args.k) * sigc[idx], float(floor_map.get(code, 0.0)))
            out = barrier_race_from_barrier(panel.iloc[idx], h, b)
            side[idx] = out[f"br_side_h{h}"].to_numpy(dtype="float64", na_value=np.nan)
            tau[idx] = out[f"br_tau_h{h}"].to_numpy(dtype="float64", na_value=np.nan)
            bb[idx] = out[f"br_b_h{h}"].to_numpy(dtype="float64")
            lp[idx] = out[f"br_long_h{h}"].to_numpy(dtype="float64")
            spay[idx] = out[f"br_short_h{h}"].to_numpy(dtype="float64")
        panel["br_side"], panel["br_tau"], panel["br_b"] = side, tau, bb
        panel["br_long"], panel["br_short"] = lp, spay

        valid = np.isfinite(side)
        out = {"labels": {"n_valid": int(valid.sum()),
                          "share_decided": float(np.isin(side[valid], [1.0, -1.0]).mean()),
                          "share_none": float((side[valid] == 0.0).mean()),
                          "share_ambiguous": float((side[valid] == -2.0).mean()),
                          "tau_mean_decided": float(np.nanmean(tau[valid & np.isin(side, [1.0, -1.0])]))}}
        # ---- race probability (TB probs, roll-forward calibrated) ----
        tb = _load_tb(root, h)
        m = panel.merge(tb, on=["ts", "code"], how="left")
        p = (m["p_tb_bull"].to_numpy("float64")
             / np.clip(m["p_tb_bull"].to_numpy("float64") + m["p_tb_bear"].to_numpy("float64"), 1e-12, None))
        dec = np.isin(side, [1.0, -1.0]) & np.isfinite(p)
        y = (side == 1.0).astype(float)
        years = m["ts"].dt.year.to_numpy()
        p_iso = np.full(len(m), np.nan); p_platt = np.full(len(m), np.nan)
        for Y in sorted(set(years.tolist())):
            cal = (years == (Y - 1)) & dec
            cur = (years == Y) & dec
            if cal.sum() < 200 or cur.sum() == 0:
                continue
            iso = IsotonicRegression(out_of_bounds="clip").fit(p[cal], y[cal])
            p_iso[cur] = iso.predict(p[cur])
            lr = LogisticRegression(C=1.0).fit(_logit(p[cal])[:, None], y[cal].astype(int))
            p_platt[cur] = lr.predict_proba(_logit(p[cur])[:, None])[:, 1]
        ok = dec & np.isfinite(p_iso) & np.isfinite(p_platt)
        out["race"] = {"raw": _race_metrics(y[ok], p[ok]), "isotonic": _race_metrics(y[ok], p_iso[ok]),
                       "platt": _race_metrics(y[ok], p_platt[ok]), "share_calibrated": float(ok.sum() / max(dec.sum(), 1))}

        # ---- decision: P1 weights with barrier-exit payoffs ----
        x = s0[s0["code"].isin(codes)].copy()
        x["score"] = x["score_P1"]
        x = x[np.isfinite(x["score"].to_numpy(dtype=float))].copy()
        dts = evalp.weekday_dates(x["ts"])
        reb, pret = H.pret(h, dts)
        xr = x[x["ts"].isin(set(reb))].copy()
        beta_df = H.betas(h, dts)
        w = CS1._MOD.weights_projected(xr, "score", beta_df, "proj_beta_cls", q=Q)
        ww = w.sort_values(["code", "ts"]).copy()
        ww["ts_next"] = ww.groupby("code", observed=True)["ts"].shift(-1)
        w_prev = (ww.loc[ww["ts_next"].notna(), ["code", "ts_next", "w"]]
                  .rename(columns={"ts_next": "ts", "w": "w_prev"}))
        lab = panel[["ts", "code", "br_long", "br_short", "br_tau"]].rename(
            columns={"br_long": "long_pay", "br_short": "short_pay", "br_tau": "tau"})
        mm = ww.merge(lab, on=["ts", "code"], how="inner").merge(w_prev, on=["code", "ts"], how="left")
        mm["w_prev"] = mm["w_prev"].fillna(0.0)
        mm["turn"] = (mm["w"] - mm["w_prev"]).abs()
        mm["spread_bps"] = mm["code"].map(spreads).fillna(float(spreads.median())).astype(float)
        mm["cost"] = mm["turn"] * 0.5 * mm["spread_bps"] * 1e-4
        mm["gross"] = np.where(mm["w"] > 0, mm["w"] * mm["long_pay"], mm["w"] * mm["short_pay"])
        mm["net"] = mm["gross"] - mm["cost"]
        pnl_b = mm.groupby("ts")["net"].sum().sort_index()
        st_b = evalp.summarize(pnl_b, mm, h=h, n_trials=N_TRIALS, sr_sd=SR_SD_EMP)
        pnl_c, det_c = evalp.run_weight_portfolio(w, pret, spreads=spreads)
        st_c = evalp.summarize(pnl_c, det_c, h=h, n_trials=None)
        keep = ("n_periods", "sharpe", "t_hac", "ann_ret", "ann_vol", "maxdd", "turnover", "dsr_counted",
                "sharpe_ci95", "fold_sharpe")
        out["decision"] = {
            "p1_barrier_exit": {k: st_b.get(k) for k in keep},
            "p1_close_to_close": {k: st_c.get(k) for k in keep},
            "n_weight_rows": int(len(w)), "n_weight_dates": int(w["ts"].nunique()),
            "tau_in_pnl_mean": float(mm["tau"].mean()),
        }
        out["elapsed_s"] = round(time.time() - t1, 1)
        res["horizons"][f"h{h}"] = out
        r = out["race"]["raw"]; ri = out["race"]["isotonic"]; rp = out["race"]["platt"]
        print(f"\n=== h={h} (n={out['labels']['n_valid']}, decided {out['labels']['share_decided']:.3f}, "
              f"ambig {out['labels']['share_ambiguous']:.3f}) ===")
        print(f" race raw      : ll {r['logloss']:.4f} brier {r['brier']:.4f} BSS {r['brier_skill']:+.4f} AUC {r['auc']:.4f} ECE {r['ece']:.4f}")
        print(f" race isotonic : ll {ri['logloss']:.4f} brier {ri['brier']:.4f} BSS {ri['brier_skill']:+.4f} AUC {ri['auc']:.4f} ECE {ri['ece']:.4f}")
        print(f" race platt    : ll {rp['logloss']:.4f} brier {rp['brier']:.4f} BSS {rp['brier_skill']:+.4f} AUC {rp['auc']:.4f} ECE {rp['ece']:.4f}")
        print(f" P1 barrier-exit: SR {st_b['sharpe']:+.3f} t {st_b['t_hac']:+.2f} DD {100 * st_b['maxdd']:.1f}% "
              f"DSR {st_b['dsr_counted']:.3f} | c2c SR {st_c['sharpe']:+.3f} t {st_c['t_hac']:+.2f}")
        print(f"   [{out['elapsed_s']}s]")

    res["_elapsed_s"] = round(time.time() - t0, 1)
    outp = Path(args.out) if args.out else ROOT / "reports" / "exp_barrier2.json"
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(res, indent=1, default=str))
    print("wrote", outp, f"({res['_elapsed_s']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
