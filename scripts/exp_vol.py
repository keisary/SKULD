"""Module A (wave A1): volatility models — HAR-RV, GJR-GARCH(1,1)-t, term structure, combos.

Per fold (purged, 5 folds) and horizon h in {5, 20}, on the 1d panel (93 instruments):

  rv20      : rv_20^2 (the current scale used by the heads)
  har       : OLS on log forward variance with har_design covariates (fit on fold train only)
  gjr_naive : GJR-GARCH(1,1)-t one-step sigma scaled by sqrt(h)
  gjr_multi : analytic mean-reverting h-day aggregated sigma from the GJR fit
  combo     : geometric mean of har and gjr_multi (daily variance space)
  combo_naive : geometric mean of har and gjr_naive
  gk, park  : Garman-Klass / Parkinson variance estimators (context baselines)

Metrics on the test rows: QLIKE of the daily forward variance, log-MSE, Mincer-Zarnowitz slope/R2,
and distributional CRPS / coverage90 of r_h with t(5) quantiles scaled by sigma_h = sqrt(h * var),
raw and after a global scale calibration of the quantile grid on the evaluation rows.

Writes reports/exp_vol_v2.json and prints a summary table.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from skuld.calib import scale_calibrator  # noqa: E402
from skuld.metrics import coverage, crps_from_samples  # noqa: E402
from skuld.panel import load_panel  # noqa: E402
from skuld.splits import FOLDS, split_panel, _ts  # noqa: E402
from skuld.volmodels import (fit_ols, forward_variance, gjr_horizon_sigma, gjr_sigma_path,  # noqa: E402
                             har_design)

LEVELS = [0.05, 0.25, 0.5, 0.75, 0.95]
NU_FIXED = 5.0
T5 = st.t.ppf(np.array(LEVELS), df=NU_FIXED) / math.sqrt(NU_FIXED / (NU_FIXED - 2.0))


def load_panel_cols(h: int) -> pd.DataFrame:
    cols = ["ts", "code", "ix", "close", "ret_1", "rv_5", "rv_10", "rv_20", "rv_60",
            "parkinson_20", "garman_klass_20", "atr_14_pct", f"r_h{h}"]
    p = load_panel("1d", columns=cols)
    p["ts"] = pd.to_datetime(p["ts"], utc=True).dt.as_unit("ns")
    return p.sort_values(["code", "ix"]).reset_index(drop=True)


def add_fwd_var(panel: pd.DataFrame, h: int) -> pd.DataFrame:
    fwd = np.full(len(panel), np.nan)
    for _, idx in panel.groupby("code", sort=False).indices.items():
        fwd[idx] = forward_variance(panel["close"].to_numpy("float64")[idx], h)
    panel[f"fwd_var_h{h}"] = fwd
    return panel


def qlike(y: np.ndarray, f: np.ndarray) -> float:
    y = np.asarray(y, "float64"); f = np.asarray(f, "float64")
    ok = np.isfinite(y) & np.isfinite(f) & (y > 0) & (f > 0)
    if ok.sum() == 0:
        return float("nan")
    r = y[ok] / f[ok]
    return float(np.mean(r - np.log(r) - 1.0))


def log_mse(y: np.ndarray, f: np.ndarray) -> float:
    y = np.asarray(y, "float64"); f = np.asarray(f, "float64")
    ok = np.isfinite(y) & np.isfinite(f) & (y > 0) & (f > 0)
    return float(np.mean((np.log(y[ok]) - np.log(f[ok])) ** 2)) if ok.sum() else float("nan")


def mz(y: np.ndarray, f: np.ndarray) -> tuple[float, float]:
    """Mincer-Zarnowitz regression y = a + b f: returns (slope, R2)."""
    ok = np.isfinite(y) & np.isfinite(f)
    if ok.sum() < 10:
        return float("nan"), float("nan")
    x = f[ok]; yy = y[ok]
    b, a = np.polyfit(x, yy, 1)
    pred = a + b * x
    r2 = 1.0 - np.sum((yy - pred) ** 2) / max(np.sum((yy - yy.mean()) ** 2), 1e-18)
    return float(b), float(r2)


def dist_metrics(r: np.ndarray, sig_h: np.ndarray) -> dict:
    """CRPS / coverage90 of t(5) quantiles scaled by sig_h, raw and after global scale calibration."""
    ok = np.isfinite(r) & np.isfinite(sig_h) & (sig_h > 0)
    rr = r[ok]; sh = sig_h[ok]
    Q = sh[:, None] * T5[None, :]
    u = (np.arange(201) + 0.5) / 201.0
    zq = st.t.ppf(u, df=NU_FIXED) / math.sqrt(NU_FIXED / (NU_FIXED - 2.0))
    smp = sh[:, None] * zq[None, :]
    out = {
        "crps_raw": float(crps_from_samples(rr, smp)),
        "cov90_raw": float(coverage(rr, Q[:, 0], Q[:, -1])),
        "width90_raw": float(np.mean(Q[:, -1] - Q[:, 0])),
    }
    s = float(scale_calibrator(Q, LEVELS, rr, s_min=0.5, s_max=2.0))
    Qc = s * Q
    smpc = s * smp
    out.update({"scale_cal": s, "crps_cal": float(crps_from_samples(rr, smpc)),
                "cov90_cal": float(coverage(rr, Qc[:, 0], Qc[:, -1]))})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="D:/SKULD")
    ap.add_argument("--horizons", nargs="+", type=int, default=[5, 20])
    ap.add_argument("--max-codes", type=int, default=0, help="limit codes (debug)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    t0 = time.time()
    root = Path(args.root)

    out: dict = {"meta": {"root": str(root), "horizons": args.horizons, "nu_fixed": NU_FIXED,
                          "models": ["rv20", "har", "gjr_naive", "gjr_multi", "combo", "combo_naive", "gk", "park"]},
                 "horizons": {}}

    for h in args.horizons:
        t1 = time.time()
        panel = load_panel_cols(h)
        panel = add_fwd_var(panel, h)
        codes = sorted(panel["code"].unique())
        if args.max_codes:
            codes = codes[: args.max_codes]
            panel = panel[panel["code"].isin(codes)].reset_index(drop=True)

        ev_parts = []
        har_models = {}
        gjr_fail = 0
        gjr_total = 0
        for fold in FOLDS["1d"]:
            tr, te = split_panel(panel, fold, h)
            tr = tr[np.isfinite(tr[f"fwd_var_h{h}"].to_numpy("float64"))]
            # ---- HAR: log forward variance OLS on fold train ----
            Xtr = har_design(tr)
            ytr = np.log(tr[f"fwd_var_h{h}"].to_numpy("float64"))
            coef = fit_ols(Xtr.to_numpy("float64"), ytr)
            har_models[fold.name] = {"coef": [float(c) for c in coef], "n_train": int(len(tr))}
            Xte = har_design(te)
            pred_log = coef[0] + Xte.to_numpy("float64") @ coef[1:]
            te = te.copy()
            te["har_var"] = np.exp(pred_log)

            # ---- GJR per code: fit on train returns, filter through test window ----
            t_end = _ts(fold.train_end)
            t_lo = _ts(fold.test_start)
            t_hi = _ts(fold.test_end) + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)
            ts_ns = te["ts"].astype("int64").to_numpy()
            gjr_sig1 = np.full(len(te), np.nan)
            gjr_mult = np.full(len(te), np.nan)
            gjr_nu = np.full(len(te), np.nan)
            pos_by_code = te.groupby("code", sort=False).indices
            for code, pos in pos_by_code.items():
                g = panel[panel["code"] == code]
                c = g["close"].to_numpy("float64")
                ts_c = g["ts"].astype("int64").to_numpy()
                lr = np.full(c.size, np.nan)
                lr[1:] = np.log(c[1:] / c[:-1])
                m_tr = (ts_c <= int(t_end.value)) & np.isfinite(lr)
                m_te = (ts_c >= int(t_lo.value)) & (ts_c <= int(t_hi.value))
                if int(m_tr.sum()) < 200:
                    continue  # instrument has no history in this fold's train window (late listing)
                gjr_total += 1
                sig, nu, om, al, ga, be = gjr_sigma_path(lr[m_tr], lr[m_te])
                tr_std = float(np.nanstd(lr[m_tr]))
                ok_gjr = (sig is not None and np.all(np.isfinite(sig)) and tr_std > 0
                          and float(np.median(sig)) > 0.05 * tr_std and float(np.median(sig)) < 5.0 * tr_std)
                if not ok_gjr:
                    gjr_fail += 1
                    sig = np.full(int(m_te.sum()), tr_std)
                    nu = 8.0
                    om, al, ga, be = 0.0, 0.0, 0.0, 0.999
                # align: te rows of this code are the test rows in the fold window (same order)
                sel = pos
                gjr_sig1[sel] = sig[: len(sel)]
                gjr_nu[sel] = nu
                gjr_mult[sel] = gjr_horizon_sigma(sig[: len(sel)], om, al, ga, be, h)
            te["gjr_sig1"] = gjr_sig1
            te["gjr_mult"] = gjr_mult
            te["gjr_nu"] = gjr_nu
            ev_parts.append(te)

        ev = pd.concat(ev_parts, ignore_index=True)
        ev = ev[np.isfinite(ev[f"fwd_var_h{h}"].to_numpy("float64"))].reset_index(drop=True)
        y = ev[f"fwd_var_h{h}"].to_numpy("float64")
        r = ev[f"r_h{h}"].to_numpy("float64")
        rv20_2 = ev["rv_20"].to_numpy("float64") ** 2
        gk_2 = ev["garman_klass_20"].to_numpy("float64") ** 2
        park_2 = ev["parkinson_20"].to_numpy("float64") ** 2
        har = ev["har_var"].to_numpy("float64")
        g_naive = ev["gjr_sig1"].to_numpy("float64") ** 2
        g_multi = ev["gjr_mult"].to_numpy("float64") ** 2 / float(h)
        combo = np.sqrt(np.maximum(har, 1e-18) * np.maximum(g_multi, 1e-18))
        combo_naive = np.sqrt(np.maximum(har, 1e-18) * np.maximum(g_naive, 1e-18))
        fc = {"rv20": rv20_2, "har": har, "gjr_naive": g_naive, "gjr_multi": g_multi,
              "combo": combo, "combo_naive": combo_naive, "gk": gk_2, "park": park_2}
        res = {"n": int(len(ev)), "gjr_fail_share": float(gjr_fail / max(gjr_total, 1)),
               "har_coef_by_fold": har_models, "models": {}}
        for name, f in fc.items():
            sl, r2 = mz(y, f)
            dm = dist_metrics(r, np.sqrt(h * f))
            res["models"][name] = {
                "qlike": qlike(y, f), "log_mse": log_mse(y, f), "mz_slope": sl, "mz_r2": r2, **dm,
            }
        res["elapsed_s"] = round(time.time() - t1, 1)
        out["horizons"][f"h{h}"] = res

        print(f"\n=== h={h} n={len(ev)} (gjr fail {gjr_fail}/{gjr_total}) ===")
        print(f"{'model':12s} {'QLIKE':>9s} {'logMSE':>9s} {'MZslope':>8s} {'MZ R2':>7s} {'CRPS':>9s} {'cov90':>7s} {'CRPScal':>9s} {'cov90cal':>8s} {'scale':>6s}")
        for name, m in res["models"].items():
            print(f"{name:12s} {m['qlike']:9.5f} {m['log_mse']:9.5f} {m['mz_slope']:8.3f} {m['mz_r2']:7.4f}"
                  f" {m['crps_raw']:9.6f} {m['cov90_raw']:7.4f} {m['crps_cal']:9.6f} {m['cov90_cal']:8.4f} {m['scale_cal']:6.3f}")
        print(f"  [{round(time.time() - t1, 1)}s for h={h}]")

    out["_elapsed_s"] = round(time.time() - t0, 1)
    outp = Path(args.out) if args.out else ROOT / "reports" / "exp_vol_v2.json"
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, indent=1, default=str))
    print("wrote", outp, f"({out['_elapsed_s']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
