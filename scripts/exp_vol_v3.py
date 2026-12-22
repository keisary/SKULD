"""Module A (wave W3a): fold-estimated combo weights, Duan smearing, HARQ.

Compares, for h in {5, 20}, same folds/rows as scripts/exp_vol.py:
  har           : HAR OLS on log forward variance (train only)
  gjr_multi     : GJR-GARCH(1,1)-t per instrument/fold, analytic h-day sigma
  combo50       : baseline sqrt(har * gjr_multi)  (arbitrary 50/50 geometric mean)
  combo_w       : log-variance combo log f = w*log f_har + (1-w)*log f_gjr, w in
                  {0, 0.05, ..., 1} chosen by log-MSE of log(fwd_var) on the fold TRAIN
                  (train GJR path = in-sample filtered sigma -> gjr_horizon_sigma)
  combo_w_smear : same with Duan smearing on HAR: exp(pred)*mean(exp(resid_train));
                  w re-estimated on train with the smeared HAR forecast
  harq          : HAR + quadratic terms log_rv5^2, log_rv20^2, log_rv60^2
  combo_harq_w  : weighted log-variance combo of harq and gjr_multi (w on train)
  har_smear     : diagnostic, HAR + Duan smearing alone

Metrics on test rows: QLIKE, log-MSE, Mincer-Zarnowitz slope/R2, CRPS/cov90 (raw and
scale-calibrated), identical to exp_vol.py. Writes reports/exp_vol_v3.json.
No new portfolio trial (N stays 191 in docs/TRIALS.md).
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
from skuld.volmodels import (fit_ols, forward_variance, gjr_horizon_sigma, gjr_sigma_path_full,  # noqa: E402
                             har_design)

LEVELS = [0.05, 0.25, 0.5, 0.75, 0.95]
NU_FIXED = 5.0
T5 = st.t.ppf(np.array(LEVELS), df=NU_FIXED) / math.sqrt(NU_FIXED / (NU_FIXED - 2.0))
W_GRID = np.round(np.arange(0.0, 1.0 + 1e-9, 0.05), 2)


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


def harq_design(df: pd.DataFrame) -> pd.DataFrame:
    """HAR design plus quadratic terms in log rv5, log rv20, log rv60."""
    base = har_design(df)
    out = base.copy()
    for c in ("log_rv5", "log_rv20", "log_rv60"):
        out[f"sq_{c}"] = base[c].to_numpy("float64") ** 2
    return out


def fit_grid_weight(log_y: np.ndarray, log_har: np.ndarray, log_gjr: np.ndarray) -> tuple[float, float]:
    """Grid w in {0, 0.05, ..., 1} minimising mean((log_y - (w*log_har+(1-w)*log_gjr))^2).

    Ties resolved toward the smallest w (np.argmin on the ordered grid). Returns (w, mse).
    """
    ok = np.isfinite(log_y) & np.isfinite(log_har) & np.isfinite(log_gjr)
    ly = log_y[ok]; lh = log_har[ok]; lg = log_gjr[ok]
    mses = np.array([float(np.mean((ly - (w * lh + (1.0 - w) * lg)) ** 2)) for w in W_GRID])
    k = int(np.argmin(mses))
    return float(W_GRID[k]), float(mses[k])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="D:/SKULD")
    ap.add_argument("--horizons", nargs="+", type=int, default=[5, 20])
    ap.add_argument("--max-codes", type=int, default=0, help="limit codes (debug)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    t0 = time.time()
    root = Path(args.root)

    out: dict = {"meta": {
        "root": str(root), "horizons": args.horizons, "nu_fixed": NU_FIXED,
        "weights_grid": [float(w) for w in W_GRID],
        "models": ["har", "har_smear", "gjr_multi", "combo50", "combo_w", "combo_w_smear",
                   "harq", "combo_harq_w"],
        "notes": ("w chosen per fold on the purged TRAIN only by log-MSE of log fwd_var; "
                  "train GJR forecast from in-sample filtered sigma (gjr_sigma_path_full); "
                  "smearing factor = mean(exp(train residual)); no new portfolio trial, N=191"),
    }, "horizons": {}}

    for h in args.horizons:
        t1 = time.time()
        panel = load_panel_cols(h)
        panel = add_fwd_var(panel, h)
        codes = sorted(panel["code"].unique())
        if args.max_codes:
            codes = codes[: args.max_codes]
            panel = panel[panel["code"].isin(codes)].reset_index(drop=True)

        ev_parts = []
        fold_info: dict[str, dict] = {}
        har_models = {}
        harq_models = {}
        gjr_fail = 0
        gjr_total = 0
        for fold in FOLDS["1d"]:
            tr, te = split_panel(panel, fold, h)
            tr = tr[np.isfinite(tr[f"fwd_var_h{h}"].to_numpy("float64"))].reset_index(drop=True)
            te = te.reset_index(drop=True)
            y_raw = tr[f"fwd_var_h{h}"].to_numpy("float64")
            ytr = np.where(y_raw > 0, np.log(np.where(y_raw > 0, y_raw, 1.0)), np.nan)

            # ---- HAR: log forward variance OLS on fold train ----
            Xtr = har_design(tr)
            coef = fit_ols(Xtr.to_numpy("float64"), ytr)
            pred_tr_log = coef[0] + Xtr.to_numpy("float64") @ coef[1:]
            resid_tr = ytr - pred_tr_log
            ok_s = np.isfinite(resid_tr)
            smear = float(np.mean(np.exp(resid_tr[ok_s]))) if ok_s.any() else 1.0
            har_models[fold.name] = {"coef": [float(c) for c in coef], "n_train": int(len(tr)),
                                     "smear_factor": smear}
            Xte = har_design(te)
            pred_log = coef[0] + Xte.to_numpy("float64") @ coef[1:]
            te = te.copy()
            te["har_var"] = np.exp(pred_log)
            te["har_smear_var"] = np.exp(pred_log) * smear
            # train forecasts in daily variance units (log space for weights)
            tr_log_har = pred_tr_log
            tr_log_har_smear = pred_tr_log + math.log(smear)

            # ---- HARQ: HAR + quadratic terms, OLS on train ----
            Xq_tr = harq_design(tr)
            coef_q = fit_ols(Xq_tr.to_numpy("float64"), ytr)
            pred_q_tr_log = coef_q[0] + Xq_tr.to_numpy("float64") @ coef_q[1:]
            harq_models[fold.name] = {"coef": [float(c) for c in coef_q], "n_train": int(len(tr))}
            Xq_te = harq_design(te)
            pred_q_log = coef_q[0] + Xq_te.to_numpy("float64") @ coef_q[1:]
            te["harq_var"] = np.exp(pred_q_log)

            # ---- GJR per code: fit on train returns, filter through test window ----
            # Also keep the in-sample train sigma path for fold-local weight estimation.
            t_end = _ts(fold.train_end)
            t_lo = _ts(fold.test_start)
            t_hi = _ts(fold.test_end) + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)
            gjr_sig1 = np.full(len(te), np.nan)
            gjr_mult = np.full(len(te), np.nan)
            tr_gjr_hsig = np.full(len(tr), np.nan)  # h-day aggregated sigma on train rows
            pos_by_code = te.groupby("code", sort=False).indices
            pos_tr_by_code = tr.groupby("code", sort=False).indices
            codes_loop = list(pos_by_code.keys())
            codes_loop += [c for c in pos_tr_by_code.keys() if c not in pos_by_code]
            for code in codes_loop:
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
                sig_tr, sig, nu, om, al, ga, be = gjr_sigma_path_full(lr[m_tr], lr[m_te])
                tr_std = float(np.nanstd(lr[m_tr]))
                ok_gjr = (sig is not None and sig_tr is not None
                          and np.all(np.isfinite(sig)) and np.all(np.isfinite(sig_tr))
                          and tr_std > 0
                          and float(np.median(sig)) > 0.05 * tr_std and float(np.median(sig)) < 5.0 * tr_std)
                if not ok_gjr:
                    gjr_fail += 1
                    sig = np.full(int(m_te.sum()), tr_std)
                    sig_tr = np.full(int(m_tr.sum()), tr_std)
                    nu = 8.0
                    om, al, ga, be = 0.0, 0.0, 0.0, 0.999
                if code in pos_by_code:
                    sel = pos_by_code[code]
                    gjr_sig1[sel] = sig[: len(sel)]
                    gjr_mult[sel] = gjr_horizon_sigma(sig[: len(sel)], om, al, ga, be, h)
                if code in pos_tr_by_code:
                    sel_tr = pos_tr_by_code[code]
                    hsig_tr = gjr_horizon_sigma(sig_tr, om, al, ga, be, h)
                    # align train rows (purged subset) to the train history positions by ix
                    ix_hist = g["ix"].to_numpy()[m_tr]
                    ix_rows = tr["ix"].to_numpy()[sel_tr]
                    loc = np.searchsorted(ix_hist, ix_rows)
                    inb = (loc < ix_hist.size)
                    loc_c = np.clip(loc, 0, ix_hist.size - 1)
                    good = inb & (ix_hist[loc_c] == ix_rows)
                    vals = np.full(len(sel_tr), np.nan)
                    vals[good] = hsig_tr[loc_c[good]]
                    tr_gjr_hsig[sel_tr] = vals
            te["gjr_sig1"] = gjr_sig1
            te["gjr_mult"] = gjr_mult
            te["gjr_nu"] = np.nan

            # ---- fold-local weights on train: daily variance forecasts, log space ----
            tr_log_gjr = 2.0 * np.log(np.maximum(tr_gjr_hsig, 1e-18)) - math.log(float(h))
            w_combo, mse_combo = fit_grid_weight(ytr, tr_log_har, tr_log_gjr)
            w_smear, mse_smear = fit_grid_weight(ytr, tr_log_har_smear, tr_log_gjr)
            w_harq, mse_harq = fit_grid_weight(ytr, pred_q_tr_log, tr_log_gjr)
            ws = {"combo_w": w_combo, "combo_w_smear": w_smear, "combo_harq_w": w_harq}
            te["w_fold"] = w_combo
            te["w_fold_smear"] = w_smear
            te["w_fold_harq"] = w_harq
            fold_info[fold.name] = {
                "weights": ws, "smear_factor": smear,
                "train_log_mse_at_w": {"combo_w": mse_combo, "combo_w_smear": mse_smear,
                                       "combo_harq_w": mse_harq},
                "n_train_weight": int((np.isfinite(ytr) & np.isfinite(tr_log_har) & np.isfinite(tr_log_gjr)
                                       & np.isfinite(pred_q_tr_log) & np.isfinite(tr_log_har_smear)).sum()),
                "n_train": int(len(tr)),
            }
            ev_parts.append(te)
            print(f"h={h} {fold.name}: w combo={w_combo:.2f} smear={w_smear:.2f} harq={w_harq:.2f} "
                  f"smear_factor={smear:.3f} (train n={fold_info[fold.name]['n_train_weight']})")

        ev = pd.concat(ev_parts, ignore_index=True)
        ev = ev[np.isfinite(ev[f"fwd_var_h{h}"].to_numpy("float64"))].reset_index(drop=True)
        y = ev[f"fwd_var_h{h}"].to_numpy("float64")
        r = ev[f"r_h{h}"].to_numpy("float64")
        har = ev["har_var"].to_numpy("float64")
        har_smear = ev["har_smear_var"].to_numpy("float64")
        harq = ev["harq_var"].to_numpy("float64")
        g_multi = ev["gjr_mult"].to_numpy("float64") ** 2 / float(h)
        lg = np.log(np.maximum(g_multi, 1e-18))

        def log_combo(a: np.ndarray, w_col: str) -> np.ndarray:
            la = np.log(np.maximum(a, 1e-18))
            w = ev[w_col].to_numpy("float64")
            return np.exp(w * la + (1.0 - w) * lg)

        combo50 = np.sqrt(np.maximum(har, 1e-18) * np.maximum(g_multi, 1e-18))
        combo_w = log_combo(har, "w_fold")
        combo_w_smear = log_combo(har_smear, "w_fold_smear")
        combo_harq_w = log_combo(harq, "w_fold_harq")

        fc = {"har": har, "har_smear": har_smear, "gjr_multi": g_multi, "combo50": combo50,
              "combo_w": combo_w, "combo_w_smear": combo_w_smear, "harq": harq,
              "combo_harq_w": combo_harq_w}
        res = {"n": int(len(ev)), "gjr_fail_share": float(gjr_fail / max(gjr_total, 1)),
               "weights_by_fold": fold_info,
               "har_coef_by_fold": har_models, "harq_coef_by_fold": harq_models,
               "models": {}}
        for name, f in fc.items():
            sl, r2 = mz(y, f)
            dm = dist_metrics(r, np.sqrt(h * f))
            res["models"][name] = {
                "qlike": qlike(y, f), "log_mse": log_mse(y, f), "mz_slope": sl, "mz_r2": r2, **dm,
            }
        res["elapsed_s"] = round(time.time() - t1, 1)
        out["horizons"][f"h{h}"] = res

        print(f"\n=== h={h} n={len(ev)} (gjr fail {gjr_fail}/{gjr_total}) ===")
        print(f"{'model':14s} {'QLIKE':>9s} {'logMSE':>9s} {'MZslope':>8s} {'MZ R2':>7s} "
              f"{'CRPS':>9s} {'cov90':>7s} {'CRPScal':>9s} {'cov90cal':>8s} {'scale':>6s}")
        for name, m in res["models"].items():
            print(f"{name:14s} {m['qlike']:9.5f} {m['log_mse']:9.5f} {m['mz_slope']:8.3f} {m['mz_r2']:7.4f}"
                  f" {m['crps_raw']:9.6f} {m['cov90_raw']:7.4f} {m['crps_cal']:9.6f} {m['cov90_cal']:8.4f}"
                  f" {m['scale_cal']:6.3f}")
        print(f"  [{round(time.time() - t1, 1)}s for h={h}]")

    out["_elapsed_s"] = round(time.time() - t0, 1)
    outp = Path(args.out) if args.out else ROOT / "reports" / "exp_vol_v3.json"
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, indent=1, default=str))
    print("wrote", outp, f"({out['_elapsed_s']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
