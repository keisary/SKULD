"""Module A v3 — volatility models on the 31-instrument v3 panel (h in {5, 20}).

Same design as scripts/exp_vol.py (phase 2) but on data/panel_v3 (31 names, dow <= 4,
folds v3 2017-2026): rv20 baseline, HAR-RV OLS, GJR-GARCH(1,1)-t (per code), their
geometric combo, GK / Parkinson context.  Metrics on the out-of-fold test rows:
QLIKE of the forward variance, log-MSE, Mincer-Zarnowitz slope/R2, and CRPS / coverage90
of t(5) quantiles scaled by sigma_h (raw and after a global scale calibration).

Writes reports/exp_vol_v3_31.json.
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
from skuld.splits import split_panel, _ts  # noqa: E402
from skuld.splits_v3 import FOLDS_1D_V3  # noqa: E402
from skuld.universe_v3 import CODES_V3  # noqa: E402
from skuld.volmodels import (fit_ols, forward_variance, gjr_horizon_sigma, gjr_sigma_path,  # noqa: E402
                             har_design)

PD = ROOT / "data" / "panel_v3" / "1d"
LEVELS = [0.05, 0.25, 0.5, 0.75, 0.95]
NU_FIXED = 5.0
T5 = st.t.ppf(np.array(LEVELS), df=NU_FIXED) / math.sqrt(NU_FIXED / (NU_FIXED - 2.0))


def load_panel_v3(h: int) -> pd.DataFrame:
    cols = ["ts", "code", "close", "ret_1", "rv_5", "rv_10", "rv_20", "rv_60",
            "parkinson_20", "garman_klass_20", "atr_14_pct", f"r_h{h}"]
    parts = [pd.read_parquet(PD / f"{c}.parquet", columns=cols) for c in CODES_V3]
    p = pd.concat(parts, ignore_index=True)
    p["ts"] = pd.to_datetime(p["ts"], utc=True).dt.as_unit("ns")
    p = p.sort_values(["code", "ts"]).reset_index(drop=True)
    p["ix"] = p.groupby("code").cumcount()
    fwd = np.full(len(p), np.nan)
    for _, idx in p.groupby("code", sort=False).indices.items():
        fwd[idx] = forward_variance(p["close"].to_numpy("float64")[idx], h)
    p[f"fwd_var_h{h}"] = fwd
    return p


def qlike(y, f):
    y = np.asarray(y, "float64"); f = np.asarray(f, "float64")
    ok = np.isfinite(y) & np.isfinite(f) & (y > 0) & (f > 0)
    if ok.sum() == 0:
        return float("nan")
    r = y[ok] / f[ok]
    return float(np.mean(r - np.log(r) - 1.0))


def log_mse(y, f):
    y = np.asarray(y, "float64"); f = np.asarray(f, "float64")
    ok = np.isfinite(y) & np.isfinite(f) & (y > 0) & (f > 0)
    return float(np.mean((np.log(y[ok]) - np.log(f[ok])) ** 2)) if ok.sum() else float("nan")


def mz(y, f):
    ok = np.isfinite(y) & np.isfinite(f)
    if ok.sum() < 10:
        return float("nan"), float("nan")
    x = f[ok]; yy = y[ok]
    b, a = np.polyfit(x, yy, 1)
    pred = a + b * x
    r2 = 1.0 - np.sum((yy - pred) ** 2) / max(np.sum((yy - yy.mean()) ** 2), 1e-18)
    return float(b), float(r2)


def dist_metrics(r, sig_h):
    ok = np.isfinite(r) & np.isfinite(sig_h) & (sig_h > 0)
    rr = r[ok]; sh = sig_h[ok]
    Q = sh[:, None] * T5[None, :]
    u = (np.arange(201) + 0.5) / 201.0
    zq = st.t.ppf(u, df=NU_FIXED) / math.sqrt(NU_FIXED / (NU_FIXED - 2.0))
    smp = sh[:, None] * zq[None, :]
    out = {"crps_raw": float(crps_from_samples(rr, smp)),
           "cov90_raw": float(coverage(rr, Q[:, 0], Q[:, -1])),
           "width90_raw": float(np.mean(Q[:, -1] - Q[:, 0]))}
    s = float(scale_calibrator(Q, LEVELS, rr, s_min=0.5, s_max=2.0))
    Qc = s * Q; smpc = s * smp
    out.update({"scale_cal": s, "crps_cal": float(crps_from_samples(rr, smpc)),
                "cov90_cal": float(coverage(rr, Qc[:, 0], Qc[:, -1]))})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", nargs="+", type=int, default=[5, 20])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    t0 = time.time()
    out = {"meta": {"panel": "data/panel_v3/1d", "n_codes": len(CODES_V3),
                    "folds": [f.name for f in FOLDS_1D_V3], "horizons": args.horizons,
                    "models": ["rv20", "har", "gjr_naive", "gjr_multi", "combo", "combo_naive",
                               "gk", "park"]},
           "horizons": {}}
    for h in args.horizons:
        t1 = time.time()
        panel = load_panel_v3(h)
        parts, har_models, gjr_fail, gjr_total = [], {}, 0, 0
        for fold in FOLDS_1D_V3:
            tr, te = split_panel(panel, fold, h)
            fv_tr = tr[f"fwd_var_h{h}"].to_numpy("float64")
            tr = tr[np.isfinite(fv_tr) & (fv_tr > 0)]
            Xtr = har_design(tr)
            ytr = np.log(tr[f"fwd_var_h{h}"].to_numpy("float64"))
            coef = fit_ols(Xtr.to_numpy("float64"), ytr)
            har_models[fold.name] = {"coef": [float(c) for c in coef], "n_train": int(len(tr))}
            Xte = har_design(te)
            te = te.copy()
            te["har_var"] = np.exp(coef[0] + Xte.to_numpy("float64") @ coef[1:])
            t_end = _ts(fold.train_end); t_lo = _ts(fold.test_start)
            t_hi = _ts(fold.test_end) + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)
            gjr_sig1 = np.full(len(te), np.nan); gjr_mult = np.full(len(te), np.nan)
            for code, pos in te.groupby("code", sort=False).indices.items():
                g = panel[panel["code"] == code]
                c = g["close"].to_numpy("float64")
                ts_c = g["ts"].astype("int64").to_numpy()
                lr = np.full(c.size, np.nan); lr[1:] = np.log(c[1:] / c[:-1])
                m_tr = (ts_c <= int(t_end.value)) & np.isfinite(lr)
                m_te = (ts_c >= int(t_lo.value)) & (ts_c <= int(t_hi.value))
                if int(m_tr.sum()) < 200:
                    continue
                gjr_total += 1
                sig, nu, om, al, ga, be = gjr_sigma_path(lr[m_tr], lr[m_te])
                tr_std = float(np.nanstd(lr[m_tr]))
                ok = (sig is not None and np.all(np.isfinite(sig)) and tr_std > 0
                      and float(np.median(sig)) > 0.05 * tr_std
                      and float(np.median(sig)) < 5.0 * tr_std)
                if not ok:
                    gjr_fail += 1
                    sig = np.full(int(m_te.sum()), tr_std); om, al, ga, be = 0.0, 0.0, 0.0, 0.999
                gjr_sig1[pos] = sig[: len(pos)]
                gjr_mult[pos] = gjr_horizon_sigma(sig[: len(pos)], om, al, ga, be, h)
            te["gjr_sig1"] = gjr_sig1; te["gjr_mult"] = gjr_mult
            parts.append(te)
        ev = pd.concat(parts, ignore_index=True)
        ev = ev[np.isfinite(ev[f"fwd_var_h{h}"].to_numpy("float64"))].reset_index(drop=True)
        y = ev[f"fwd_var_h{h}"].to_numpy("float64"); r = ev[f"r_h{h}"].to_numpy("float64")
        har = ev["har_var"].to_numpy("float64")
        fc = {"rv20": ev["rv_20"].to_numpy("float64") ** 2, "har": har,
              "gjr_naive": ev["gjr_sig1"].to_numpy("float64") ** 2,
              "gjr_multi": ev["gjr_mult"].to_numpy("float64") ** 2 / h,
              "combo": np.sqrt(np.maximum(har, 1e-18) * np.maximum(ev["gjr_mult"].to_numpy("float64") ** 2 / h, 1e-18)),
              "combo_naive": np.sqrt(np.maximum(har, 1e-18) * np.maximum(ev["gjr_sig1"].to_numpy("float64") ** 2, 1e-18)),
              "gk": ev["garman_klass_20"].to_numpy("float64") ** 2,
              "park": ev["parkinson_20"].to_numpy("float64") ** 2}
        res = {"n": int(len(ev)), "gjr_fail_share": float(gjr_fail / max(gjr_total, 1)),
               "har_coef_by_fold": har_models, "models": {}}
        for name, f in fc.items():
            sl, r2 = mz(y, f)
            dm = dist_metrics(r, np.sqrt(h * f))
            res["models"][name] = {"qlike": qlike(y, f), "log_mse": log_mse(y, f),
                                   "mz_slope": sl, "mz_r2": r2, **dm}
        # per-fold QLIKE (combo vs rv20)
        pf = {}
        for fold in FOLDS_1D_V3:
            m = ((ev["ts"] >= _ts(fold.test_start)) & (ev["ts"] <= _ts(fold.test_end) + pd.Timedelta(days=1))).to_numpy()
            if m.sum() > 20:
                pf[fold.name] = {"n": int(m.sum()),
                                 "qlike_combo": qlike(y[m], fc["combo"][m]),
                                 "qlike_rv20": qlike(y[m], fc["rv20"][m])}
        res["folds"] = pf
        res["elapsed_s"] = round(time.time() - t1, 1)
        out["horizons"][f"h{h}"] = res
        print(f"\n=== h={h} n={len(ev)} (gjr fail {gjr_fail}/{gjr_total}) ===")
        print(f"{'model':12s} {'QLIKE':>9s} {'logMSE':>9s} {'MZslope':>8s} {'MZ R2':>7s} {'CRPS':>9s} {'cov90':>7s} {'CRPScal':>9s} {'cov90cal':>8s} {'scale':>6s}")
        for name, m in res["models"].items():
            print(f"{name:12s} {m['qlike']:9.5f} {m['log_mse']:9.5f} {m['mz_slope']:8.3f} {m['mz_r2']:7.4f} "
                  f"{m['crps_raw']:9.6f} {m['cov90_raw']:7.4f} {m['crps_cal']:9.6f} {m['cov90_cal']:8.4f} {m['scale_cal']:6.3f}")
        print("folds:", {k: (round(v['qlike_combo'], 4), round(v['qlike_rv20'], 4)) for k, v in pf.items()})
    outp = Path(args.out) if args.out else ROOT / "reports" / "exp_vol_v3_31.json"
    outp.write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print("wrote", outp, f"({round(time.time() - t0, 1)}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
