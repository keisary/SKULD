"""SKULD v3 — Phase 2.4: distribution / tail head h=20 on the 31-instrument v3 panel.

Part A — t(nu) * s * sigma forecasts, roll-forward calibrated (never on the year scored):
  sigma_combo : sqrt(h * sqrt(har_var * gjr_mult^2 / h))  (HAR-RV OLS x GJR-GARCH(1,1)-t multi-step,
                both fitted on the fold's train window only — same code path as scripts/exp_vol_v3_31.py)
  garch_recal : the "GARCH recal" comparator — t(nu_base) * s_y * sigma1 * sqrt(h) with sigma1 / nu
                from the per-code GJR-GARCH(1,1)-t one-step fit (train only) and a single scale per
                calendar year fitted on the previous year's OOS rows (cf. scripts/build_baselines.py
                for the phase-2 GARCH baseline; this is the v3 recomputation on the 31 codes)
  rv20_cal    : t(nu*) * s* * rv_20 * sqrt(h) (same roll-forward calibration as sigma_combo)
  combo_raw   : t(5) * sigma_combo (s = 1, no calibration)

Metrics on the out-of-fold rows: CRPS (5-level quantile formula, same for every model), coverage90,
PIT KS p-value (PIT from quantiles), width90, DM tests on per-row CRPS (combo_cal vs garch_recal,
vs rv20_cal), per-fold CRPS / coverage.

Part B — candle envelope M / A on the same sigma_combo scale (roadmap 2.4 criterion pinball M <
ATR-14, joint 90/90): empirical quantiles of M/sigma and A/sigma on the previous calendar year
(roll-forward) -> qM = sigma * q_RM, qA = sigma * q_RA; baseline ATR-14 = the same empirical
ratios with atr_14_pct as the scale. Pinball M / A, joint 90/90 and 95/95, share of r_h inside
[-qA_95, qM_95].

Writes reports/exp_v3_dist.json. Counted trials (docs/EXP_V3_APPROACH1.md § Essais comptes):
  10. dist/t_nu_s_sigma_combo_rf_h20 (the roll-forward calibrated distribution),
  11. dist/envelope_M_A_sigma_combo_rf_h20.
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
sys.path.insert(0, str(ROOT / "scripts"))

from skuld.calib import pit_from_quantiles, scale_calibrator  # noqa: E402
from skuld.eval_candles import joint_coverage  # noqa: E402
from skuld.metrics import (coverage, crps_from_quantiles, crps_rows_from_quantiles, dm_test,  # noqa: E402
                           pinball)
from skuld.splits import _ts, split_panel  # noqa: E402
from skuld.splits_v3 import FOLDS_1D_V3  # noqa: E402
from skuld.universe_v3 import CODES_V3  # noqa: E402
from skuld.volmodels import (fit_ols, forward_variance, gjr_horizon_sigma, gjr_sigma_path,  # noqa: E402
                             har_design)

PD = ROOT / "data" / "panel_v3" / "1d"
H = 20
LEVELS = np.array([0.05, 0.25, 0.5, 0.75, 0.95])
NU_GRID = [3.5, 4.0, 5.0, 6.0, 8.0, 12.0]
COUNTED = ["dist/t_nu_s_sigma_combo_rf_h20", "dist/envelope_M_A_sigma_combo_rf_h20"]
N_TRIALS = 13   # 3 (2.1) + 6 (2.2) + 1 (2.3) + 2 (2.4) + 1 rejected design, counted conservatively


def _z(levels: np.ndarray, nu: float) -> np.ndarray:
    return st.t.ppf(levels, df=nu) / math.sqrt(nu / (nu - 2.0))


def _q(sig: np.ndarray, levels: np.ndarray, nu: float) -> np.ndarray:
    return sig[:, None] * _z(levels, nu)[None, :]


def load_panel(h: int = H) -> pd.DataFrame:
    cols = list(dict.fromkeys(["ts", "code", "cls", "close", "ret_1", "rv_5", "rv_10",
                               "rv_20", "rv_60", "parkinson_20", "garman_klass_20", "atr_14_pct",
                               f"r_h{h}", f"M_h{h}", f"m_h{h}"]))
    parts = [pd.read_parquet(PD / f"{c}.parquet", columns=cols) for c in CODES_V3]
    p = pd.concat(parts, ignore_index=True)
    p["ts"] = pd.to_datetime(p["ts"], utc=True).dt.as_unit("ns")
    p = p.sort_values(["code", "ts"]).reset_index(drop=True)
    p["ix"] = p.groupby("code", observed=True).cumcount().astype("int64")
    fwd = np.full(len(p), np.nan)
    for _, idx in p.groupby("code", sort=False).indices.items():
        fwd[idx] = forward_variance(p["close"].to_numpy("float64")[idx], h)
    p["fwd_var"] = fwd
    return p


def forecast_fold(panel: pd.DataFrame, fold, h: int = H) -> pd.DataFrame:
    """HAR + GJR forecasts on the fold's test rows (train-only fits)."""
    tr, te = split_panel(panel, fold, h)
    fv = tr["fwd_var"].to_numpy("float64")
    tr = tr[np.isfinite(fv) & (fv > 0)].copy()
    Xtr = har_design(tr).to_numpy("float64")
    ytr = np.log(tr["fwd_var"].to_numpy("float64"))
    coef = fit_ols(Xtr, ytr)
    te = te.copy()
    te["har_var"] = np.exp(coef[0] + har_design(te).to_numpy("float64") @ coef[1:])

    t_end = int(_ts(fold.train_end).value)
    t_lo = int(_ts(fold.test_start).value)
    t_hi = int((_ts(fold.test_end) + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)).value)
    g1 = np.full(len(te), np.nan)
    gm = np.full(len(te), np.nan)
    nu_te = np.full(len(te), np.nan)
    for code, pos in te.groupby("code", sort=False).indices.items():
        g = panel[panel["code"] == code]
        c = g["close"].to_numpy("float64")
        ts_c = g["ts"].astype("int64").to_numpy()
        lr = np.full(c.size, np.nan)
        lr[1:] = np.log(c[1:] / c[:-1])
        m_tr = (ts_c <= t_end) & np.isfinite(lr)
        m_te = (ts_c >= t_lo) & (ts_c <= t_hi)
        if int(m_tr.sum()) < 200:
            continue
        sig, nu, om, al, ga, be = gjr_sigma_path(lr[m_tr], lr[m_te])
        tr_std = float(np.nanstd(lr[m_tr]))
        ok = (sig is not None and np.all(np.isfinite(sig)) and tr_std > 0
              and float(np.median(sig)) > 0.05 * tr_std and float(np.median(sig)) < 5.0 * tr_std)
        if not ok:
            sig = np.full(int(m_te.sum()), tr_std)
            om, al, ga, be = 0.0, 0.0, 0.0, 0.999
            nu = float("nan")
        g1[pos] = sig[: len(pos)]
        gm[pos] = gjr_horizon_sigma(sig[: len(pos)], om, al, ga, be, h)
        nu_te[pos] = float(nu) if nu is not None else np.nan
    te["gjr_sig1"] = g1
    te["gjr_mult"] = gm
    te["nu_base"] = nu_te
    te["fold"] = fold.name
    return te


def _calib_year(y: np.ndarray, sig: np.ndarray, nu_grid=NU_GRID) -> tuple[float, float]:
    """Choose (nu*, s*) on the calibration rows by minimising the CRPS; returns (nu, s)."""
    best = (float("nan"), float("nan"), float("inf"))
    mask = np.isfinite(y) & np.isfinite(sig) & (sig > 0)
    y = np.asarray(y)[mask]
    sig = np.asarray(sig)[mask]
    if y.size < 200:
        return best[0], best[1]
    for nu in nu_grid:
        Q = _q(sig, LEVELS, nu)
        try:
            s = float(scale_calibrator(Q, LEVELS, y, s_min=0.5, s_max=2.0))
        except Exception:  # noqa: BLE001
            continue
        c = crps_from_quantiles(y, s * Q, LEVELS)
        if np.isfinite(c) and c < best[2]:
            best = (nu, s, c)
    return best[0], best[1]


def _dist_metrics(y, Q) -> dict:
    ok = np.isfinite(y) & np.all(np.isfinite(Q), axis=1)
    pit = pit_from_quantiles(y[ok], Q[ok], LEVELS)
    ks = st.kstest(pit, "uniform")
    return {"n": int(ok.sum()), "crps": float(crps_from_quantiles(y[ok], Q[ok], LEVELS)),
            "cov90": float(coverage(y[ok], Q[ok, 0], Q[ok, -1])),
            "pit_ks_p": float(ks.pvalue), "width90": float(np.mean(Q[ok, -1] - Q[ok, 0]))}


def _pin_mean(y: np.ndarray, Q: np.ndarray) -> float:
    vals = []
    for j in range(Q.shape[1]):
        ok = np.isfinite(y) & np.isfinite(Q[:, j])
        vals.append(pinball(y[ok], Q[ok, j], float(LEVELS[j])))
    return float(np.mean(vals))


def _env_metrics(M, A, r, QM, QA) -> dict:
    ok = (np.isfinite(M) & np.isfinite(A) & np.isfinite(r) & np.all(np.isfinite(QM), axis=1)
          & np.all(np.isfinite(QA), axis=1))
    M_, A_, r_, QM_, QA_ = M[ok], A[ok], r[ok], QM[ok], QA[ok]
    jc = joint_coverage(M_, A_, QM_, QA_, LEVELS)
    keys = [k for k in jc if k.startswith("joint_")]
    return {"n": int(ok.sum()), "pinball_M": _pin_mean(M_, QM_), "pinball_A": _pin_mean(A_, QA_),
            "joint": {k: float(jc[k]) for k in keys},
            "r_inside_90": float(np.mean((r_ >= -QA_[:, 0]) & (r_ <= QM_[:, -1]))),
            "exceed_both_95": float(np.mean((M_ > QM_[:, -1]) & (A_ > QA_[:, -1])))}


def run(args) -> dict:
    t0 = time.time()
    panel = load_panel(H)
    parts = []
    for fold in FOLDS_1D_V3:
        parts.append(forecast_fold(panel, fold, H))
    ev = pd.concat(parts, ignore_index=True)
    ev = ev.rename(columns={f"r_h{H}": "r", f"M_h{H}": "M", f"m_h{H}": "m"})
    ev["A"] = -ev["m"]
    ev = ev[np.isfinite(ev["r"].to_numpy("float64"))].reset_index(drop=True)

    y = ev["r"].to_numpy("float64")
    rv20 = ev["rv_20"].to_numpy("float64")
    har = ev["har_var"].to_numpy("float64")
    gm = ev["gjr_mult"].to_numpy("float64")
    sig_combo = np.sqrt(H * np.sqrt(np.maximum(har, 1e-18) * np.maximum(gm ** 2 / H, 1e-18)))
    sig_base = ev["gjr_sig1"].to_numpy("float64") * math.sqrt(H)
    sig_rv20 = rv20 * math.sqrt(H)
    nu_base = ev["nu_base"].to_numpy("float64")

    years = ev["ts"].dt.year.to_numpy()
    all_years = sorted(set(years.tolist()))
    s_combo = np.ones(len(ev))
    nu_combo = np.full(len(ev), 5.0)
    s_garch = np.ones(len(ev))
    s_rv20 = np.ones(len(ev))
    nu_rv20 = np.full(len(ev), 5.0)
    calib_log: dict = {"nu_combo": {}, "s_combo": {}, "s_garch": {}, "nu_rv20": {}, "s_rv20": {}}
    for Y in all_years:
        cal = years == (Y - 1)
        cur = years == Y
        if int(cal.sum()) < 500 or int(cur.sum()) == 0:
            continue
        nu_c, s_c = _calib_year(y[cal], sig_combo[cal])
        if np.isfinite(nu_c):
            nu_combo[cur] = nu_c
            s_combo[cur] = s_c
            calib_log["nu_combo"][int(Y)] = nu_c
            calib_log["s_combo"][int(Y)] = s_c
        idx_cal = np.where(cal)[0]
        idx_cal = idx_cal[np.isfinite(sig_base[idx_cal]) & (sig_base[idx_cal] > 0)
                          & np.isfinite(nu_base[idx_cal]) & np.isfinite(y[idx_cal])]
        nu_cal = np.clip(nu_base[idx_cal], 2.5, 60.0)
        zz = st.t.ppf(LEVELS[None, :], df=nu_cal[:, None]) / np.sqrt(nu_cal[:, None] / (nu_cal[:, None] - 2.0))
        Qg = sig_base[idx_cal][:, None] * zz
        try:
            sg = float(scale_calibrator(Qg, LEVELS, y[idx_cal], s_min=0.5, s_max=2.0))
        except Exception:  # noqa: BLE001
            sg = float("nan")
        if np.isfinite(sg):
            s_garch[cur] = sg
            calib_log["s_garch"][int(Y)] = sg
        nu_r, s_r = _calib_year(y[cal], sig_rv20[cal])
        if np.isfinite(nu_r):
            nu_rv20[cur] = nu_r
            s_rv20[cur] = s_r
            calib_log["nu_rv20"][int(Y)] = nu_r
            calib_log["s_rv20"][int(Y)] = s_r

    Q_combo_raw = _q(sig_combo, LEVELS, 5.0)
    Q_combo_cal = np.empty_like(Q_combo_raw)
    for nu in np.unique(nu_combo):
        m = nu_combo == nu
        Q_combo_cal[m] = _q(sig_combo[m] * s_combo[m], LEVELS, float(nu))
    nub = np.clip(nu_base, 2.5, 60.0)
    zb = st.t.ppf(LEVELS[None, :], df=nub[:, None]) / np.sqrt(nub[:, None] / (nub[:, None] - 2.0))
    Q_garch_cal = (sig_base * s_garch)[:, None] * zb
    Q_rv20_cal = np.empty_like(Q_combo_raw)
    for nu in np.unique(nu_rv20):
        m = nu_rv20 == nu
        Q_rv20_cal[m] = _q(sig_rv20[m] * s_rv20[m], LEVELS, float(nu))

    out: dict = {
        "meta": {
            "experiment": "SKULD v3 phase 2.4 - t(nu)*s*sigma_combo roll-forward (+ GARCH recal comparator, rv20) "
                          "and candle envelope M/A on the sigma_combo scale, h=20",
            "worktree": str(ROOT), "git_commit": C_commit(), "h": H, "levels": LEVELS.tolist(),
            "nu_grid": NU_GRID, "calib": "previous calendar year OOS rows (roll-forward, never the year scored)",
            "sigma_combo": "sqrt(h * sqrt(har_var * gjr_mult^2 / h)); HAR-RV OLS + GJR-GARCH(1,1)-t multi-step, "
                           "fitted on the fold train window only (exp_vol_v3_31.py code path)",
            "garch_recal": "t(nu_base) * s_year * sigma1 * sqrt(h); sigma1/nu from the per-code GJR-GARCH(1,1)-t "
                           "one-step fit (train only), single scale per calendar year on the previous year",
            "folds": [f.name for f in FOLDS_1D_V3],
            "n_trials": int(args.n_trials), "counted_trials": COUNTED,
            "n_rows": int(len(ev)),
        },
        "dist": {}, "dm": {}, "dist_by_fold": {}, "calib_by_year": calib_log,
        "envelope": {},
    }
    for name, Q in (("combo_raw", Q_combo_raw), ("combo_cal", Q_combo_cal),
                    ("garch_recal", Q_garch_cal), ("rv20_cal", Q_rv20_cal)):
        out["dist"][name] = _dist_metrics(y, Q)
    ok = (np.all(np.isfinite(Q_combo_cal), axis=1) & np.all(np.isfinite(Q_garch_cal), axis=1)
          & np.all(np.isfinite(Q_rv20_cal), axis=1) & np.isfinite(y))
    l_combo = crps_rows_from_quantiles(y[ok], Q_combo_cal[ok], LEVELS)
    l_garch = crps_rows_from_quantiles(y[ok], Q_garch_cal[ok], LEVELS)
    l_rv20 = crps_rows_from_quantiles(y[ok], Q_rv20_cal[ok], LEVELS)
    for nm, la in (("combo_vs_garch", l_garch), ("combo_vs_rv20", l_rv20)):
        st_, p_ = dm_test(l_combo, la, h=H)
        out["dm"][nm] = {"stat": float(st_), "p": float(p_), "n": int(ok.sum())}
    years_ok = years[ok]
    for f in FOLDS_1D_V3:
        m = (years_ok >= int(f.test_start[:4])) & (years_ok <= int(f.test_end[:4]))
        if int(m.sum()) > 20:
            out["dist_by_fold"][f.name] = {
                "n": int(m.sum()),
                "combo_cal": float(crps_from_quantiles(y[ok][m], Q_combo_cal[ok][m], LEVELS)),
                "garch_recal": float(crps_from_quantiles(y[ok][m], Q_garch_cal[ok][m], LEVELS)),
                "rv20_cal": float(crps_from_quantiles(y[ok][m], Q_rv20_cal[ok][m], LEVELS)),
                "cov90_combo_cal": float(coverage(y[ok][m], Q_combo_cal[ok][m, 0], Q_combo_cal[ok][m, -1])),
            }

    # ---------------- Part B: candle envelope M / A (sigma_combo scale vs ATR-14)
    M = ev["M"].to_numpy("float64")
    A = ev["A"].to_numpy("float64")
    atr = ev["atr_14_pct"].to_numpy("float64")
    QMc = np.full((len(ev), 5), np.nan)
    QAc = np.full((len(ev), 5), np.nan)
    QMa = np.full((len(ev), 5), np.nan)
    QAa = np.full((len(ev), 5), np.nan)
    for Y in all_years:
        cal = (years == (Y - 1)) & np.isfinite(sig_combo) & (sig_combo > 0) & np.isfinite(M) & np.isfinite(A)
        cur = (years == Y) & np.isfinite(sig_combo) & (sig_combo > 0)
        if int(cal.sum()) >= 500 and int(cur.sum()) > 0:
            qrm = np.quantile(M[cal] / sig_combo[cal], LEVELS)
            qra = np.quantile(A[cal] / sig_combo[cal], LEVELS)
            QMc[cur] = sig_combo[cur, None] * qrm[None, :]
            QAc[cur] = sig_combo[cur, None] * qra[None, :]
        cala = (years == (Y - 1)) & np.isfinite(atr) & (atr > 0) & np.isfinite(M) & np.isfinite(A)
        cura = (years == Y) & np.isfinite(atr) & (atr > 0)
        if int(cala.sum()) >= 500 and int(cura.sum()) > 0:
            qrm = np.quantile(M[cala] / atr[cala], LEVELS)
            qra = np.quantile(A[cala] / atr[cala], LEVELS)
            QMa[cura] = atr[cura, None] * qrm[None, :]
            QAa[cura] = atr[cura, None] * qra[None, :]
    out["envelope"] = {"env_combo": _env_metrics(M, A, y, QMc, QAc),
                       "base_atr14": _env_metrics(M, A, y, QMa, QAa)}
    out["envelope"]["env_combo"]["by_fold_pinball_M"] = {}
    for f in FOLDS_1D_V3:
        m = (years >= int(f.test_start[:4])) & (years <= int(f.test_end[:4]))
        if int(m.sum()) > 20:
            out["envelope"]["env_combo"]["by_fold_pinball_M"][f.name] = _pin_mean(M[m], QMc[m])
            out["envelope"]["base_atr14"].setdefault("by_fold_pinball_M", {})[f.name] = _pin_mean(M[m], QMa[m])
    out["envelope"]["calib_last"] = {"nu_combo": float(nu_combo[-1]), "s_combo": float(s_combo[-1]),
                                     "s_garch": float(s_garch[-1])}
    out["_elapsed_s"] = round(time.time() - t0, 1)

    print(f"\n=== h={H} n={len(ev)} ===")
    print(f"{'model':12s} {'CRPS':>9s} {'cov90':>7s} {'PIT ks p':>9s} {'width90':>8s}")
    for name, m in out["dist"].items():
        print(f"{name:12s} {m['crps']:9.6f} {m['cov90']:7.4f} {m['pit_ks_p']:9.4f} {m['width90']:8.5f}")
    print("  DM combo vs garch:", {k: round(v, 4) for k, v in out["dm"]["combo_vs_garch"].items()})
    print("  DM combo vs rv20 :", {k: round(v, 4) for k, v in out["dm"]["combo_vs_rv20"].items()})
    print("  by_fold CRPS:", {k: {"combo": round(v["combo_cal"], 6), "garch": round(v["garch_recal"], 6),
                                  "rv20": round(v["rv20_cal"], 6)} for k, v in out["dist_by_fold"].items()})
    for name, m in out["envelope"].items():
        if isinstance(m, dict) and "pinball_M" in m:
            print(f"  env {name:11s} pinM {m['pinball_M']:.6f} pinA {m['pinball_A']:.6f} "
                  f"joint90 {m['joint'].get('joint_90_90'):.4f} joint95 {m['joint'].get('joint_95_95'):.4f} "
                  f"r_in90 {m['r_inside_90']:.4f}")

    outp = Path(args.out) if args.out else ROOT / "reports" / "exp_v3_dist.json"
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print("wrote", outp, f"({out['_elapsed_s']}s)")
    return out


def C_commit() -> str:
    import v3a1_common as C
    return C.git_commit()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--n-trials", type=int, default=N_TRIALS)
    args = ap.parse_args()
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
