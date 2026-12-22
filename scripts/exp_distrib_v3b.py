"""Module B2 / W2a — distribution SHAPES for r_h on the σ_combo scale, roll-forward calibrated.

Same σ_combo pipeline, folds, horizons and evaluation rows as scripts/exp_distrib_v3.py (B2).
Two new distribution families, parameters estimated on the PREVIOUS calendar year's OOS rows
(roll-forward Y-1 -> Y), applied to year Y:

  emp_z_pool : empirical quantiles of z = r_h / σ_combo at LEVELS (pooled across assets)
  emp_z_cls  : same per asset class (`cls`); a class with < 500 calibration rows falls back
               to the pooled empirical quantiles
  skew_t     : Fernandez–Steel skew-t(ν, ξ). For p < ξ²/(1+ξ²):
               Q(p) = ξ · t_ν.ppf(p·(1+ξ²)/(2ξ²)); else -(1/ξ)·t_ν.ppf((1−p)·(1+ξ²)/2);
               standardized by sqrt(ν/(ν−2)) as in B2 (absorbed by s); × s × σ_combo.
               Grid ν ∈ {3.5,4,5,6,8,12}, ξ ∈ {0.8..1.2}, s via scale_calibrator (0.5..2.0);
               (ν, ξ, s) chosen by CRPS on the calibration year. Q monotone assert.
  combo_cal  : B2 reference t(ν)·s·σ_combo recomputed in this script on the same rows.

Metrics: CRPS (crps_from_quantiles, 5 levels), cov90, PIT KS p, per-fold CRPS, DM tests of
each new model vs combo_cal and vs the LightGBM quantile head (qz_05..95 × scale).
Writes reports/exp_distrib_v3b.json.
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

from exp_distrib_v3 import (LEVELS, NU_GRID, _calib_year, _forecast_fold, _load,  # noqa: E402
                            _load_base, _load_preds, _q, _z)
from skuld.calib import pit_from_quantiles, scale_calibrator  # noqa: E402
from skuld.metrics import (coverage, crps_from_quantiles, crps_rows_from_quantiles,  # noqa: E402
                           dm_test)
from skuld.panel import load_panel  # noqa: E402
from skuld.splits import FOLDS  # noqa: E402
from skuld.volmodels import forward_variance  # noqa: E402

XI_GRID = [0.8, 0.9, 1.0, 1.1, 1.2]
MIN_CLS_CAL = 500


def fg_z(levels, nu: float, xi: float) -> np.ndarray:
    """Standardized Fernandez–Steel skew-t quantiles at `levels` (t-scale, like B2 `_z`)."""
    nu = float(nu)
    xi = float(xi)
    p = np.asarray(levels, dtype=float)
    w = 1.0 + xi * xi
    thr = xi * xi / w
    out = np.empty_like(p)
    lo = p < thr
    out[lo] = xi * st.t.ppf(p[lo] * w / (2.0 * xi * xi), df=nu)
    out[~lo] = -(1.0 / xi) * st.t.ppf((1.0 - p[~lo]) * w / 2.0, df=nu)
    out = out / math.sqrt(nu / (nu - 2.0))
    assert np.all(np.diff(out) > 0.0), f"FG quantiles not increasing: nu={nu} xi={xi} {out}"
    return out


def _check_fg_monotone() -> None:
    """Dense-grid monotonicity check of the FG quantile function over the whole grid."""
    dense = np.linspace(1e-4, 1.0 - 1e-4, 501)
    for nu in NU_GRID:
        for xi in XI_GRID:
            z = fg_z(dense, nu, xi)
            assert np.all(np.diff(z) > 0.0), f"FG Q not increasing on dense grid: nu={nu} xi={xi}"


def _q_skew(sig: np.ndarray, levels: np.ndarray, nu: float, xi: float) -> np.ndarray:
    """(N, L) quantile matrix = (sig * s already included)[:, None] * fg_z(levels, nu, xi)."""
    return sig[:, None] * fg_z(levels, nu, xi)[None, :]


def _load_with_cls(h: int) -> pd.DataFrame:
    """B2 panel for horizon h plus the `cls` column carried through the fold split."""
    p = _load(h)
    cls = load_panel("1d", columns=["ts", "code", "cls"])
    cls["ts"] = pd.to_datetime(cls["ts"], utc=True).dt.as_unit("ns")
    cls = cls.drop_duplicates(["ts", "code"])
    out = p.merge(cls, on=["ts", "code"], how="left")
    return out.sort_values(["code", "ix"]).reset_index(drop=True)


def _calib_skew_t(y, sig, levels=LEVELS, nu_grid=NU_GRID, xi_grid=XI_GRID):
    """Choose (nu*, xi*, s*) on the calibration rows by minimising CRPS."""
    best = (float("nan"), float("nan"), float("nan"), float("inf"))
    mask = np.isfinite(y) & np.isfinite(sig) & (sig > 0)
    yy = np.asarray(y, dtype=float)[mask]
    ss = np.asarray(sig, dtype=float)[mask]
    if yy.size < 200:
        return best
    for nu in nu_grid:
        for xi in xi_grid:
            Q = _q_skew(ss, levels, nu, xi)
            try:
                s = float(scale_calibrator(Q, levels, yy, s_min=0.5, s_max=2.0))
            except Exception:
                continue
            c = crps_from_quantiles(yy, s * Q, levels)
            if np.isfinite(c) and c < best[3]:
                best = (float(nu), float(xi), s, c)
    return best


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="D:/SKULD")
    ap.add_argument("--horizons", nargs="+", type=int, default=[5, 20])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    t0 = time.time()
    root = Path(args.root)
    _check_fg_monotone()
    res = {"meta": {"root": str(root), "horizons": args.horizons, "levels": LEVELS.tolist(),
                    "nu_grid": NU_GRID, "xi_grid": XI_GRID,
                    "calib": "previous calendar year OOS rows",
                    "min_cls_cal": MIN_CLS_CAL,
                    "fg_branch": "Q(p)=xi*t.ppf(p(1+xi^2)/(2xi^2)) if p<xi^2/(1+xi^2) else "
                                 "-(1/xi)*t.ppf((1-p)(1+xi^2)/2), standardized by sqrt(nu/(nu-2))"},
           "horizons": {}}

    for h in args.horizons:
        t1 = time.time()
        panel = _load_with_cls(h)
        fwd = np.full(len(panel), np.nan)
        for _, idx in panel.groupby("code", sort=False).indices.items():
            fwd[idx] = forward_variance(panel["close"].to_numpy("float64")[idx], h)
        panel["fwd"] = fwd
        codes = sorted(panel["code"].unique())
        parts = []
        for fold in FOLDS["1d"]:
            parts.append(_forecast_fold(panel, fold, h, codes))
        ev = pd.concat(parts, ignore_index=True)
        ev = ev.rename(columns={f"r_h{h}": "r_h"})
        ev = ev[np.isfinite(ev["r_h"].to_numpy("float64"))].reset_index(drop=True)

        head = _load_preds(root, h)
        head = head.rename(columns={c: f"head_{c}" for c in ("qz_05", "qz_25", "qz_50", "qz_75", "qz_95")})
        head = head.drop(columns=["r_h"])
        ev = ev.merge(head, on=["ts", "code", "fold"], how="left")
        base = _load_base(root, h).rename(columns={"sigma1": "sigma1_base", "nu": "nu_base"})
        ev = ev.merge(base[["ts", "code", "fold", "sigma1_base", "nu_base"]],
                      on=["ts", "code", "fold"], how="left")

        y = ev["r_h"].to_numpy("float64")
        sig_combo = np.sqrt(h * np.sqrt(np.maximum(ev["har_var"].to_numpy("float64"), 1e-18)
                                       * np.maximum(ev["sig_mult"].to_numpy("float64") ** 2 / h, 1e-18)))
        codes_cls = ev["cls"].astype(str).to_numpy()
        classes = sorted(set(codes_cls.tolist()))
        years = ev["ts"].dt.year.to_numpy()
        all_years = sorted(set(years.tolist()))
        ok_z = np.isfinite(y) & np.isfinite(sig_combo) & (sig_combo > 0)
        z_all = np.full(len(ev), np.nan)
        z_all[ok_z] = y[ok_z] / sig_combo[ok_z]

        # ---- roll-forward calibration by calendar year (previous year's OOS rows) ----
        s_combo = np.ones(len(ev))
        nu_combo = np.full(len(ev), 5.0)
        s_skew = np.ones(len(ev))
        nu_skew = np.full(len(ev), 5.0)
        xi_skew = np.full(len(ev), 1.0)
        Q_emp_pool = _q(sig_combo, LEVELS, 5.0).copy()  # default t5 standardized
        Q_emp_cls = _q(sig_combo, LEVELS, 5.0).copy()
        calib_log = {"combo": {}, "skew_t": {}, "emp_pool_q": {}, "emp_cls": {}}

        for Y in all_years:
            cal = years == (Y - 1)
            cur = years == Y
            if int(cal.sum()) < 500:
                continue
            # (a) B2 symmetric t recalibration
            nu_c, s_c = _calib_year(ev[cal], y[cal], sig_combo[cal])
            if np.isfinite(nu_c):
                nu_combo[cur] = nu_c
                s_combo[cur] = s_c
                calib_log["combo"][int(Y)] = [float(nu_c), float(s_c)]
            # (b) empirical z quantiles, pooled
            mcal = cal & ok_z
            zc = z_all[mcal]
            if zc.size >= 500:
                q_pool = np.quantile(zc, LEVELS)
                Q_emp_pool[cur] = sig_combo[cur, None] * q_pool[None, :]
                calib_log["emp_pool_q"][int(Y)] = [float(v) for v in q_pool]
            else:
                q_pool = _z(LEVELS, 5.0)
            # (b') per asset class, fallback to pooled when the class has < 500 calib rows
            info_c = {}
            for c in classes:
                m_cur_c = cur & (codes_cls == c)
                if not m_cur_c.any():
                    continue
                m_cal_c = mcal & (codes_cls == c)
                n_c = int(m_cal_c.sum())
                if n_c >= MIN_CLS_CAL:
                    q_c = np.quantile(z_all[m_cal_c], LEVELS)
                    info_c[c] = n_c
                else:
                    q_c = q_pool
                    info_c[c] = f"pooled({n_c})"
                Q_emp_cls[m_cur_c] = sig_combo[m_cur_c, None] * q_c[None, :]
            calib_log["emp_cls"][int(Y)] = info_c
            # (c) skew-t Fernandez–Steel, grid (nu, xi, s)
            nu_s, xi_s, s_s, crps_s = _calib_skew_t(y[cal], sig_combo[cal])
            if np.isfinite(nu_s):
                nu_skew[cur] = nu_s
                xi_skew[cur] = xi_s
                s_skew[cur] = s_s
                calib_log["skew_t"][int(Y)] = [float(nu_s), float(xi_s), float(s_s), float(crps_s)]
            print(f"  h{h} Y={Y} combo(nu={nu_c:.1f},s={s_c:.3f}) "
                  f"skew(nu={nu_s},xi={xi_s},s={s_s:.3f}) emp_pool={np.round(q_pool, 3).tolist()}",
                  flush=True)

        # ---- quantile matrices on identical rows ----
        Q_head = ev[["head_qz_05", "head_qz_25", "head_qz_50", "head_qz_75", "head_qz_95"]].to_numpy("float64") \
            * ev["scale"].to_numpy("float64")[:, None]
        Q_combo_cal = np.empty_like(Q_head)
        for nu in np.unique(nu_combo):
            m = nu_combo == nu
            Q_combo_cal[m] = _q(sig_combo[m] * s_combo[m], LEVELS, float(nu))
        Q_skew = np.empty_like(Q_head)
        keys = np.round(np.column_stack([nu_skew, xi_skew, s_skew]), 10)
        for key in np.unique(keys, axis=0):
            m = np.all(keys == key, axis=1)
            Q_skew[m] = _q_skew(sig_combo[m] * s_skew[m], LEVELS, float(key[0]), float(key[1]))

        def metrics(Q):
            ok = np.isfinite(y) & np.all(np.isfinite(Q), axis=1)
            pit = pit_from_quantiles(y[ok], Q[ok], LEVELS)
            ks = st.kstest(pit, "uniform")
            hist = np.histogram(pit, bins=np.linspace(0.0, 1.0, 11))[0].astype(float) / pit.size
            return {"crps": float(crps_from_quantiles(y[ok], Q[ok], LEVELS)),
                    "cov90": float(coverage(y[ok], Q[ok, 0], Q[ok, -1])),
                    "pit_ks_p": float(ks.pvalue),
                    "pit_ks_stat": float(ks.statistic),
                    "pit_mean": float(np.mean(pit)),
                    "pit_lt_05": float(np.mean(pit < 0.05)),
                    "pit_gt_95": float(np.mean(pit > 0.95)),
                    "pit_lt_25": float(np.mean(pit < 0.25)),
                    "pit_gt_75": float(np.mean(pit > 0.75)),
                    "pit_hist": [float(v) for v in hist],
                    "width90": float(np.mean(Q[ok, -1] - Q[ok, 0])),
                    "n": int(ok.sum())}

        models = {"head": Q_head, "combo_cal": Q_combo_cal, "emp_z_pool": Q_emp_pool,
                  "emp_z_cls": Q_emp_cls, "skew_t": Q_skew}
        out = {"n": int(len(ev)), "models": {k: metrics(Q) for k, Q in models.items()}}

        def dm_pair(Qa, Qb):
            ok = (np.isfinite(y) & np.all(np.isfinite(Qa), axis=1)
                  & np.all(np.isfinite(Qb), axis=1))
            la = crps_rows_from_quantiles(y[ok], Qa[ok], LEVELS)
            lb = crps_rows_from_quantiles(y[ok], Qb[ok], LEVELS)
            stat, p = dm_test(la, lb, h=h)
            return {"stat": float(stat), "p": float(p),
                    "delta_crps": float(np.mean(la) - np.mean(lb)), "n": int(ok.sum())}

        dm = {"combo_cal_vs_head": dm_pair(Q_combo_cal, Q_head)}
        for name in ("emp_z_pool", "emp_z_cls", "skew_t"):
            dm[f"{name}_vs_combo_cal"] = dm_pair(models[name], Q_combo_cal)
            dm[f"{name}_vs_head"] = dm_pair(models[name], Q_head)
        out["dm"] = dm

        ok_all = np.isfinite(y)
        for Q in models.values():
            ok_all = ok_all & np.all(np.isfinite(Q), axis=1)
        out["by_fold"] = {}
        for f in ev["fold"].unique():
            m = (ev["fold"] == f).to_numpy() & ok_all
            out["by_fold"][f] = {"n": int(m.sum())}
            for name, Q in models.items():
                out["by_fold"][f][name] = float(crps_from_quantiles(y[m], Q[m], LEVELS))

        out["calib_last"] = {
            "combo": [float(nu_combo[-1]), float(s_combo[-1])],
            "skew_t": [float(nu_skew[-1]), float(xi_skew[-1]), float(s_skew[-1])]}
        out["calib_by_year"] = calib_log
        out["classes"] = classes
        out["elapsed_s"] = round(time.time() - t1, 1)
        res["horizons"][f"h{h}"] = out
        print(f"\n=== h={h} n={out['n']} classes={classes} ===")
        print(f"{'model':12s} {'CRPS':>9s} {'cov90':>7s} {'PIT ks p':>10s} {'width90':>8s}")
        for name, mm in out["models"].items():
            print(f"{name:12s} {mm['crps']:9.6f} {mm['cov90']:7.4f} {mm['pit_ks_p']:10.4g} "
                  f"{mm['width90']:8.5f}")
        for k, v in out["dm"].items():
            print(f"  DM {k:24s} stat={v['stat']:7.3f} p={v['p']:.4g} "
                  f"dCRPS={v['delta_crps']:+.6f} n={v['n']}")

    res["_elapsed_s"] = round(time.time() - t0, 1)
    outp = Path(args.out) if args.out else ROOT / "reports" / "exp_distrib_v3b.json"
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(res, indent=1, default=str))
    print("wrote", outp, f"({res['_elapsed_s']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
