"""Module B2 / W2b — CONDITIONAL (volatility-regime) calibration of r_h ~ t(nu)·s·sigma_combo.

Same sigma_combo pipeline, folds, horizons and evaluation rows as scripts/exp_distrib_v3.py (B2).
B2 fits one (nu, s) per calendar year on the previous year's OOS rows (roll-forward Y-1 -> Y).
W2b asks whether s (and/or nu) depends on the volatility regime at t. For each year Y, on the
calibration rows of Y-1 only:

  cond_t3      : 3 terciles of per-asset rv_20 (thresholds = 1/3, 2/3 quantiles on the calib year);
                 in each bucket b, (nu_b, s_b) minimises CRPS (nu grid B2, s via scale_calibrator
                 0.5..2.0); applied to Y: Q = sigma_combo · s_b · z(nu_b).
  cond_t3_mkt  : same with the market state cs_mkt_vol_20(t) = cross-sectional mean of rv_20 at
                 date t (market vol regime, per-date variable).
  cond_log     : continuous log scale  s_t = s_global · (rv20_t / median_calib)^theta, with
                 (theta, nu, s_global) chosen by CRPS on the calib year; theta grid -0.5..0.5
                 (step 0.1), nu grid B2, s_global via scale_calibrator. theta = 0 is B2.
  combo_cal    : B2 reference t(nu)·s·sigma_combo recomputed here on the same rows.

Fallbacks: a bucket with < MIN_BUCKET_CAL calibration rows, or a row with non-finite state,
uses the global B2 (nu, s) of that year; years without a calibration year keep B2 defaults
(s=1, nu=5). Quantile matrices are asserted strictly increasing in level on finite rows.

Metrics: CRPS (crps_from_quantiles, 5 levels), cov90, PIT KS p (global and per tercile),
tail PIT masses, per-fold CRPS, DM tests (per-row CRPS) of each conditional model vs
combo_cal, global and per tercile. Writes reports/exp_distrib_v3c.json.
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
                            _load_base, _load_preds, _q)
from skuld.calib import pit_from_quantiles, scale_calibrator  # noqa: E402
from skuld.metrics import (coverage, crps_from_quantiles, crps_rows_from_quantiles,  # noqa: E402
                           dm_test)
from skuld.splits import FOLDS  # noqa: E402
from skuld.volmodels import forward_variance  # noqa: E402

THETA_GRID = [round(-0.5 + 0.1 * i, 2) for i in range(11)]  # -0.5, -0.4, ..., 0.5
NB = 3
MIN_BUCKET_CAL = 500


def _bucket_assign(x: np.ndarray, thr) -> np.ndarray:
    """Bucket 0/1/2 from thresholds thr=(t1,t2); -1 when x is not finite."""
    x = np.asarray(x, dtype=float)
    b = np.full(x.size, -1, dtype=int)
    ok = np.isfinite(x)
    b[ok & (x <= thr[0])] = 0
    b[ok & (x > thr[0]) & (x <= thr[1])] = 1
    b[ok & (x > thr[1])] = 2
    return b


def _fit_bucket(y, sig, min_rows: int = MIN_BUCKET_CAL):
    """B2 (nu*, s*) on a bucket's calibration rows by CRPS; (nan, nan, n) if too few rows."""
    ok = np.isfinite(y) & np.isfinite(sig) & (sig > 0)
    n = int(ok.sum())
    if n < min_rows:
        return float("nan"), float("nan"), n
    nu, s = _calib_year(None, y[ok], sig[ok])
    return float(nu), float(s), n


def _calib_log(y, sig, ratio, levels=LEVELS, nu_grid=NU_GRID, theta_grid=THETA_GRID):
    """Choose (theta*, nu*, s_global*) minimising CRPS with s_t = s_global * ratio_t**theta."""
    best = (float("nan"), float("nan"), float("nan"), float("inf"))
    mask = (np.isfinite(y) & np.isfinite(sig) & (sig > 0)
            & np.isfinite(ratio) & (ratio > 0))
    yy = np.asarray(y, dtype=float)[mask]
    ss = np.asarray(sig, dtype=float)[mask]
    rr = np.asarray(ratio, dtype=float)[mask]
    if yy.size < 200:
        return best
    for th in theta_grid:
        se = ss * rr ** float(th)
        for nu in nu_grid:
            Q = _q(se, levels, nu)
            try:
                s = float(scale_calibrator(Q, levels, yy, s_min=0.5, s_max=2.0))
            except Exception:
                continue
            c = crps_from_quantiles(yy, s * Q, levels)
            if np.isfinite(c) and c < best[3]:
                best = (float(th), float(nu), s, float(c))
    return best


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="D:/SKULD")
    ap.add_argument("--horizons", nargs="+", type=int, default=[5, 20])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    t0 = time.time()
    root = Path(args.root)
    res = {"meta": {"root": str(root), "horizons": args.horizons, "levels": LEVELS.tolist(),
                    "nu_grid": NU_GRID, "theta_grid": THETA_GRID, "nb": NB,
                    "min_bucket_cal": MIN_BUCKET_CAL,
                    "state_rv": "rv_20 per asset; terciles pooled on the calib year",
                    "state_mkt": "cs_mkt_vol_20(t) = mean over codes of rv_20 at date t; terciles on the calib year",
                    "calib": "previous calendar year OOS rows",
                    "models": {"cond_t3": "t(nu_b)*s_b*sigma_combo, b = rv_20 tercile",
                               "cond_t3_mkt": "t(nu_b)*s_b*sigma_combo, b = market vol tercile",
                               "cond_log": "t(nu)*s_global*(rv20/median_calib)^theta*sigma_combo"}},
           "horizons": {}}

    for h in args.horizons:
        t1 = time.time()
        panel = _load(h)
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
        mkt = panel.groupby("ts", as_index=False)["rv_20"].mean().rename(columns={"rv_20": "mkt_vol"})
        ev = ev.merge(mkt, on="ts", how="left")

        n = len(ev)
        y = ev["r_h"].to_numpy("float64")
        rv20 = ev["rv_20"].to_numpy("float64")
        mktv = ev["mkt_vol"].to_numpy("float64")
        sig_combo = np.sqrt(h * np.sqrt(np.maximum(ev["har_var"].to_numpy("float64"), 1e-18)
                                       * np.maximum(ev["sig_mult"].to_numpy("float64") ** 2 / h, 1e-18)))
        years = ev["ts"].dt.year.to_numpy()
        all_years = sorted(set(years.tolist()))
        print(f"\n=== h={h} n={n} years={all_years} ===", flush=True)

        s_b2 = np.ones(n)
        nu_b2 = np.full(n, 5.0)
        s_rv = np.ones(n)
        nu_rv = np.full(n, 5.0)
        b_rv = np.full(n, -1, dtype=int)
        s_mk = np.ones(n)
        nu_mk = np.full(n, 5.0)
        b_mk = np.full(n, -1, dtype=int)
        theta_log = np.zeros(n)
        s_log = np.ones(n)
        nu_log = np.full(n, 5.0)
        med_log = np.full(n, np.nan)
        bucket_log = {}

        for Y in all_years:
            cal = years == (Y - 1)
            cur = years == Y
            if int(cal.sum()) < 500:
                continue
            nu_c, s_c = _calib_year(ev[cal], y[cal], sig_combo[cal])
            if not np.isfinite(nu_c):
                continue
            nu_b2[cur] = nu_c
            s_b2[cur] = s_c
            entry = {"b2": [float(nu_c), float(s_c)]}

            # (a1) terciles of per-asset rv_20
            okc = cal & np.isfinite(rv20) & np.isfinite(y)
            thr = np.quantile(rv20[okc], [1.0 / NB, 2.0 / NB])
            b_year = _bucket_assign(rv20, thr)
            b_rv[cur] = b_year[cur]
            params = []
            for k in range(NB):
                mk = cal & (b_year == k)
                nu_k, s_k, n_k = _fit_bucket(y[mk], sig_combo[mk])
                fallback = not np.isfinite(nu_k)
                if fallback:
                    nu_k, s_k = float(nu_c), float(s_c)
                params.append({"nu": nu_k, "s": float(s_k), "n_cal": int(n_k), "fallback": bool(fallback)})
                mcur = cur & (b_year == k)
                nu_rv[mcur] = nu_k
                s_rv[mcur] = s_k
            fb = cur & (b_year < 0)
            nu_rv[fb] = nu_c
            s_rv[fb] = s_c
            entry["t3_rv"] = {"thr": [float(thr[0]), float(thr[1])], "params": params}

            # (a2) terciles of market vol cs_mkt_vol_20(t)
            okm = cal & np.isfinite(mktv) & np.isfinite(y)
            thr_m = np.quantile(mktv[okm], [1.0 / NB, 2.0 / NB])
            bm_year = _bucket_assign(mktv, thr_m)
            b_mk[cur] = bm_year[cur]
            params_m = []
            for k in range(NB):
                mk = cal & (bm_year == k)
                nu_k, s_k, n_k = _fit_bucket(y[mk], sig_combo[mk])
                fallback = not np.isfinite(nu_k)
                if fallback:
                    nu_k, s_k = float(nu_c), float(s_c)
                params_m.append({"nu": nu_k, "s": float(s_k), "n_cal": int(n_k), "fallback": bool(fallback)})
                mcur = cur & (bm_year == k)
                nu_mk[mcur] = nu_k
                s_mk[mcur] = s_k
            fb = cur & (bm_year < 0)
            nu_mk[fb] = nu_c
            s_mk[fb] = s_c
            entry["t3_mkt"] = {"thr": [float(thr_m[0]), float(thr_m[1])], "params": params_m}

            # (b) continuous log scale
            med_cal = float(np.nanmedian(rv20[cal]))
            med_log[cur] = med_cal
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = np.where(np.isfinite(rv20) & (rv20 > 0), rv20 / med_cal, np.nan)
            th_l, nu_l, s_l, crps_l = _calib_log(y[cal], sig_combo[cal], ratio[cal])
            if np.isfinite(th_l):
                theta_log[cur] = th_l
                nu_log[cur] = nu_l
                s_log[cur] = s_l
                entry["cond_log"] = {"theta": float(th_l), "nu": float(nu_l),
                                     "s_global": float(s_l), "crps_cal": float(crps_l),
                                     "median_rv20": med_cal}
            bucket_log[int(Y)] = entry
            print(f"  h{h} Y={Y} b2(nu={nu_c:.1f},s={s_c:.3f}) "
                  f"t3rv nu={[p['nu'] for p in params]} s={[round(p['s'], 3) for p in params]} | "
                  f"t3mk nu={[p['nu'] for p in params_m]} s={[round(p['s'], 3) for p in params_m]} | "
                  f"log(theta={th_l}, nu={nu_l}, s={s_l:.3f})", flush=True)

        # ---- quantile matrices on identical rows ----
        Q_head = ev[["head_qz_05", "head_qz_25", "head_qz_50", "head_qz_75", "head_qz_95"]].to_numpy("float64") \
            * ev["scale"].to_numpy("float64")[:, None]

        def build_Q(nu_arr, s_arr, sig_arr):
            Q = np.full((n, LEVELS.size), np.nan)
            fin = np.isfinite(sig_arr) & (sig_arr > 0)
            for nu in np.unique(nu_arr):
                m = (nu_arr == nu) & fin
                if m.any():
                    Q[m] = _q(sig_arr[m] * s_arr[m], LEVELS, float(nu))
            return Q

        Q_b2 = build_Q(nu_b2, s_b2, sig_combo)
        Q_t3rv = build_Q(nu_rv, s_rv, sig_combo)
        Q_t3mk = build_Q(nu_mk, s_mk, sig_combo)
        with np.errstate(invalid="ignore"):
            ratio_all = np.where(np.isfinite(med_log) & (med_log > 0) & np.isfinite(rv20) & (rv20 > 0),
                                 rv20 / med_log, 1.0)
            sig_log = sig_combo * ratio_all ** theta_log
        Q_log = build_Q(nu_log, s_log, sig_log)

        models = {"head": Q_head, "combo_cal": Q_b2, "cond_t3": Q_t3rv,
                  "cond_t3_mkt": Q_t3mk, "cond_log": Q_log}
        mono = {}
        for name in ("combo_cal", "cond_t3", "cond_t3_mkt", "cond_log"):
            Q = models[name]
            ok = np.all(np.isfinite(Q), axis=1)
            mono[name] = {"finite_rows": int(ok.sum()),
                          "strictly_increasing_in_level": bool(np.all(np.diff(Q[ok], axis=1) > 0.0))}
            assert mono[name]["strictly_increasing_in_level"], f"Q not increasing: {name}"

        def metrics(Q, mask=None):
            ok = np.isfinite(y) & np.all(np.isfinite(Q), axis=1)
            if mask is not None:
                ok = ok & mask
            if int(ok.sum()) < 20:
                return {"n": int(ok.sum())}
            pit = pit_from_quantiles(y[ok], Q[ok], LEVELS)
            ks = st.kstest(pit, "uniform")
            return {"crps": float(crps_from_quantiles(y[ok], Q[ok], LEVELS)),
                    "cov90": float(coverage(y[ok], Q[ok, 0], Q[ok, -1])),
                    "pit_ks_p": float(ks.pvalue),
                    "pit_ks_stat": float(ks.statistic),
                    "pit_mean": float(np.mean(pit)),
                    "pit_lt_05": float(np.mean(pit < 0.05)),
                    "pit_gt_95": float(np.mean(pit > 0.95)),
                    "pit_lt_25": float(np.mean(pit < 0.25)),
                    "pit_gt_75": float(np.mean(pit > 0.75)),
                    "width90": float(np.mean(Q[ok, -1] - Q[ok, 0])),
                    "n": int(ok.sum())}

        out = {"n": int(n), "models": {k: metrics(Q) for k, Q in models.items()},
               "monotone": mono}

        def dm_pair(Qa, Qb, mask=None):
            ok = (np.isfinite(y) & np.all(np.isfinite(Qa), axis=1)
                  & np.all(np.isfinite(Qb), axis=1))
            if mask is not None:
                ok = ok & mask
            if int(ok.sum()) < 100:
                return {"stat": float("nan"), "p": float("nan"), "delta_crps": float("nan"),
                        "n": int(ok.sum())}
            la = crps_rows_from_quantiles(y[ok], Qa[ok], LEVELS)
            lb = crps_rows_from_quantiles(y[ok], Qb[ok], LEVELS)
            stat, p = dm_test(la, lb, h=h)
            return {"stat": float(stat), "p": float(p),
                    "delta_crps": float(np.mean(la) - np.mean(lb)), "n": int(ok.sum())}

        cond_names = ("cond_t3", "cond_t3_mkt", "cond_log")
        out["dm"] = {"combo_cal_vs_head": dm_pair(Q_b2, Q_head)}
        for name in cond_names:
            out["dm"][f"{name}_vs_combo_cal"] = dm_pair(models[name], Q_b2)

        out["by_bucket"] = {"rv": {}, "mkt": {}}
        out["dm_by_bucket"] = {"rv": {}, "mkt": {}}
        for scheme, labels in (("rv", b_rv), ("mkt", b_mk)):
            for k in range(NB):
                mk = labels == k
                out["by_bucket"][scheme][str(k)] = {
                    "n_rows": int(mk.sum()),
                    "models": {name: metrics(Q, mk) for name, Q in models.items()}}
                out["dm_by_bucket"][scheme][str(k)] = {
                    f"{name}_vs_combo_cal": dm_pair(models[name], Q_b2, mk) for name in cond_names}

        ok_all = np.isfinite(y)
        for Q in models.values():
            ok_all = ok_all & np.all(np.isfinite(Q), axis=1)
        out["by_fold"] = {}
        for f in ev["fold"].unique():
            m = (ev["fold"] == f).to_numpy() & ok_all
            out["by_fold"][f] = {"n": int(m.sum())}
            for name, Q in models.items():
                out["by_fold"][f][name] = float(crps_from_quantiles(y[m], Q[m], LEVELS))

        out["calib_last"] = {"b2": [float(nu_b2[-1]), float(s_b2[-1])],
                             "cond_log": {"theta": float(theta_log[-1]), "nu": float(nu_log[-1]),
                                          "s_global": float(s_log[-1])}}
        out["calib_by_year"] = bucket_log
        out["elapsed_s"] = round(time.time() - t1, 1)
        res["horizons"][f"h{h}"] = out

        print(f"\n=== h={h} n={out['n']} ===")
        print(f"{'model':12s} {'CRPS':>9s} {'cov90':>7s} {'PIT ks p':>10s} {'pit<.05':>8s} {'pit>.95':>8s} {'w90':>8s}")
        for name, mm in out["models"].items():
            print(f"{name:12s} {mm['crps']:9.6f} {mm['cov90']:7.4f} {mm['pit_ks_p']:10.4g} "
                  f"{mm['pit_lt_05']:8.4f} {mm['pit_gt_95']:8.4f} {mm['width90']:8.5f}")
        for k, v in out["dm"].items():
            print(f"  DM {k:26s} stat={v['stat']:7.3f} p={v['p']:.4g} dCRPS={v['delta_crps']:+.6f} n={v['n']}")
        for scheme in ("rv", "mkt"):
            print(f"  by_bucket[{scheme}]:")
            for b, bb in out["by_bucket"][scheme].items():
                row = " ".join(f"{nme}={bb['models'][nme]['crps']:.6f}/p{bb['models'][nme]['pit_ks_p']:.2g}"
                               for nme in ("combo_cal", "cond_t3", "cond_t3_mkt", "cond_log"))
                print(f"    b{b} n={bb['n_rows']:6d} {row}")
                for k, v in out["dm_by_bucket"][scheme][b].items():
                    print(f"      DM {k:26s} stat={v['stat']:7.3f} p={v['p']:.4g} dCRPS={v['delta_crps']:+.6f}")

    res["_elapsed_s"] = round(time.time() - t0, 1)
    outp = Path(args.out) if args.out else ROOT / "reports" / "exp_distrib_v3c.json"
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(res, indent=1, default=str))
    print("wrote", outp, f"({res['_elapsed_s']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
