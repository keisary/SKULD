"""Module B2 — return distribution rebuilt on the σ_combo scale (HAR × GJR-GARCH), roll-forward calibrated.

For h in {5, 20}, purged folds (5 × 2-year test blocks, 2016-2026), 93 instruments:

  σ_combo(t)   : sqrt(h · sqrt(har_var · gjr_mult²/h))  — HAR-RV OLS and GJR-GARCH(1,1)-t fitted on
                 each fold's train window only (same code path as scripts/exp_vol.py).
  distributions: t(ν) quantiles scaled by σ; ν and the multiplicative scale are chosen on the
                 PREVIOUS calendar year's out-of-sample rows (roll-forward), never on the year scored.

Models compared on identical rows:
  head        : the existing LightGBM quantile head (out/preds_v2 qz_05..qz_95)
  combo_raw   : t(5) · σ_combo (s=1, no calibration)
  combo_cal   : t(ν*) · s* · σ_combo (ν*, s* roll-forward)
  garch_cal   : t(ν_base) · s* · σ_base  (base sigma1, nu from out/base, s* roll-forward)
  rv20_cal    : t(ν*) · s* · rv_20·√h     (roll-forward ν*, s*)

Metrics: CRPS (5-level quantile formula, same for every model), coverage90, PIT KS p-value,
DM tests (combo_cal vs head, combo_cal vs garch_cal). Writes reports/exp_distrib_v3.json.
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

from skuld.calib import pit_from_quantiles, scale_calibrator  # noqa: E402
from skuld.metrics import coverage, crps_from_quantiles, crps_rows_from_quantiles, dm_test  # noqa: E402
from skuld.panel import load_panel  # noqa: E402
from skuld.splits import FOLDS, split_panel, _ts  # noqa: E402
from skuld.volmodels import (fit_ols, forward_variance, gjr_horizon_sigma, gjr_sigma_path,  # noqa: E402
                             har_design)

LEVELS = np.array([0.05, 0.25, 0.5, 0.75, 0.95])
NU_GRID = [3.5, 4.0, 5.0, 6.0, 8.0, 12.0]


def _z(levels: np.ndarray, nu: float) -> np.ndarray:
    return st.t.ppf(levels, df=nu) / math.sqrt(nu / (nu - 2.0))


def _q(sig: np.ndarray, levels: np.ndarray, nu: float) -> np.ndarray:
    """(N, L) quantile matrix = sig[:, None] * z(nu)[None, :]."""
    return sig[:, None] * _z(levels, nu)[None, :]


def _load(h: int) -> pd.DataFrame:
    cols = ["ts", "code", "ix", "close", "ret_1", "rv_5", "rv_10", "rv_20", "rv_60",
            "parkinson_20", "garman_klass_20", "atr_14_pct", f"r_h{h}"]
    p = load_panel("1d", columns=cols)
    p["ts"] = pd.to_datetime(p["ts"], utc=True).dt.as_unit("ns")
    return p.sort_values(["code", "ix"]).reset_index(drop=True)


def _load_preds(root: Path, h: int, seed: int = 0) -> pd.DataFrame:
    fr = []
    for f in sorted((root / "out" / "preds_v2" / "1d" / f"h{h}").glob(f"f*_s{seed}.parquet")):
        d = pd.read_parquet(f)
        rcol = "r_h" if "r_h" in d.columns else f"r_h{h}"
        d = d[["ts", "code", rcol, "scale", "qz_05", "qz_25", "qz_50", "qz_75", "qz_95"]]
        if rcol != "r_h":
            d = d.rename(columns={rcol: "r_h"})
        d["fold"] = f.stem.split("_s")[0]
        fr.append(d)
    out = pd.concat(fr, ignore_index=True)
    out["ts"] = pd.to_datetime(out["ts"], utc=True).dt.as_unit("ns")
    return out


def _load_base(root: Path, h: int) -> pd.DataFrame:
    fr = []
    for f in sorted((root / "out" / "base").glob("1d_f*_garch.parquet")):
        d = pd.read_parquet(f, columns=["ts", "code", "sigma1", "nu"])
        d["fold"] = f.name.split("_")[1]
        fr.append(d)
    out = pd.concat(fr, ignore_index=True)
    out["ts"] = pd.to_datetime(out["ts"], utc=True).dt.as_unit("ns")
    return out


def _forecast_fold(panel: pd.DataFrame, fold, h: int, codes: list[str]) -> pd.DataFrame:
    """HAR + GJR forecasts on the fold's test rows (train-only fits)."""
    tr, te = split_panel(panel, fold, h)
    tr = tr[np.isfinite(tr["fwd"].to_numpy("float64"))].copy()
    Xtr = har_design(tr).to_numpy("float64")
    ytr = np.log(tr["fwd"].to_numpy("float64"))
    coef = fit_ols(Xtr, ytr)
    te = te.copy()
    te["har_var"] = np.exp(coef[0] + har_design(te).to_numpy("float64") @ coef[1:])

    t_end = int(_ts(fold.train_end).value)
    t_lo = int(_ts(fold.test_start).value)
    t_hi = int((_ts(fold.test_end) + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)).value)
    g1 = np.full(len(te), np.nan)
    gm = np.full(len(te), np.nan)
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
        sel = pos
        g1[sel] = sig[: len(sel)]
        gm[sel] = gjr_horizon_sigma(sig[: len(sel)], om, al, ga, be, h)
    te["sig1"] = g1
    te["sig_mult"] = gm
    te["fold"] = fold.name
    return te


def _calib_year(ev_y: pd.DataFrame, y: np.ndarray, sig: np.ndarray, nu_grid=NU_GRID) -> tuple[float, float]:
    """Choose (nu*, s*) on the calibration rows by minimising CRPS; returns (nu, s)."""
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
        except Exception:
            continue
        c = crps_from_quantiles(y, s * Q, LEVELS)
        if np.isfinite(c) and c < best[2]:
            best = (nu, s, c)
    return best[0], best[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="D:/SKULD")
    ap.add_argument("--horizons", nargs="+", type=int, default=[5, 20])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    t0 = time.time()
    root = Path(args.root)
    res = {"meta": {"root": str(root), "horizons": args.horizons, "levels": LEVELS.tolist(),
                    "nu_grid": NU_GRID, "calib": "previous calendar year OOS rows"},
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

        # merge head preds, base garch
        head = _load_preds(root, h)
        head = head.rename(columns={c: f"head_{c}" for c in ("qz_05", "qz_25", "qz_50", "qz_75", "qz_95")})
        head = head.drop(columns=["r_h"])
        ev = ev.merge(head, on=["ts", "code", "fold"], how="left")
        base = _load_base(root, h).rename(columns={"sigma1": "sigma1_base", "nu": "nu_base"})
        ev = ev.merge(base[["ts", "code", "fold", "sigma1_base", "nu_base"]], on=["ts", "code", "fold"], how="left")

        y = ev["r_h"].to_numpy("float64")
        rv20 = ev["rv_20"].to_numpy("float64")
        sig_har = np.sqrt(h * ev["har_var"].to_numpy("float64"))
        sig_gjr = ev["sig_mult"].to_numpy("float64")
        sig_combo = np.sqrt(h * np.sqrt(np.maximum(ev["har_var"].to_numpy("float64"), 1e-18)
                                       * np.maximum(ev["sig_mult"].to_numpy("float64") ** 2 / h, 1e-18)))
        sig_base = ev["sigma1_base"].to_numpy("float64") * math.sqrt(h)
        sig_rv20 = rv20 * math.sqrt(h)
        nu_base = ev["nu_base"].to_numpy("float64")

        years = ev["ts"].dt.year.to_numpy()
        all_years = sorted(set(years.tolist()))
        # ---- roll-forward calibration by calendar year (previous year's OOS rows) ----
        s_combo = np.ones(len(ev))
        nu_combo = np.full(len(ev), 5.0)
        s_garch = np.ones(len(ev))
        s_rv20 = np.ones(len(ev))
        nu_rv20 = np.full(len(ev), 5.0)
        calib_log = {"nu_combo": {}, "s_combo": {}, "s_garch": {}, "nu_rv20": {}, "s_rv20": {}}
        for Y in all_years:
            cal = years == (Y - 1)
            cur = years == Y
            if cal.sum() < 500:
                continue
            nu_c, s_c = _calib_year(ev[cal], y[cal], sig_combo[cal])
            if np.isfinite(nu_c):
                nu_combo[cur] = nu_c
                s_combo[cur] = s_c
                calib_log["nu_combo"][int(Y)] = nu_c
                calib_log["s_combo"][int(Y)] = s_c
            # garch: its own nu per row -> fit only one scale factor on the calibration window
            idx_cal = np.where(cal)[0]
            idx_cal = idx_cal[np.isfinite(sig_base[idx_cal]) & (sig_base[idx_cal] > 0) & np.isfinite(nu_base[idx_cal])
                              & np.isfinite(y[idx_cal])]
            nu_cal = np.clip(nu_base[idx_cal], 2.5, 60.0)
            zz = st.t.ppf(LEVELS[None, :], df=nu_cal[:, None]) / np.sqrt(nu_cal[:, None] / (nu_cal[:, None] - 2.0))
            Qg = sig_base[idx_cal][:, None] * zz
            try:
                sg = float(scale_calibrator(Qg, LEVELS, y[idx_cal], s_min=0.5, s_max=2.0))
            except Exception as e:
                print("garch calib err", int(Y), repr(e)[:200])
                sg = 1.0
            s_garch[cur] = sg
            calib_log["s_garch"][int(Y)] = sg
            nu_r, s_r = _calib_year(ev[cal], y[cal], sig_rv20[cal])
            if np.isfinite(nu_r):
                nu_rv20[cur] = nu_r
                s_rv20[cur] = s_r
                calib_log["nu_rv20"][int(Y)] = nu_r
                calib_log["s_rv20"][int(Y)] = s_r

        # quantile matrices
        sc_head = ev["scale"].to_numpy("float64")
        Q_head = ev[["head_qz_05", "head_qz_25", "head_qz_50", "head_qz_75", "head_qz_95"]].to_numpy("float64") * sc_head[:, None]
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

        def metrics(Q):
            ok = np.isfinite(y) & np.all(np.isfinite(Q), axis=1)
            pit = pit_from_quantiles(y[ok], Q[ok], LEVELS)
            ks = st.kstest(pit, "uniform")
            return {"crps": float(crps_from_quantiles(y[ok], Q[ok], LEVELS)),
                    "cov90": float(coverage(y[ok], Q[ok, 0], Q[ok, -1])),
                    "pit_ks_p": float(ks.pvalue),
                    "width90": float(np.mean(Q[ok, -1] - Q[ok, 0]))}

        out = {"n": int(len(ev)), "models": {}}
        for name, Q in (("head", Q_head), ("combo_raw", Q_combo_raw), ("combo_cal", Q_combo_cal),
                        ("garch_cal", Q_garch_cal), ("rv20_cal", Q_rv20_cal)):
            out["models"][name] = metrics(Q)
        # DM tests on per-row CRPS
        ok = np.all(np.isfinite(Q_head), axis=1) & np.all(np.isfinite(Q_combo_cal), axis=1) & np.all(np.isfinite(Q_garch_cal), axis=1)
        l_head = crps_rows_from_quantiles(y[ok], Q_head[ok], LEVELS)
        l_combo = crps_rows_from_quantiles(y[ok], Q_combo_cal[ok], LEVELS)
        l_garch = crps_rows_from_quantiles(y[ok], Q_garch_cal[ok], LEVELS)
        d1 = dm_test(l_combo, l_head, h=h)
        d2 = dm_test(l_combo, l_garch, h=h)
        out["dm"] = {"combo_vs_head": {"stat": float(d1[0]), "p": float(d1[1])},
                     "combo_vs_garch": {"stat": float(d2[0]), "p": float(d2[1])}}
        # per-fold CRPS of combo_cal and head
        out["by_fold"] = {}
        for f in ev["fold"].unique():
            m = (ev["fold"] == f).to_numpy() & ok
            out["by_fold"][f] = {
                "combo_cal": float(crps_from_quantiles(y[m], Q_combo_cal[m], LEVELS)),
                "head": float(crps_from_quantiles(y[m], Q_head[m], LEVELS)),
                "n": int(m.sum())}
        out["calib_last"] = {"nu_combo": float(nu_combo[-1]), "s_combo": float(s_combo[-1]),
                             "s_garch": float(s_garch[-1])}
        out["calib_by_year"] = calib_log
        out["elapsed_s"] = round(time.time() - t1, 1)
        res["horizons"][f"h{h}"] = out
        print(f"\n=== h={h} n={out['n']} ===")
        print(f"{'model':12s} {'CRPS':>9s} {'cov90':>7s} {'PIT ks p':>9s} {'width90':>8s}")
        for name, m in out["models"].items():
            print(f"{name:12s} {m['crps']:9.6f} {m['cov90']:7.4f} {m['pit_ks_p']:9.4f} {m['width90']:8.5f}")
        print("  DM combo vs head :", {k: round(v, 4) for k, v in out["dm"]["combo_vs_head"].items()})
        print("  DM combo vs garch:", {k: round(v, 4) for k, v in out["dm"]["combo_vs_garch"].items()})
        print("  by_fold:", {k: {"combo": round(v["combo_cal"], 6), "head": round(v["head"], 6)} for k, v in out["by_fold"].items()})

    res["_elapsed_s"] = round(time.time() - t0, 1)
    outp = Path(args.out) if args.out else ROOT / "reports" / "exp_distrib_v3.json"
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(res, indent=1, default=str))
    print("wrote", outp, f"({res['_elapsed_s']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
