"""Module C2 — candle envelope rebuilt on the σ_combo scale (HAR × GJR), roll-forward calibrated.

For h in {5, 20}, purged folds (2016-2026), 93 instruments:

  Targets   : M_h = max(high)/close_t - 1 (upper excursion), A_h = 1 - min(low)/close_t (lower, >= 0).
  Scale     : σ_combo (same code path as scripts/exp_vol.py / exp_distrib_v3.py: HAR-RV + GJR-GARCH
              fitted on the fold's train window only).
  Envelope  : standardized ratios M/σ and A/σ have empirical quantiles taken on the PREVIOUS
              calendar year's OOS rows (roll-forward) -> qM = σ · q_RM, qA = σ · q_RA at
              levels [0.05, 0.25, 0.5, 0.75, 0.95].
  Conformal : split-conformal multiplicative tail factors (eval_candles.conformal_tail_factor,
              alpha=0.05) fitted on the previous year, applied to the 95 % bounds.

Compared on identical rows: env_combo (σ_combo), env_combo_conf (after conformal), head (LightGBM
candle quantiles from out/preds_v2), base (ATR-14 baseline from out/preds_v2 base_qM_*/base_qm_*).

Metrics: mean pinball (5 levels) for M and A, joint coverage 90/90 and 95/95 (eval_candles),
share of r_h inside [qm_05, qM_95], exceedance of both bounds. Writes reports/exp_envelope_v3.json.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from skuld.eval_candles import conformal_tail_factor, joint_coverage  # noqa: E402
from skuld.metrics import pinball  # noqa: E402
from skuld.panel import load_panel  # noqa: E402
from skuld.volmodels import forward_variance  # noqa: E402
import exp_distrib_v3 as ED  # noqa: E402

LEVELS = np.array([0.05, 0.25, 0.5, 0.75, 0.95])


def _load(root: Path, h: int) -> pd.DataFrame:
    cols = ["ts", "code", "cls", "ix", "close", "high", "low", "ret_1", "rv_5", "rv_10", "rv_20",
            "rv_60", "parkinson_20", "garman_klass_20", "atr_14_pct", f"M_h{h}", f"m_h{h}", f"r_h{h}"]
    p = load_panel("1d", columns=list(dict.fromkeys(cols)))
    p["ts"] = pd.to_datetime(p["ts"], utc=True).dt.as_unit("ns")
    return p.sort_values(["code", "ix"]).reset_index(drop=True)


def _load_preds(root: Path, h: int) -> pd.DataFrame:
    fr = []
    for f in sorted((root / "out" / "preds_v2" / "1d" / f"h{h}").glob("f*_s0.parquet")):
        d = pd.read_parquet(f)
        keep = ["ts", "code", "qM_05", "qM_25", "qM_50", "qM_75", "qM_95",
                "qm_05", "qm_25", "qm_50", "qm_75", "qm_95",
                "base_qM_05", "base_qM_25", "base_qM_50", "base_qM_75", "base_qM_95",
                "base_qm_05", "base_qm_25", "base_qm_50", "base_qm_75", "base_qm_95"]
        d = d[keep].copy()
        d["fold"] = f.stem.split("_s")[0]
        fr.append(d)
    out = pd.concat(fr, ignore_index=True)
    out["ts"] = pd.to_datetime(out["ts"], utc=True).dt.as_unit("ns")
    return out


def _pin_mean(y: np.ndarray, Q: np.ndarray) -> float:
    vals = []
    for j in range(Q.shape[1]):
        ok = np.isfinite(y) & np.isfinite(Q[:, j])
        vals.append(pinball(y[ok], Q[ok, j], float(LEVELS[j])))
    return float(np.mean(vals))


def _metrics(M, A, r, QM, QA, tag: str) -> dict:
    ok = (np.isfinite(M) & np.isfinite(A) & np.isfinite(r) & np.all(np.isfinite(QM), axis=1)
          & np.all(np.isfinite(QA), axis=1))
    M_, A_, r_, QM_, QA_ = M[ok], A[ok], r[ok], QM[ok], QA[ok]
    jc = joint_coverage(M_, A_, QM_, QA_, LEVELS)
    keys = [k for k in jc if k.startswith("joint_")]
    inside = float(np.mean((r_ >= -QA_[:, 0]) & (r_ <= QM_[:, -1])))
    exceed_both = float(np.mean((M_ > QM_[:, -1]) & (A_ > QA_[:, -1])))
    return {"n": int(ok.sum()), "pinball_M": _pin_mean(M_, QM_), "pinball_A": _pin_mean(A_, QA_),
            "joint": {k: float(jc[k]) for k in keys}, "r_inside_90": inside,
            "exceed_both_95": exceed_both}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="D:/SKULD")
    ap.add_argument("--horizons", nargs="+", type=int, default=[5, 20])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    t0 = time.time()
    root = Path(args.root)
    res = {"meta": {"horizons": args.horizons, "levels": LEVELS.tolist(),
                    "calib": "previous calendar year OOS rows; conformal alpha=0.05"}, "horizons": {}}

    for h in args.horizons:
        t1 = time.time()
        panel = _load(root, h)
        fwd = np.full(len(panel), np.nan)
        for _, idx in panel.groupby("code", sort=False).indices.items():
            fwd[idx] = forward_variance(panel["close"].to_numpy("float64")[idx], h)
        panel["fwd"] = fwd
        codes = sorted(panel["code"].unique())
        parts = [ED._forecast_fold(panel, fold, h, codes) for fold in ED.FOLDS["1d"]]
        ev = pd.concat(parts, ignore_index=True)
        ev = ev.rename(columns={f"M_h{h}": "M", f"m_h{h}": "m", f"r_h{h}": "r"})
        ev["A"] = -ev["m"]
        ev["sig"] = np.sqrt(h * np.sqrt(np.maximum(ev["har_var"].to_numpy("float64"), 1e-18)
                                        * np.maximum(ev["sig_mult"].to_numpy("float64") ** 2 / h, 1e-18)))
        ev = ev.merge(_load_preds(root, h), on=["ts", "code", "fold"], how="left")
        ev = ev[np.isfinite(ev["M"].to_numpy("float64")) & np.isfinite(ev["A"].to_numpy("float64"))].reset_index(drop=True)

        M = ev["M"].to_numpy("float64"); A = ev["A"].to_numpy("float64"); r = ev["r"].to_numpy("float64")
        sig = ev["sig"].to_numpy("float64")
        years = ev["ts"].dt.year.to_numpy()
        QMc = np.full((len(ev), 5), np.nan); QAc = np.full((len(ev), 5), np.nan)
        QMcf = np.full((len(ev), 5), np.nan); QAcf = np.full((len(ev), 5), np.nan)
        for Y in sorted(set(years.tolist())):
            cal = (years == (Y - 1)) & np.isfinite(sig) & np.isfinite(M) & np.isfinite(A) & (sig > 0)
            cur = (years == Y) & np.isfinite(sig) & (sig > 0)
            if cal.sum() < 500 or cur.sum() == 0:
                continue
            rm = M[cal] / sig[cal]; ra = A[cal] / sig[cal]
            qrm = np.quantile(rm, LEVELS); qra = np.quantile(ra, LEVELS)
            QMc[cur] = sig[cur, None] * qrm[None, :]
            QAc[cur] = sig[cur, None] * qra[None, :]
            # conformal tail factors on the previous year (bounds at 95 %); rows with a bound only
            cal2 = cal & np.isfinite(QMc[:, -1]) & np.isfinite(QAc[:, -1])
            if cal2.sum() < 500:
                cal2 = cal
                QMc[cal] = sig[cal, None] * qrm[None, :]
                QAc[cal] = sig[cal, None] * qra[None, :]
            fM = conformal_tail_factor(M[cal2], QMc[cal2, -1], alpha=0.05)
            fA = conformal_tail_factor(A[cal2], QAc[cal2, -1], alpha=0.05)
            QMcf[cur] = QMc[cur]
            QAcf[cur] = QAc[cur]
            QMcf[cur, -1] = QMc[cur, -1] * fM
            QAcf[cur, -1] = QAc[cur, -1] * fA

        QMh = ev[["qM_05", "qM_25", "qM_50", "qM_75", "qM_95"]].to_numpy("float64")
        QAh = ev[["qm_05", "qm_25", "qm_50", "qm_75", "qm_95"]].to_numpy("float64")
        QMb = ev[["base_qM_05", "base_qM_25", "base_qM_50", "base_qM_75", "base_qM_95"]].to_numpy("float64")
        QAb = ev[["base_qm_05", "base_qm_25", "base_qm_50", "base_qm_75", "base_qm_95"]].to_numpy("float64")

        out = {}
        for name, qm_, qa_ in (("env_combo", QMc, QAc), ("env_combo_conf", QMcf, QAcf),
                               ("head", QMh, QAh), ("base_ATR14", QMb, QAb)):
            out[name] = _metrics(M, A, r, qm_, qa_, name)
        out["by_fold"] = {}
        for f in ev["fold"].dropna().unique():
            m_ = (ev["fold"] == f).to_numpy()
            out["by_fold"][f] = {}
            for name, qm_, qa_ in (("env_combo_conf", QMcf, QAcf), ("head", QMh, QAh)):
                out["by_fold"][f][name] = _metrics(M[m_], A[m_], r[m_], qm_[m_], qa_[m_], name)["pinball_M"]
        out["elapsed_s"] = round(time.time() - t1, 1)
        res["horizons"][f"h{h}"] = out
        print(f"\n=== h={h} n={out['env_combo']['n']} ===")
        print(f"{'model':16s} {'pinM':>9s} {'pinA':>9s} {'j90/90':>7s} {'j95/95':>7s} {'r_in90':>7s} {'exc_both':>8s}")
        for name, m in out.items():
            if name in ("by_fold", "elapsed_s"):
                continue
            j = m["joint"]
            j90 = j.get("joint_90_90", float("nan")); j95 = j.get("joint_95_95", float("nan"))
            print(f"{name:16s} {m['pinball_M']:9.6f} {m['pinball_A']:9.6f} {j90:7.4f} {j95:7.4f} {m['r_inside_90']:7.4f} {m['exceed_both_95']:8.4f}")
        print("  by_fold pinM:", {k: {kk: round(vv, 6) for kk, vv in v.items() if kk != 'n'} for k, v in out["by_fold"].items()})

    res["_elapsed_s"] = round(time.time() - t0, 1)
    outp = Path(args.out) if args.out else ROOT / "reports" / "exp_envelope_v3.json"
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(res, indent=1, default=str))
    print("wrote", outp, f"({res['_elapsed_s']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
