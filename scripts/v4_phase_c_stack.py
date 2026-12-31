"""SKULD v4 Phase C — E (stacking OOF) + CQR Mondrian. Écrit oof_E.parquet + reports/v4_phase_c_cqr.json."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
from skuld_v4 import phase_c_pipeline as PL  # noqa: E402

PC = PL.PC
ALPHA = 0.20  # intervalle 80 %


def fold_of(di, folds):
    f_id = np.full(len(di), -1)
    for i, f in enumerate(folds):
        m = (di >= f["test_start"]) & (di <= f["test_end"])
        f_id[m] = i
    return f_id


def main() -> int:
    df, blocks = PL.load_merged()
    di = PL.date_factor(df)
    folds = PL.folds_from_qc()
    fid = fold_of(di, folds)
    blk = df["code"].map(blocks).to_numpy()
    models = [m for m in ("B1", "M1_lgb", "M2_tf") if (PC / f"oof_{m}.parquet").exists()]
    print("models:", models)
    oofs = {m: pd.read_parquet(PC / f"oof_{m}.parquet") for m in models}
    sig0 = oofs[models[0]]
    sigma = {h: sig0[f"sigma_{h}"].to_numpy(float) for h in PL.H_LIST}
    o = df[["ts", "code"]].copy()
    cqr_res = {}
    z05 = stats.t.ppf(0.10, PL.NU_T) * np.sqrt((PL.NU_T - 2) / PL.NU_T)
    z95 = stats.t.ppf(0.90, PL.NU_T) * np.sqrt((PL.NU_T - 2) / PL.NU_T)

    for h in PL.H_LIST:
        for t in PL.TARGETS:
            y = df[f"{t}_bps_{h}"].to_numpy(float)
            M = np.column_stack([oofs[m][f"mu_{h}_{t}"].to_numpy(float) for m in models])
            muE = np.full(len(df), np.nan)
            for i, f in enumerate(folds):
                te = (fid == i)
                past = (fid >= 0) & (fid < i) & np.isfinite(y) & np.isfinite(M).all(axis=1)
                k = M.shape[1]
                if past.sum() > 5000:
                    Xp = M[past]; yp = y[past]
                    def obj(w):
                        return float(np.mean((Xp @ w - yp) ** 2))
                    w0 = np.ones(k) / k
                    cons = {"type": "eq", "fun": lambda w: w.sum() - 1}
                    res = minimize(obj, w0, method="SLSQP", bounds=[(0, 1)] * k, constraints=cons,
                                   options={"maxiter": 200})
                    w = res.x if res.success else w0
                    w = 0.5 * w + 0.5 * w0          # rétrécissement vers équipondéré
                else:
                    w = np.ones(k) / k
                muE[te] = (M[te] @ w)
            o[f"mu_{h}_{t}"] = muE

    for h in PL.H_LIST:
        o[f"sigma_{h}"] = sigma[h]
    o.to_parquet(PC / "oof_E.parquet", index=False)

    # ---- CQR Mondrian sur E (bloc × tercile de σ)
    for h in PL.H_LIST:
        for t in PL.TARGETS:
            y = df[f"{t}_bps_{h}"].to_numpy(float)
            mu = o[f"mu_{h}_{t}"].to_numpy(float)
            s = sigma[h]
            ok = np.isfinite(y) & np.isfinite(mu) & np.isfinite(s) & (s > 0)
            sc = s * np.sqrt((PL.NU_T - 2) / PL.NU_T)
            qlo = mu + sc * z05; qhi = mu + sc * z95
            score = np.maximum(qlo - y, y - qhi)
            # terciles de σ (par fold, depuis les dates passées)
            vol_t = np.full(len(df), np.nan)
            for i in range(len(folds)):
                te = (fid == i)
                past = (fid >= 0) & (fid < i) & np.isfinite(s)
                if past.sum() > 200:
                    a, b = np.quantile(s[past], [1 / 3, 2 / 3])
                    vol_t[te] = np.digitize(s[te], [a, b])
                else:
                    vol_t[te] = 1
            cov_raw, cov_cqr, widths = [], [], []
            for i in range(1, len(folds)):
                te = (fid == i) & ok
                cal = (fid >= 0) & (fid < i) & ok
                adj = np.zeros(len(df))
                for g_key in set(zip(blk[cal].tolist(), vol_t[cal].tolist())):
                    gmask = (blk == g_key[0]) & (vol_t == g_key[1])
                    m_cal = cal & gmask & np.isfinite(score)
                    if m_cal.sum() >= 200:
                        n = int(m_cal.sum())
                        q = np.quantile(score[m_cal], min(1.0, (1 - ALPHA) * (1 + 1 / n)))
                    else:
                        m_all = cal & np.isfinite(score)
                        q = np.quantile(score[m_all], 1 - ALPHA)
                    adj[te & gmask] = q
                lo = qlo[te] - adj[te]; hi = qhi[te] + adj[te]
                cov_raw.append(float(np.mean((y[te] >= qlo[te]) & (y[te] <= qhi[te]))))
                cov_cqr.append(float(np.mean((y[te] >= lo) & (y[te] <= hi))))
                widths.append(float(np.mean(hi - lo)))
            cqr_res[f"{h}_{t}"] = {"cov80_raw": float(np.mean(cov_raw)) if cov_raw else None,
                                   "cov80_cqr": float(np.mean(cov_cqr)) if cov_cqr else None,
                                   "width_cqr_mean": float(np.mean(widths)) if widths else None}
    (ROOT / "reports" / "v4_phase_c_cqr.json").write_text(json.dumps(cqr_res, indent=1), encoding="utf-8")
    print(json.dumps({k: {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items()}
                      for k, v in cqr_res.items() if k.endswith("eps_neut")}, indent=1))
    print("wrote oof_E + cqr json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
