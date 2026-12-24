"""Audit B2 — combinaison non testée : D1 (103 features cross-asset) + D2 (label riskadj5).

Tête = config retenue D0 (mse, lr 0.02, n_estimators 100), entraînée sur 85 % du train purgé
(comme D1/D2), label = r_h5 / (rv_20*sqrt(5)) en rang cross-sectionnel centré.
Évaluation = harnais v3 (evalp, q=0.15, invvol, spreads_v3, fold bounds v3).
Compte 1 essai : audit/combo_d1d2_riskadj5. Sortie : reports/audit_combo_d1d2.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "src"), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import exp_v3_diag_d1 as D1  # noqa: E402
import exp_v3_panel_mlp as E  # noqa: E402
import v3a1_common as C  # noqa: E402
import v3diag_common as D  # noqa: E402
from skuld.splits_v3 import FOLDS_1D_V3  # noqa: E402
from skuld.universe_v3 import CLASSES_V3, CODES_V3  # noqa: E402

OUT = ROOT / "reports" / "audit_combo_d1d2.json"
PRED = ROOT / "out" / "preds_v3_audit_combo_d1d2"
TRIAL = "audit/combo_d1d2_riskadj5"
N_TRIALS = 46


def make_x(df: pd.DataFrame, num_cols: list[str]) -> pd.DataFrame:
    X = df[num_cols].astype("float32").copy()
    X["code"] = pd.Categorical(df["code"].astype(str).to_numpy(), categories=list(CODES_V3))
    X["cls"] = pd.Categorical(df["cls"].astype(str).to_numpy(), categories=list(CLASSES_V3))
    return X


def cs_pct_centered(y: np.ndarray, ts) -> np.ndarray:
    s = pd.Series(np.asarray(y, dtype="float64"))
    pct = s.groupby(pd.Series(np.asarray(ts)).to_numpy(), observed=True).rank(method="first", pct=True)
    return (pct.to_numpy("float64") - 0.5)


def main() -> int:
    t0 = time.time()
    panel = D.load_panel_ext(["r_h5"])
    panel, new_cols, diag = D1.build_cross_asset_features(panel, include_bonds=True)
    num_cols = list(C.FEATURES_V3) + list(new_cols)
    print(f"features: {len(C.FEATURES_V3)} + {len(new_cols)} = {len(num_cols)}", flush=True)

    fits = {}
    for fold in FOLDS_1D_V3:
        tr, fit, val, te = D.prepare_fold(panel, fold)
        rv = tr["rv_20"].to_numpy("float64")
        r5 = tr["r_h5"].to_numpy("float64")
        with np.errstate(divide="ignore", invalid="ignore"):
            risk = r5 / (rv * np.sqrt(5.0))
        ok = np.isfinite(risk) & np.isfinite(rv) & (rv > 0)
        tr1 = tr.loc[ok].reset_index(drop=True)
        y_all = cs_pct_centered(risk[ok], tr1["ts"])
        fit1, val1 = C.inner_split_by_date(tr1, C.VAL_FRAC)
        X_fit = make_x(fit1, num_cols)
        X_val = make_x(val1, num_cols)
        X_test = make_x(te, num_cols)
        y_fit = y_all[fit1.index.to_numpy()]
        m = D.make_lgb("mse", 0.02, 100, seed=0, n_jobs=C.N_JOBS)
        m.fit(X_fit, y_fit, callbacks=[__import__("lightgbm").log_evaluation(0)])
        sc_test = m.predict(X_test).astype("float64")
        sc_val = m.predict(X_val).astype("float64")
        val_ic, _ = D.daily_ic(pd.DataFrame({"ts": val1["ts"].to_numpy(), "y": y_all[val1.index.to_numpy()], "score": sc_val}),
                               "score", "y")
        out = pd.DataFrame({
            "ts": te["ts"].to_numpy(), "code": te["code"].astype(str).to_numpy(),
            "cls": te["cls"].astype(str).to_numpy(), "ix": te["ix"].to_numpy(), "fold": fold.name,
            "r_h": te["r_h20"].to_numpy("float64"), "z_h_cs": te["z_h20_cs"].to_numpy("float64"),
            "scale": te["scale"].to_numpy("float64"), "mu": sc_test,
        })
        PRED.mkdir(parents=True, exist_ok=True)
        out.to_parquet(PRED / f"{fold.name}_s0.parquet", index=False)
        fits[fold.name] = {"n_fit": int(len(fit1)), "n_test": int(len(out)), "val_ic": float(val_ic)}
        print(f"{fold.name}: fit {len(fit1)} test {len(out)} val_ic {val_ic:+.4f}", flush=True)

    preds = pd.concat([pd.read_parquet(PRED / f"{f.name}_s0.parquet") for f in FOLDS_1D_V3], ignore_index=True)
    preds["ts"] = pd.to_datetime(preds["ts"], utc=True)
    spreads = C.load_spreads()
    reb, pret = C.rebalance(C.load_panel())
    d_all = preds[preds["ts"].isin(set(reb))].copy()
    dd = d_all[["ts", "code", "scale", "r_h"]].copy()
    dd["score"] = d_all["mu"].to_numpy("float64")
    rec = C.portfolio_eval(dd, pret, spreads, n_trials=N_TRIALS, n_perm=100, perm_seed=0, tag=TRIAL)
    print(f"{TRIAL}: {D.fmt_rec(rec)}", flush=True)
    out = {"meta": {"date": "2026-12-24", "trial": TRIAL, "n_trials": N_TRIALS,
                    "label": "risk5 = r_h5/(rv_20*sqrt(5)) per-date CS pct rank - 0.5",
                    "features": f"{len(C.FEATURES_V3)} base + {len(new_cols)} cross-asset = {len(num_cols)}",
                    "head": {"objective": "mse", "lr": 0.02, "n_estimators": 100},
                    "folds": fits, "n_rows_eval": int(len(d_all)), "n_dates_eval": int(d_all["ts"].nunique()),
                    "elapsed_s": round(time.time() - t0, 1)},
           "eval": {TRIAL: rec}}
    OUT.write_text(json.dumps(E.clean(out), indent=1, allow_nan=False), encoding="utf-8")
    print("wrote", OUT, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
