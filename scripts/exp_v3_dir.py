"""SKULD v3 — Phase 2.3: directional head h=20 (LightGBM binary on the sign of r_h20), calibrated.

Design:
  - panel data/panel_v3/1d (31 codes), folds FOLDS_1D_V3 (2017-2026), purge h=20 via split_panel;
  - target y = 1{r_h20 > 0} (absolute direction, per instrument), rows with finite z_h20_cs/scale;
  - X = 54 FEATURES_V3 + categorical code/cls (same design matrix as 2.1);
  - model: LGBMClassifier(objective='binary', same PARAMS as the 2.1 heads), early stopping (50) on
    binary_logloss over the last 15 % of dates of the purged train slice (date-disjoint fit/val);
  - calibration: Platt (2-parameter logistic on logit(p_raw)) fitted on the inner validation slice
    (held out from the fit slice), applied to the test probabilities -> p_cal;
  - metrics on the out-of-fold test rows (all dates, overlapping h=20 -> HAC lag h-1 where a t-stat
    is reported): pooled AUC, mean per-date AUC, AUC by fold and by class, Brier, Brier skill vs
    the training base rate and vs 0.5, ECE (10 bins, raw and calibrated), hit rate;
  - simple portfolio rule (roadmap 2.3): score = p_cal - 0.5 at the h=20 rebalance dates, evaluated
    on the v3 harness (q=0.15, invvol, spreads_v3, min_names=10).

Predictions: out/preds_v3_dir_s0/h20/f{k}_s0.parquet (ts, code, cls, ix, fold, r_h, scale, y,
p_raw, p_cal, base_rate). Writes reports/exp_v3_dir.json.

Counted trials (docs/EXP_V3_APPROACH1.md § Essais comptes): 9. dir/binary_h20 (1 trial: the head
and its simple portfolio rule).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import v3a1_common as C  # noqa: E402
from skuld.metrics import brier, ece, roc_auc  # noqa: E402
from skuld.splits import split_panel  # noqa: E402
from skuld.splits_v3 import FOLDS_1D_V3  # noqa: E402

warnings.filterwarnings("ignore")

H = C.H
PRED_DIR = ROOT / "out" / "preds_v3_dir_s0"
COUNTED = ["dir/binary_h20"]
N_TRIALS = 10    # 3 (2.1) + 6 (2.2) + 1 (2.3) counted trials up to this report


def _logit(p, eps: float = 1e-6) -> np.ndarray:
    a = np.clip(np.asarray(p, dtype="float64"), eps, 1.0 - eps)
    return np.log(a / (1.0 - a))


def _sigmoid(x) -> np.ndarray:
    x = np.asarray(x, dtype="float64")
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


def platt_fit(p, y) -> tuple[float, float]:
    """2-parameter logistic calibration y ~ sigmoid(a + b*logit(p)) by L-BFGS on the log loss."""
    from scipy.optimize import minimize

    x = _logit(p)
    y = np.asarray(y, dtype="float64")

    def nll(theta):
        z = theta[0] + theta[1] * x
        # stable log-loss
        return float(np.mean(np.logaddexp(0.0, z) - y * z))

    res = minimize(nll, x0=np.array([0.0, 1.0]), method="L-BFGS-B")
    return float(res.x[0]), float(res.x[1])


def train_fold(panel: pd.DataFrame, fold, out_root: Path = PRED_DIR, seed: int = C.SEED,
               n_jobs: int = C.N_JOBS) -> dict:
    import lightgbm as lgb

    t0 = time.time()
    train, test = split_panel(panel, fold, H)
    tr = train.copy()
    ok = (np.isfinite(tr["z_h20_cs"].to_numpy("float64")) & np.isfinite(tr["r_h20"].to_numpy("float64"))
          & np.isfinite(tr["scale"].to_numpy("float64")) & (tr["scale"].to_numpy("float64") > 0))
    tr = tr.loc[ok].sort_values(["ts", "code"]).reset_index(drop=True)
    tr["y"] = (tr["r_h20"].to_numpy("float64") > 0).astype(int)
    te = test.sort_values(["ts", "code"]).reset_index(drop=True)

    fit, val = C.inner_split_by_date(tr, C.VAL_FRAC)
    clf = lgb.LGBMClassifier(**C.PARAMS, objective="binary", random_state=seed, n_jobs=n_jobs)
    clf.fit(C.make_X(fit), fit["y"].to_numpy(), eval_set=[(C.make_X(val), val["y"].to_numpy())],
            eval_metric="binary_logloss",
            callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)])
    p_val = clf.predict_proba(C.make_X(val))[:, 1]
    p_raw = clf.predict_proba(C.make_X(te))[:, 1]
    a, b = platt_fit(p_val, val["y"].to_numpy())
    p_cal = _sigmoid(a + b * _logit(p_raw))
    base = float(tr["y"].mean())

    out = pd.DataFrame({
        "ts": te["ts"].to_numpy(), "code": te["code"].astype(str).to_numpy(),
        "cls": te["cls"].astype(str).to_numpy(), "ix": te["ix"].to_numpy(), "fold": fold.name,
        "r_h": te["r_h20"].to_numpy("float64"), "scale": te["scale"].to_numpy("float64"),
        "y": (te["r_h20"].to_numpy("float64") > 0).astype(int),
        "p_raw": p_raw, "p_cal": p_cal, "base_rate": base,
    })
    out_path = Path(out_root) / f"h{H}" / f"{fold.name}_s{seed}.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_path, index=False)
    return {
        "fold": fold.name, "status": "ok", "path": str(out_path),
        "n_train_fit": int(len(fit)), "n_train_val": int(len(val)), "n_train_full": int(len(tr)),
        "n_test": int(len(out)), "best_iteration": int(getattr(clf, "best_iteration_", 0) or 0),
        "val_logloss": float(clf.best_score_["valid_0"]["binary_logloss"]),
        "platt_a": a, "platt_b": b, "train_base_rate": base, "val_base_rate": float(val["y"].mean()),
        "test_base_rate": float(out["y"].mean()),
        "elapsed_s": round(time.time() - t0, 1),
    }


def load_preds(pred_dir: Path = PRED_DIR, seed: int = C.SEED) -> pd.DataFrame:
    frames = []
    for f in FOLDS_1D_V3:
        p = Path(pred_dir) / f"h{H}" / f"{f.name}_s{seed}.parquet"
        if p.exists():
            frames.append(pd.read_parquet(p))
    if not frames:
        raise FileNotFoundError(f"no directional predictions under {pred_dir}")
    d = pd.concat(frames, ignore_index=True)
    d["ts"] = pd.to_datetime(d["ts"], utc=True).dt.as_unit("ns")
    return d.sort_values(["ts", "code"]).reset_index(drop=True)


def _auc_stats(d: pd.DataFrame, col: str) -> dict:
    y = d["y"].to_numpy()
    p = d[col].to_numpy("float64")
    auc = roc_auc(y, p)
    ics = []
    for _ts, g in d.groupby("ts", observed=True):
        if g["y"].nunique() < 2:
            continue
        a = roc_auc(g["y"].to_numpy(), g[col].to_numpy("float64"))
        if np.isfinite(a):
            ics.append(a)
    arr = np.asarray(ics, dtype=float)
    return {"auc_pooled": float(auc), "n": int(len(d)),
            "auc_daily_mean": float(arr.mean()) if arr.size else None,
            "auc_daily_t": float(arr.mean() / (arr.std(ddof=1) / math.sqrt(arr.size)))
            if arr.size > 1 and arr.std(ddof=1) > 0 else None,
            "n_dates_auc": int(arr.size)}


def _brier_stats(d: pd.DataFrame, col: str, p0_col: str = "base_rate") -> dict:
    y = d["y"].to_numpy()
    p = d[col].to_numpy("float64")
    bs = brier(y, p)
    p0 = d[p0_col].to_numpy("float64")
    bs_ref = float(np.mean((y - p0) ** 2))
    bs_ref05 = float(np.mean((y - 0.5) ** 2))
    return {"brier": float(bs), "brier_skill_vs_base": float(1.0 - bs / bs_ref) if bs_ref > 0 else None,
            "brier_skill_vs_05": float(1.0 - bs / bs_ref05) if bs_ref05 > 0 else None,
            "ece": float(ece(y, p, n_bins=10)),
            "hit_rate": float(np.mean((p > 0.5) == (y == 1))),
            "p_mean": float(np.mean(p))}


def run(args) -> dict:
    t0 = time.time()
    pred_dir = Path(args.out_preds) if args.out_preds else PRED_DIR
    panel = C.load_panel()
    spreads = C.load_spreads()
    reb, pret = C.rebalance(panel)
    fits: dict = {}
    if not args.skip_train:
        for fold in FOLDS_1D_V3:
            if args.folds and fold.name not in args.folds:
                continue
            rec = train_fold(panel, fold, out_root=pred_dir, seed=args.seed, n_jobs=args.n_jobs)
            fits[fold.name] = rec
            print(f"{fold.name} it {rec['best_iteration']} logloss {rec['val_logloss']:.4f} "
                  f"platt a {rec['platt_a']:+.3f} b {rec['platt_b']:+.3f} base {rec['train_base_rate']:.3f} "
                  f"n_train {rec['n_train_full']} n_test {rec['n_test']} ({rec['elapsed_s']}s)", flush=True)

    d = load_preds(pred_dir, seed=args.seed)
    out: dict = {
        "meta": {
            "experiment": "SKULD v3 phase 2.3 - directional head h=20, LightGBM binary on sign(r_h20), Platt calibrated",
            "worktree": str(ROOT), "git_commit": C.git_commit(), "h": H,
            "target": "y = 1{r_h20 > 0} (absolute direction per instrument)",
            "features": "54 FEATURES_V3 + categorical code/cls (same X as 2.1)",
            "model": "LGBMClassifier objective=binary, same PARAMS as 2.1 (num_leaves=63 lr=0.05 n_estimators=600 "
                     "min_child_samples=200 subsample=0.8/freq1 colsample_bytree=0.8 reg_lambda=1), early_stopping(50) "
                     "binary_logloss on the last 15% dates of the purged train slice",
            "calibration": "Platt (a,b) on logit(p_raw) fitted on the inner validation slice, applied to test rows",
            "metrics": "pooled AUC, mean per-date AUC, AUC by fold/class; Brier, Brier skill vs training base rate and "
                       "vs 0.5, ECE (10 bins), hit rate; all out-of-fold test rows (h=20 overlapping)",
            "portfolio_rule": "score = p_cal - 0.5 at the h=20 rebalance dates on the v3 harness (q=0.15 invvol "
                              "scale=rv_20*sqrt(20) spreads_v3 min_names=10)",
            "folds": [f.name for f in FOLDS_1D_V3], "seed": args.seed,
            "n_trials": int(args.n_trials), "counted_trials": COUNTED,
            "n_rows": int(len(d)), "n_dates": int(d["ts"].nunique()),
        },
        "fits": fits,
        "metrics": {},
        "by_fold": {},
        "by_class": {},
    }
    for col in ("p_raw", "p_cal"):
        rec = {"auc": _auc_stats(d, col), "brier": _brier_stats(d, col),
               "auc_by_fold": {}, "auc_by_class": {},
               "brier_by_fold": {}}
        for fname, g in d.groupby("fold", sort=True):
            rec["auc_by_fold"][fname] = _auc_stats(g, col)
            rec["brier_by_fold"][fname] = _brier_stats(g, col)
        for cname, g in d.groupby("cls", sort=True):
            rec["auc_by_class"][cname] = _auc_stats(g, col)
        out["metrics"][col] = rec
        print(f"{col:6s} AUC {rec['auc']['auc_pooled']:.4f} daily {_n(rec['auc']['auc_daily_mean'], '.4f')} "
              f"Brier {rec['brier']['brier']:.4f} skill_base {_n(rec['brier']['brier_skill_vs_base'], '+.4f')} "
              f"skill_05 {_n(rec['brier']['brier_skill_vs_05'], '+.4f')} ECE {rec['brier']['ece']:.4f} "
              f"hit {rec['brier']['hit_rate']:.4f}", flush=True)
        out["by_fold"][col] = {k: v["auc_pooled"] for k, v in rec["auc_by_fold"].items()}
        out["by_class"][col] = {k: v["auc_pooled"] for k, v in rec["auc_by_class"].items()}

    # simple portfolio rule at the rebalance dates
    dr = d[d["ts"].isin(set(reb))].copy()
    dr["score"] = dr["p_cal"] - 0.5
    rec = C.portfolio_eval(dr[["ts", "code", "scale", "r_h", "score"]], pret, spreads,
                           n_trials=int(args.n_trials), n_perm=int(args.n_perm), perm_seed=args.seed,
                           tag="dir_portfolio_rule")
    out["portfolio_rule"] = rec
    print(f"portfolio(p_cal-0.5) SR {_n(rec['sharpe'])} t {_n(rec['t_hac'], '+.2f')} a_t {_n(rec['t_alpha'], '+.2f')} "
          f"IC {_n(rec['ic'].get('ic'), '+.4f')} DSR {_n(rec.get('dsr_counted'), '.3f')} n {rec.get('n_periods')}", flush=True)

    out["_elapsed_s"] = round(time.time() - t0, 1)
    outp = Path(args.out) if args.out else ROOT / "reports" / "exp_v3_dir.json"
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print("wrote", outp, f"({out['_elapsed_s']}s)")
    return out


def _n(v, spec: str = "+.3f") -> str:
    return format(float(v), spec) if v is not None and np.isfinite(float(v)) else "n/a"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--folds", nargs="+", default=None)
    ap.add_argument("--out-preds", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=C.SEED)
    ap.add_argument("--n-jobs", type=int, default=C.N_JOBS)
    ap.add_argument("--n-perm", type=int, default=100)
    ap.add_argument("--n-trials", type=int, default=N_TRIALS)
    args = ap.parse_args()
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
