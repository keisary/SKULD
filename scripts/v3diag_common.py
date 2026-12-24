"""Shared helpers for the SKULD v3 diagnostic wave (scripts/exp_v3_diag_d*.py).

Builds on scripts/v3a1_common.py (panel, X, labels, harness). No shared file is modified.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT / "src"), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import v3a1_common as C  # noqa: E402

N_BASE = 23                      # counted trials before the diagnostic wave (TRIALS_V3 + a2g)
D0_GRID_N = [100, 300, 600]
D0_GRID_LR = [0.02, 0.05, 0.1]
D0_OBJECTIVES = ["lambdarank", "mse"]
CURVE_ITERS = [10, 20, 30, 50, 75, 100, 150, 200, 250, 300, 400, 500, 600]


def cfg_name(obj: str, lr: float, n: int) -> str:
    return f"{obj}_lr{float(lr):g}_n{int(n)}"


def countable_d0() -> list[str]:
    return [f"diag/d0/{cfg_name(o, lr, n)}" for o in D0_OBJECTIVES for lr in D0_GRID_LR
            for n in D0_GRID_N]


def daily_ic(df: pd.DataFrame, score_col: str, target_col: str) -> tuple[float, int]:
    """Mean per-date Spearman IC between score and target (>= 5 names per date)."""
    ics = []
    for _ts, g in df.groupby("ts", observed=True, sort=True):
        gg = g[[score_col, target_col]].replace([np.inf, -np.inf], np.nan).dropna()
        if len(gg) < 5:
            continue
        if gg[score_col].nunique() < 2 or gg[target_col].nunique() < 2:
            continue
        r = gg[score_col].rank().corr(gg[target_col].rank())
        if np.isfinite(r):
            ics.append(float(r))
    if not ics:
        return float("nan"), 0
    return float(np.mean(ics)), int(len(ics))


def make_lgb(objective: str, lr: float, n_estimators: int, seed: int = C.SEED,
             n_jobs: int = C.N_JOBS, **over):
    """LightGBM estimator with the phase-2 CS params, objective in {lambdarank, mse, multiclass}."""
    import lightgbm as lgb

    p = dict(C.PARAMS)
    p["learning_rate"] = float(lr)
    p["n_estimators"] = int(n_estimators)
    p.setdefault("force_col_wise", True)  # speed only, no model change
    p.update(over)
    if objective == "lambdarank":
        return lgb.LGBMRanker(**p, objective="lambdarank", random_state=seed, n_jobs=n_jobs)
    if objective == "mse":
        return lgb.LGBMRegressor(**p, objective="regression", random_state=seed, n_jobs=n_jobs)
    if objective == "multiclass":
        return lgb.LGBMClassifier(**p, objective="multiclass", random_state=seed, n_jobs=n_jobs)
    raise ValueError(f"unknown objective {objective!r}")


def load_panel_ext(extra_cols=()) -> pd.DataFrame:
    """Same as C.load_panel() but also loads ``extra_cols`` (e.g. r_h5, tb_h20)."""
    import sys as _sys
    from skuld.universe_v3 import CODES_V3 as _CODES

    cols = list(dict.fromkeys(list(C.PANEL_COLS) + [str(c) for c in extra_cols]))
    parts = [pd.read_parquet(C.PD / f"{c}.parquet", columns=cols) for c in _CODES]
    p = pd.concat(parts, ignore_index=True)
    p["ts"] = pd.to_datetime(p["ts"], utc=True).dt.as_unit("ns")
    p["code"] = p["code"].astype(str)
    p["cls"] = p["cls"].astype(str)
    p = p.sort_values(["code", "ts"]).reset_index(drop=True)
    p["ix"] = p.groupby("code", observed=True).cumcount().astype("int64")
    p["z_h20_cs"] = (p["z_h20"] - p.groupby("ts", observed=True)["z_h20"].transform("mean")).astype("float64")
    p["scale"] = p["rv_20"].astype("float64") * np.sqrt(float(C.H))
    return p


def prepare_fold(panel: pd.DataFrame, fold):
    """Purged (tr, fit, val, test) for one fold, rows sorted by (ts, code)."""
    from skuld.splits import split_panel

    train, test = split_panel(panel, fold, C.H)
    tr = train.copy()
    ok = (np.isfinite(tr["z_h20_cs"].to_numpy("float64"))
          & np.isfinite(tr["scale"].to_numpy("float64"))
          & (tr["scale"].to_numpy("float64") > 0))
    tr = tr.loc[ok].sort_values(["ts", "code"]).reset_index(drop=True)
    te = test.sort_values(["ts", "code"]).reset_index(drop=True)
    fit, val = C.inner_split_by_date(tr, C.VAL_FRAC)
    return tr, fit, val, te


def fmt_rec(rec: dict) -> str:
    def n(v, spec="+.3f"):
        return format(float(v), spec) if v is not None and np.isfinite(float(v)) else "n/a"
    fs = "/".join(f"{v:+.2f}" if v is not None else "-"
                  for v in (rec.get("fold_sharpe") or {}).values())
    return (f"SR {n(rec['sharpe'])} t {n(rec['t_hac'], '+.2f')} a_t {n(rec['t_alpha'], '+.2f')} "
            f"beta {n(rec['beta'])} IC {n(rec['ic'].get('ic'), '+.4f')} "
            f"(t {n(rec['ic'].get('t_hac'), '+.2f')}) DSR {n(rec.get('dsr_counted'), '.3f')} "
            f"turn {n(rec.get('turnover'), '.2f')} folds {fs} null p {n(rec['null'].get('p_value'), '.3f')}")
