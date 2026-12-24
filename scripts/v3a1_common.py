"""Shared helpers for SKULD v3 Phase 2 approach A1 (scripts/exp_v3_*.py, v3_pipeline_a1.py).

Contents:
  - panel loading for the 31-instrument v3 panel with the columns used by the A1 heads
    (54 FEATURES_V3, labels r_h20/z_h20, per-code bar index `ix`, per-date centred z_h20_cs,
    scale = rv_20 * sqrt(20));
  - design matrix (numeric features + categorical code/cls), lambdarank labels (K=5 quantiles
    per date), group sizes, date-snapped inner validation split;
  - the evaluation chain on the v3 harness (evalp.FOLD_BOUNDS = FOLD_BOUNDS_V3): CS portfolio
    (q=0.15, invvol, spreads_v3), summarize at N counted, EW benchmark + regression diagnostics,
    daily rank IC, cost x2/x3, permutation null (100 draws, score shuffled within each date).

No shared file (src/skuld/*, data/*, docs/TRIALS_V3.md) is modified: everything here is local to
the wt/v3-a1 worktree.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from skuld import evalp  # noqa: E402
from skuld.features_v3 import FEATURES_V3  # noqa: E402
from skuld.splits_v3 import FOLD_BOUNDS_V3  # noqa: E402
from skuld.universe_v3 import CLASSES_V3, CODES_V3  # noqa: E402

evalp.FOLD_BOUNDS = FOLD_BOUNDS_V3

PD = ROOT / "data" / "panel_v3" / "1d"
SPREADS_CSV = ROOT / "data" / "spreads_v3.csv"
H = 20
Q = 0.15
K_QUANTILES = 5
VAL_FRAC = 0.15
EVAL_AT = 10
SEED = 0
N_JOBS = 4

# Same hyperparameters as the phase-2 CS head (scripts/run_heads.py, scripts/exp_rank_cs.py).
PARAMS = dict(
    num_leaves=63,
    learning_rate=0.05,
    n_estimators=600,
    min_child_samples=200,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    verbose=-1,
)

PANEL_COLS = list(dict.fromkeys(["ts", "code", "cls", "rv_20", "r_h20", "z_h20"] + list(FEATURES_V3)))


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=20)
        return out.stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def load_spreads() -> pd.Series:
    return pd.read_csv(SPREADS_CSV).set_index("code")["spread_bps_med"].astype(float)


def load_panel(codes=None) -> pd.DataFrame:
    """Concatenated 31-code v3 panel with ix, z_h20_cs and scale (rv_20 * sqrt(20))."""
    codes = list(CODES_V3 if codes is None else codes)
    parts = [pd.read_parquet(PD / f"{c}.parquet", columns=PANEL_COLS) for c in codes]
    p = pd.concat(parts, ignore_index=True)
    p["ts"] = pd.to_datetime(p["ts"], utc=True).dt.as_unit("ns")
    p["code"] = p["code"].astype(str)
    p["cls"] = p["cls"].astype(str)
    p = p.sort_values(["code", "ts"]).reset_index(drop=True)
    p["ix"] = p.groupby("code", observed=True).cumcount().astype("int64")
    p["z_h20_cs"] = (p["z_h20"] - p.groupby("ts", observed=True)["z_h20"].transform("mean")).astype("float64")
    p["scale"] = p["rv_20"].astype("float64") * np.sqrt(float(H))
    return p


def make_X(df: pd.DataFrame) -> pd.DataFrame:
    """Design matrix: 54 numeric FEATURES_V3 (float32) + categorical code / cls (fixed categories)."""
    X = df[list(FEATURES_V3)].astype("float32").copy()
    X["code"] = pd.Categorical(df["code"].astype(str).to_numpy(), categories=list(CODES_V3))
    X["cls"] = pd.Categorical(df["cls"].astype(str).to_numpy(), categories=list(CLASSES_V3))
    return X


def rank_labels(z, ts, k: int = K_QUANTILES) -> np.ndarray:
    """Per-date cross-sectional quantile labels 0..k-1 of z (higher z = higher label)."""
    s = pd.Series(np.asarray(z, dtype="float64"))
    pct = s.groupby(pd.Series(np.asarray(ts)).to_numpy(), observed=True).rank(method="first", pct=True)
    lab = np.ceil(pct.to_numpy("float64") * k) - 1.0
    return np.clip(lab, 0, k - 1).astype(np.int32)


def group_sizes(df: pd.DataFrame) -> np.ndarray:
    """Per-date row counts (rows must be sorted by ts)."""
    return df.groupby("ts", sort=True, observed=True).size().to_numpy("int64")


def inner_split_by_date(train: pd.DataFrame, val_frac: float = VAL_FRAC, ts_col: str = "ts"):
    """Chronological split of the last ``val_frac`` of dates (date-disjoint fit / val slices).

    Same role as skuld.splits.inner_val_split (early stopping only) but the cut is snapped to a
    date boundary so no date appears in both the fit and the validation slice.
    """
    dates = np.sort(train[ts_col].unique())
    if len(dates) < 4:
        return train, train.iloc[0:0]
    cut = dates[int(len(dates) * (1.0 - float(val_frac)))]
    fit = train[train[ts_col] < cut]
    val = train[train[ts_col] >= cut]
    if len(val) == 0 or len(fit) == 0:
        return train, train.iloc[0:0]
    return fit, val


def rebalance(panel: pd.DataFrame):
    """(rebalance dates, period returns) on the v3 harness grid."""
    dates = evalp.weekday_dates(panel["ts"])
    reb = evalp.rebalance_dates(dates, H)[:-1]
    pret = evalp.period_returns(PD, CODES_V3, reb)
    return reb, pret


def fold_of_year(year: int) -> str | None:
    for f, (a, b) in FOLD_BOUNDS_V3.items():
        if a <= int(year) <= b:
            return f
    return None


def _sharpe(x, h: int = H) -> float:
    s = pd.Series(x).dropna()
    if len(s) < 3 or s.std(ddof=1) <= 0:
        return float("nan")
    return float(s.mean() / s.std(ddof=1) * np.sqrt(252.0 / float(h)))


def perm_null(d: pd.DataFrame, pret, spreads, n_perm: int = 100, seed: int = 0,
              min_names: int = 10) -> dict:
    """Permutation null: shuffle the score within each date, rebuild weights, same costs."""
    rng = np.random.default_rng(int(seed))
    sharpes = []
    for _ in range(int(n_perm)):
        x = d[["ts", "code", "score", "scale"]].copy()
        x["score"] = x.groupby("ts", observed=True)["score"].transform(lambda s: rng.permutation(s.to_numpy()))
        pnl, _det = evalp.run_cs_portfolio(x, pret, q=Q, weight_mode="invvol", spreads=spreads,
                                           cost_mult=1.0, min_names=int(min_names), scale_col="scale")
        if len(pnl) > 5 and pnl.std(ddof=1) > 0:
            sharpes.append(float(pnl.mean() / pnl.std(ddof=1) * np.sqrt(252.0 / H)))
    arr = np.asarray(sharpes, dtype=float)
    if arr.size == 0:
        return {"n": 0}
    return {"n": int(arr.size), "mean": float(arr.mean()), "sd": float(arr.std(ddof=1)),
            "p95": float(np.quantile(arr, 0.95)), "max": float(arr.max()),
            "sharpes": [float(v) for v in arr]}


def portfolio_eval(d: pd.DataFrame, pret, spreads, n_trials: int, n_perm: int = 100,
                   perm_seed: int = 0, tag: str = "", min_names: int = 10) -> dict:
    """Full v3 harness evaluation of a scored frame d[ts, code, score, scale, r_h]."""
    d = d[["ts", "code", "score", "scale", "r_h"]].copy()
    for c in ("score", "scale"):
        d[c] = d[c].astype("float64")
    ok = np.isfinite(d["score"].to_numpy()) & np.isfinite(d["scale"].to_numpy()) & (d["scale"].to_numpy() > 0)
    d = d.loc[ok].sort_values(["ts", "code"]).reset_index(drop=True)

    pnl, detail = evalp.run_cs_portfolio(d[["ts", "code", "score", "scale"]], pret, q=Q,
                                         weight_mode="invvol", spreads=spreads, cost_mult=1.0,
                                         min_names=int(min_names), scale_col="scale")
    st = evalp.summarize(pnl, detail, h=H, n_trials=int(n_trials))
    bench, bdet = evalp.ew_benchmark(d[["ts", "code"]], pret, spreads=spreads, cost_mult=1.0)
    bst = evalp.summarize(bench, bdet, h=H)
    diag = evalp.regression_diagnostics(pnl, bench, h=H)
    ic = evalp.ic_daily(d, score_col="score", ret_col="r_h", lag=H - 1)

    # per-fold IC
    years = pd.DatetimeIndex(d["ts"]).year
    ic_by_fold = {}
    for f in FOLD_BOUNDS_V3:
        sel = np.array([fold_of_year(int(y)) == f for y in years])
        if int(sel.sum()) > 20:
            ic_by_fold[f] = evalp.ic_daily(d.loc[sel], score_col="score", ret_col="r_h", lag=H - 1)

    # per-date IC sign share
    ics = []
    for _ts, g in d.groupby("ts", observed=True):
        gg = g[["score", "r_h"]].dropna()
        if len(gg) >= 5:
            r = gg["score"].rank().corr(gg["r_h"].rank())
            if np.isfinite(r):
                ics.append(float(r))
    ica = np.asarray(ics, dtype=float)

    costs = {}
    for cm in (2, 3):
        p2, _d2 = evalp.run_cs_portfolio(d[["ts", "code", "score", "scale"]], pret, q=Q,
                                         weight_mode="invvol", spreads=spreads, cost_mult=float(cm),
                                         min_names=int(min_names), scale_col="scale")
        s2 = evalp.summarize(p2, None, h=H)
        costs[f"x{cm}"] = {"sharpe": s2.get("sharpe"), "t_hac": s2.get("t_hac"), "ann_ret": s2.get("ann_ret")}

    nul = perm_null(d, pret, spreads, n_perm=n_perm, seed=perm_seed, min_names=int(min_names))
    obs = st.get("sharpe")
    if nul.get("n", 0) > 0 and obs is not None and np.isfinite(obs):
        arr = np.asarray(nul.pop("sharpes"), dtype=float)
        nul["obs"] = float(obs)
        nul["frac_ge_obs"] = float(np.mean(arr >= float(obs)))
        nul["p_value"] = float((1.0 + np.sum(arr >= float(obs))) / (arr.size + 1.0))
    hr = diag.get("hedged_rolling") or {}
    rec = {
        "tag": tag, "n_trials": int(n_trials),
        "n_periods": st.get("n_periods"), "sharpe": st.get("sharpe"), "t_hac": st.get("t_hac"),
        "t_naive": st.get("t_naive"), "ann_ret": st.get("ann_ret"), "ann_vol": st.get("ann_vol"),
        "maxdd": st.get("maxdd"), "cum": st.get("cum"), "psr": st.get("psr"),
        "sharpe_ci95": st.get("sharpe_ci95"), "fold_sharpe": st.get("fold_sharpe"),
        "yearly": st.get("yearly"), "turnover": st.get("turnover"),
        "cost_per_period": st.get("cost_per_period"), "gross_sharpe": st.get("gross_sharpe"),
        "dsr_counted": st.get("dsr_counted"), "dsr15": st.get("dsr15"), "dsr30": st.get("dsr30"),
        "dsr50": st.get("dsr50"),
        "alpha": diag.get("alpha"), "t_alpha": diag.get("t_alpha"), "beta": diag.get("beta"),
        "t_beta": diag.get("t_beta"), "r2": diag.get("r2"),
        "hedged_rolling_sharpe": hr.get("sharpe"), "hedged_rolling_t": hr.get("t_hac"),
        "ic": ic, "ic_by_fold": ic_by_fold,
        "ic_pos_share": float(np.mean(ica > 0)) if ica.size else None,
        "n_dates_ic": int(ica.size),
        "costs": costs, "null": nul,
        "bench_same_period": {"sharpe": bst.get("sharpe"), "t_hac": bst.get("t_hac"),
                              "ann_ret": bst.get("ann_ret"), "n_periods": bst.get("n_periods")},
        "n_names_mean": float(d.groupby("ts", observed=True)["code"].count().mean()),
    }
    return rec
