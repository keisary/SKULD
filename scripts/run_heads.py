"""Train SKULD heads on one (tf, horizon, fold, seed) and store out-of-sample test predictions.

Outputs: out/preds/{tf}/h{h}/{fold}_s{seed}.parquet
Usage:
    python scripts/run_heads.py --tf 1d --horizons 1 5 20 --folds f1 f2 f3 f4 f5 --workers 3 --n-jobs 2
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from skuld.features import FEATURE_COLS, WARMUP  # noqa: E402
from skuld.features_cs import add_cs_features  # noqa: E402
from skuld.models.baselines import QUANTILE_LEVELS  # noqa: E402
from skuld.models.common import DRIFT_PRIOR_K, drift_offset, drift_prior, make_X  # noqa: E402
from skuld.panel import load_panel  # noqa: E402
from skuld.splits import FOLDS, inner_val_split, split_panel  # noqa: E402

PRED_DIR = ROOT / "out" / "preds"
BASE_DIR = ROOT / "out" / "base"
warnings.filterwarnings("ignore")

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

# Regularized direction model without the categorical `code` (approach A2).
PARAMS_SMALL = dict(
    num_leaves=15,
    learning_rate=0.03,
    n_estimators=300,
    min_child_samples=1000,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.6,
    reg_lambda=5.0,
    verbose=-1,
)

DIR_VARIANTS = ("prod", "reg", "prior", "offset")


def _fit_cls(X, y, Xv, yv, objective, n_jobs, seed, params=None):
    import lightgbm as lgb

    base = PARAMS if params is None else params
    params = dict(base, objective=objective, random_state=seed, n_jobs=n_jobs)
    if objective == "multiclass":
        params["num_class"] = 3
    m = lgb.LGBMClassifier(**params)
    m.fit(
        X, y, eval_set=[(Xv, yv)], eval_metric="multi_logloss" if objective == "multiclass" else "binary_logloss",
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)],
    )
    return m


def _fit_reg(X, y, Xv, yv, objective, n_jobs, seed, alpha=None):
    import lightgbm as lgb

    params = dict(PARAMS, objective=objective, random_state=seed, n_jobs=n_jobs)
    if alpha is not None:
        params["alpha"] = float(alpha)
    eval_metric = "l2" if objective == "huber" else "quantile"
    m = lgb.LGBMRegressor(**params)
    m.fit(
        X, y, eval_set=[(Xv, yv)], eval_metric=eval_metric,
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)],
    )
    return m


def run_task(args: tuple) -> dict:
    tf, h, fold_name, seed, n_jobs, subsample, out_root, dir_variant, only_dir, only_cs = args
    t_start = time.time()
    fold = next(f for f in FOLDS[tf] if f.name == fold_name)
    out_path = Path(out_root) / tf / f"h{h}" / f"{fold.name}_s{seed}.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cols = ["ts", "code", "cls", "ix", "close"] + list(FEATURE_COLS) + [
        f"r_h{h}", f"z_h{h}", f"dir_h{h}", f"tb_h{h}", f"M_h{h}", f"m_h{h}",
    ]
    panel = load_panel(tf, columns=cols)
    panel = add_cs_features(panel)
    # cross-sectional targets (relative performance at each timestamp; labels only)
    for _c in (f"r_h{h}", f"z_h{h}"):
        panel[_c + "_cs"] = (panel[_c] - panel.groupby("ts")[_c].transform("mean")).astype("float32")
    panel[f"dir_cs_h{h}"] = np.where(
        np.isfinite(panel[f"z_h{h}_cs"].to_numpy("float64")),
        (panel[f"z_h{h}_cs"].to_numpy("float64") > 0).astype("float32"), np.nan,
    )
    train, test = split_panel(panel, fold, h)
    if len(test) == 0:
        return {"tf": tf, "h": h, "fold": fold_name, "status": "empty_test"}

    train = train.copy()
    test = test.copy()
    train["scale"] = train["rv_20"].astype("float64") * np.sqrt(h)
    test["scale"] = test["rv_20"].astype("float64") * np.sqrt(h)
    test = test[test["scale"] > 0].reset_index(drop=True)
    # keep only rows with warmup passed (features mostly finite)
    train = train[train["rv_20"].notna() & train["rv_60"].notna()].copy()
    train = train.reset_index(drop=True)
    # Drift prior pi on the purged training rows (computed before optional subsampling).
    scale_full = train["scale"].to_numpy("float64")
    ok_full = np.isfinite(scale_full) & (scale_full > 0)
    ok_dir_full = ok_full & train[f"dir_h{h}"].isin([0, 1]).to_numpy()
    prior_test = drift_prior(
        train.loc[ok_dir_full, "code"], train.loc[ok_dir_full, f"dir_h{h}"], test["code"], k=DRIFT_PRIOR_K
    )

    if subsample < 1.0:
        rng = np.random.default_rng(seed + 7919)
        train = train.loc[rng.random(len(train)) < subsample].reset_index(drop=True)
    scale_tr = train["scale"].to_numpy("float64")
    scale_te = test["scale"].to_numpy("float64")
    ok_scale_tr = np.isfinite(scale_tr) & (scale_tr > 0)

    out = pd.DataFrame({
        "ts": test["ts"].to_numpy(),
        "code": test["code"].astype(str).to_numpy(),
        "cls": test["cls"].astype(str).to_numpy(),
        "ix": test["ix"].to_numpy(),
        "r_h": test[f"r_h{h}"].to_numpy(),
        "z_h": test[f"z_h{h}"].to_numpy(),
        "dir_h": test[f"dir_h{h}"].to_numpy(),
        "tb_h": test[f"tb_h{h}"].to_numpy(),
        "M_h": test[f"M_h{h}"].to_numpy(),
        "m_h": test[f"m_h{h}"].to_numpy(),
        "scale": scale_te,
    })

    X_test = make_X(test)

    # ---------------- ① a) triple-barrier multiclass ----------------
    if not only_dir and not only_cs:
        m = ok_scale_tr & train[f"tb_h{h}"].isin([-1, 0, 1]).to_numpy()
        y = train.loc[m, f"tb_h{h}"].map({-1: 0, 0: 1, 1: 2}).to_numpy()
        fit, val = inner_val_split(train.loc[m], 0.15)
        clf = _fit_cls(make_X(fit), fit[f"tb_h{h}"].map({-1: 0, 0: 1, 1: 2}).to_numpy(),
                       make_X(val), val[f"tb_h{h}"].map({-1: 0, 0: 1, 1: 2}).to_numpy(),
                       "multiclass", n_jobs, seed)
        ptb = clf.predict_proba(X_test)
        out["p_tb_bear"], out["p_tb_hold"], out["p_tb_bull"] = ptb[:, 0], ptb[:, 1], ptb[:, 2]
        _tb_tr = train.loc[m, f"tb_h{h}"]
        out["base_p_tb_bear"] = float((_tb_tr == -1).mean())
        out["base_p_tb_hold"] = float((_tb_tr == 0).mean())
        out["base_p_tb_bull"] = float((_tb_tr == 1).mean())

    # ---------------- ① b) binary direction (prod / reg / prior / offset) ----------------
    if only_cs:
        # only the cross-sectional heads are fitted (out/preds_v2 schema: p_dir_cs, mu_z_cs, qz_cs_*)
        base_p_dir = float("nan")
        prior_test = np.full(len(test), np.nan)
        out["base_p_dir"] = base_p_dir
        out["p_dir_prior"] = prior_test
        out["p_dir_offset"] = prior_test
        out["p_dir"] = prior_test
    else:
        m = ok_scale_tr & train[f"dir_h{h}"].isin([0, 1]).to_numpy()
        base_p_dir = float(train.loc[m, f"dir_h{h}"].mean())
        if dir_variant == "prior":
            p_dir = prior_test
        else:
            fit, val = inner_val_split(train.loc[m], 0.15)
            if dir_variant == "reg":
                clf = _fit_cls(make_X(fit, drop_code=True), fit[f"dir_h{h}"].to_numpy("int8"),
                               make_X(val, drop_code=True), val[f"dir_h{h}"].to_numpy("int8"),
                               "binary", n_jobs, seed, params=PARAMS_SMALL)
                p_dir = clf.predict_proba(make_X(test, drop_code=True))[:, 1]
            else:
                clf = _fit_cls(make_X(fit), fit[f"dir_h{h}"].to_numpy("int8"), make_X(val), val[f"dir_h{h}"].to_numpy("int8"),
                               "binary", n_jobs, seed)
                p_dir = clf.predict_proba(X_test)[:, 1]
        out["base_p_dir"] = base_p_dir
        out["p_dir_prior"] = prior_test
        out["p_dir_offset"] = drift_offset(p_dir, prior_test, base_p_dir, w=0.5)
        out["p_dir"] = out["p_dir_offset"] if dir_variant == "offset" else p_dir

    if only_cs:
        # only ① c
        csdir = f"dir_cs_h{h}"
        m = ok_scale_tr & np.isfinite(train[csdir].to_numpy("float64"))
        fit, val = inner_val_split(train.loc[m], 0.15)
        clf = _fit_cls(make_X(fit), fit[csdir].to_numpy("float64").astype("int8"),
                       make_X(val), val[csdir].to_numpy("float64").astype("int8"), "binary", n_jobs, seed)
        out["p_dir_cs"] = clf.predict_proba(X_test)[:, 1]

        zcs = f"z_h{h}_cs"
        m = ok_scale_tr & np.isfinite(train[zcs].to_numpy("float64"))
        fit, val = inner_val_split(train.loc[m], 0.15)
        y = fit[zcs].to_numpy("float64")
        yv = val[zcs].to_numpy("float64")
        out["mu_z_cs"] = _fit_reg(make_X(fit), y, make_X(val), yv, "huber", n_jobs, seed, alpha=1.0).predict(X_test)
        for lvl in QUANTILE_LEVELS:
            q = _fit_reg(make_X(fit), y, make_X(val), yv, "quantile", n_jobs, seed, alpha=lvl)
            out[f"qz_cs_{int(round(lvl * 100)):02d}"] = q.predict(X_test)
        out["r_cs"] = test[f"r_h{h}_cs"].to_numpy()
        out["z_cs"] = test[f"z_h{h}_cs"].to_numpy()

    if not only_dir and not only_cs:
        # ---------------- ① c) cross-sectional targets: relative direction & return ----------------
        csdir = f"dir_cs_h{h}"
        m = ok_scale_tr & np.isfinite(train[csdir].to_numpy("float64"))
        fit, val = inner_val_split(train.loc[m], 0.15)
        clf = _fit_cls(make_X(fit), fit[csdir].to_numpy("float64").astype("int8"),
                       make_X(val), val[csdir].to_numpy("float64").astype("int8"), "binary", n_jobs, seed)
        out["p_dir_cs"] = clf.predict_proba(X_test)[:, 1]

        zcs = f"z_h{h}_cs"
        m = ok_scale_tr & np.isfinite(train[zcs].to_numpy("float64"))
        fit, val = inner_val_split(train.loc[m], 0.15)
        y = fit[zcs].to_numpy("float64")
        yv = val[zcs].to_numpy("float64")
        out["mu_z_cs"] = _fit_reg(make_X(fit), y, make_X(val), yv, "huber", n_jobs, seed, alpha=1.0).predict(X_test)
        for lvl in QUANTILE_LEVELS:
            q = _fit_reg(make_X(fit), y, make_X(val), yv, "quantile", n_jobs, seed, alpha=lvl)
            out[f"qz_cs_{int(round(lvl * 100)):02d}"] = q.predict(X_test)
        out["r_cs"] = test[f"r_h{h}_cs"].to_numpy()
        out["z_cs"] = test[f"z_h{h}_cs"].to_numpy()

        # ---------------- ② return: huber mean + quantiles of z ----------------
        m = ok_scale_tr & np.isfinite(train[f"z_h{h}"].to_numpy("float64"))
        fit, val = inner_val_split(train.loc[m], 0.15)
        y = fit[f"z_h{h}"].to_numpy("float64")
        yv = val[f"z_h{h}"].to_numpy("float64")
        reg = _fit_reg(make_X(fit), y, make_X(val), yv, "huber", n_jobs, seed, alpha=1.0)
        out["mu_z"] = reg.predict(X_test)
        z_tr = train.loc[m, f"z_h{h}"].to_numpy("float64")
        for lvl in QUANTILE_LEVELS:
            q = _fit_reg(make_X(fit), y, make_X(val), yv, "quantile", n_jobs, seed, alpha=lvl)
            out[f"qz_{int(round(lvl * 100)):02d}"] = q.predict(X_test)
            out[f"base_qz_{int(round(lvl * 100)):02d}"] = float(np.quantile(z_tr, lvl))

        # ---------------- ③ candles: excursions M and |m| scaled by sigma_t sqrt(h) ----------------
        for side, col in (("M", f"M_h{h}"), ("m", f"m_h{h}")):
            y_raw = train[col].to_numpy("float64")
            yy = np.abs(y_raw) / np.where(ok_scale_tr, scale_tr, np.nan)
            m = np.isfinite(yy) & ok_scale_tr
            yy = np.clip(yy[m], 0.0, 10.0)
            sub = train.loc[m]
            fit, val = inner_val_split(sub, 0.15)
            y_fit = np.clip(np.abs(fit[col].to_numpy("float64")) / fit["scale"].to_numpy("float64"), 0.0, 10.0)
            y_val = np.clip(np.abs(val[col].to_numpy("float64")) / val["scale"].to_numpy("float64"), 0.0, 10.0)
            for lvl in QUANTILE_LEVELS:
                key = int(round(lvl * 100))
                q = _fit_reg(make_X(fit), y_fit, make_X(val), y_val, "quantile", n_jobs, seed, alpha=lvl)
                out[f"q{side}_{key:02d}"] = q.predict(X_test) * scale_te
                out[f"base_q{side}_{key:02d}"] = float(np.quantile(yy, lvl)) * scale_te

    # ---------------- GARCH baseline (precomputed per fold) ----------------
    gp = BASE_DIR / f"{tf}_{fold.name}_garch.parquet"
    out["ts"] = pd.to_datetime(out["ts"], utc=True).dt.as_unit("ns")
    if gp.exists():
        g = pd.read_parquet(gp)
        g["ts"] = pd.to_datetime(g["ts"], utc=True).dt.as_unit("ns")
        out = out.merge(g, on=["ts", "code"], how="left")
    else:
        out["sigma1"] = np.nan
        out["nu"] = np.nan

    out.to_parquet(out_path, index=False)
    return {
        "tf": tf, "h": h, "fold": fold_name, "seed": seed, "status": "ok",
        "variant": dir_variant, "only_dir": bool(only_dir),
        "n_train": int(len(train)), "n_test": int(len(out)),
        "elapsed_s": round(time.time() - t_start, 1), "path": str(out_path),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tf", default="1d", choices=["1d", "1h"])
    ap.add_argument("--horizons", nargs="+", type=int, default=[1, 5, 20])
    ap.add_argument("--folds", nargs="+", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--n-jobs", type=int, default=3)
    ap.add_argument("--subsample", type=float, default=1.0)
    ap.add_argument("--dir-variant", choices=list(DIR_VARIANTS), default="prod")
    ap.add_argument("--only-dir", action="store_true", help="compute only the direction head (plus prior/offset)")
    ap.add_argument("--only-cs", action="store_true",
                    help="compute only the cross-sectional heads (p_dir_cs, mu_z_cs, qz_cs_*); out/preds_v2 schema")
    ap.add_argument("--out-dir", default=None, help="prediction root (default: out/preds)")
    args = ap.parse_args()

    out_root = PRED_DIR if args.out_dir is None else Path(args.out_dir)
    if not out_root.is_absolute():
        out_root = ROOT / out_root
    fold_names = args.folds or [f.name for f in FOLDS[args.tf]]
    jobs = [
        (args.tf, h, fn, s, args.n_jobs, args.subsample, str(out_root), args.dir_variant, args.only_dir,
         args.only_cs)
        for h in args.horizons for fn in fold_names for s in args.seeds
    ]
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_task, j): j for j in jobs}
        for fut in as_completed(futs):
            r = fut.result()
            results.append(r)
            print(json.dumps(r), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
