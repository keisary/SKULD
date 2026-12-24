"""SKULD v3 diagnostic wave — D1: cross-asset features (drivers, lead-lag, spreads, rolling
correlations/betas, proxy DXY, distance-to-SMA in ATR units), evaluated with the D0 head.

Features added locally (src/skuld/features_v3.py untouched):
  - global drivers from data/bars/1d (bid close, dow<=4): USA500, USATECH, XAU-USD,
    LIGHT.CMD-USD (WTI), BRENT.CMD-USD, USTBOND.TR-USD, BUND.TR-EUR, UKGILT.TR-GBP
    (VOL.IDX-USD excluded: starts 2022-10) -> r1, r5, r1 lag1, r1 lag5 broadcast by date;
  - spreads/ratios: log(XAU/XAG), log(WTI/Brent) levels + 5d (and 20d) changes; driver-vs-basket
    return spreads (S&P and gold minus 31-name basket mean);
  - 60d rolling correlation and beta of each asset's ret_1 to USA500 and to gold;
  - proxy DXY: mean r1/r5/r20 of USD-JPY, USD-CAD, USD-CHF (USD pairs of the basket);
  - (close - SMA20) / ATR14 per asset.

The D0 head (objective, lr, n_estimators) is read from reports/exp_v3_diag_d0.json
(meta.retained_config, selected on inner validation only). Same training protocol as D0:
fit on the first 85% dates of the purged train slice (inner fit), fixed trees, predict test.
Evaluation on the v3 harness (folds v3, h=20, q=0.15 invvol, spreads_v3, null 100 draws).

Counted trial: 1 (diag/d1/cross_asset_full) -> N = N_D0 + 1.
Writes out/preds_v3_diag_d1/h20/f*_s0.parquet and reports/exp_v3_diag_d1.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "src"), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import v3diag_common as D  # noqa: E402
import v3a1_common as C  # noqa: E402
from skuld.data import load_bars  # noqa: E402
from skuld.splits_v3 import FOLDS_1D_V3  # noqa: E402
from skuld.universe_v3 import CLASSES_V3, CODES_V3  # noqa: E402

warnings.filterwarnings("ignore")

H = C.H
PRED_DIR = ROOT / "out" / "preds_v3_diag_d1"
D0_REPORT = ROOT / "reports" / "exp_v3_diag_d0.json"
N_D0 = D.N_BASE + len(D.countable_d0())      # 41
TRIAL_NAME = "diag/d1/cross_asset_full"
N_TRIALS = N_D0 + 1                            # 42

DRIVERS = [
    ("sp500", "USA500.IDX-USD"),
    ("nasdaq", "USATECH.IDX-USD"),
    ("gold", "XAU-USD"),
    ("wti", "LIGHT.CMD-USD"),
    ("brent", "BRENT.CMD-USD"),
    ("ustbond", "USTBOND.TR-USD"),
    ("bund", "BUND.TR-EUR"),
    ("ukgilt", "UKGILT.TR-GBP"),
]
BOND_DRIVERS = {"ustbond", "bund", "ukgilt"}
USD_PAIRS = ["USD-JPY", "USD-CAD", "USD-CHF"]


def _driver_close(code: str) -> pd.Series:
    b = load_bars(code, "1d")
    b = b[b.index.day_of_week <= 4]
    idx = pd.to_datetime(b.index, utc=True).as_unit("ns")
    s = pd.Series(b["close"].to_numpy("float64"), index=idx, name=code)
    return s[~s.index.duplicated(keep="last")].sort_index()


def _logret(s: pd.Series, k: int = 1) -> pd.Series:
    return np.log(s).diff(k)


def build_cross_asset_features(panel: pd.DataFrame, include_bonds: bool = True):
    """Return (panel_with_new_cols, new_cols, diagnostics). Panel must have ts/code/ret_1/..."""
    panel = panel.sort_values(["ts", "code"]).reset_index(drop=True)
    dates = pd.DatetimeIndex(sorted(panel["ts"].unique()))
    diag: dict = {"drivers": {}, "bond_drivers_included": bool(include_bonds)}

    # date-level driver features
    g = pd.DataFrame(index=dates)
    g.index.name = "ts"
    closes: dict[str, pd.Series] = {}
    for name, code in DRIVERS:
        if not include_bonds and name in BOND_DRIVERS:
            continue
        s = _driver_close(code)
        closes[name] = s
        r1 = _logret(s, 1).reindex(dates)
        r5 = _logret(s, 5).reindex(dates)
        g[f"x_{name}_r1"] = r1.to_numpy("float32")
        g[f"x_{name}_r5"] = r5.to_numpy("float32")
        g[f"x_{name}_r1_lag1"] = r1.shift(1).to_numpy("float32")
        g[f"x_{name}_r1_lag5"] = r1.shift(5).to_numpy("float32")
        diag["drivers"][name] = {
            "code": code, "first": str(s.index.min())[:10], "last": str(s.index.max())[:10],
            "n_bars": int(len(s)),
            "finite_share_2017plus": float(np.isfinite(r1[r1.index >= pd.Timestamp("2017-01-01", tz="UTC")]).mean()),
            "finite_share_all_panel_dates": float(np.isfinite(r1.to_numpy()).mean()),
        }

    # spreads / ratios (driver pairs)
    if "gold" in closes:
        xag = _driver_close("XAG-USD")
        j = pd.concat([closes["gold"].rename("a"), xag.rename("b")], axis=1, join="inner").sort_index()
        lvl = np.log(j["a"] / j["b"]).reindex(dates)
        g["x_goldsilver_log"] = lvl.to_numpy("float32")
        g["x_goldsilver_d5"] = lvl.diff(5).to_numpy("float32")
        g["x_goldsilver_d20"] = lvl.diff(20).to_numpy("float32")
    if "wti" in closes and "brent" in closes:
        j = pd.concat([closes["wti"].rename("a"), closes["brent"].rename("b")], axis=1, join="inner").sort_index()
        lvl = np.log(j["a"] / j["b"]).reindex(dates)
        g["x_wtibrent_log"] = lvl.to_numpy("float32")
        g["x_wtibrent_d5"] = lvl.diff(5).to_numpy("float32")

    # driver-vs-basket return spreads
    basket = panel.groupby("ts", observed=True)[["ret_1", "ret_5"]].mean().reindex(dates)
    for nm in ("sp500", "gold"):
        if f"x_{nm}_r1" in g:
            g[f"x_{nm}_vs_basket_1"] = (g[f"x_{nm}_r1"] - basket["ret_1"]).to_numpy("float32")
            g[f"x_{nm}_vs_basket_5"] = (g[f"x_{nm}_r5"] - basket["ret_5"]).to_numpy("float32")

    # proxy DXY (mean returns of the USD-base pairs of the basket)
    usd = (panel[panel["code"].isin(USD_PAIRS)]
           .groupby("ts", observed=True)[["ret_1", "ret_5", "ret_20"]].mean().reindex(dates))
    for k, s in (("r1", "ret_1"), ("r5", "ret_5"), ("r20", "ret_20")):
        g[f"x_dxy_{k}"] = usd[s].to_numpy("float32")

    # merge date-level features
    panel = panel.merge(g.reset_index(), on="ts", how="left")

    # rolling 60d corr / beta of each asset's ret_1 to USA500 and to gold
    for nm in ("sp500", "gold"):
        col = f"x_{nm}_r1"
        if col not in panel.columns:
            continue
        corr = np.full(len(panel), np.nan)
        beta = np.full(len(panel), np.nan)
        dser = panel[col].to_numpy("float64")
        for _code, idx in panel.groupby("code", sort=False).indices.items():
            x = pd.Series(panel["ret_1"].to_numpy("float64")[idx])
            y = pd.Series(dser[idx])
            corr[idx] = x.rolling(60, min_periods=40).corr(y).to_numpy()
            beta[idx] = (x.rolling(60, min_periods=40).cov(y)
                         / y.rolling(60, min_periods=40).var()).to_numpy()
        panel[f"x_corr60_{nm}"] = corr.astype("float32")
        panel[f"x_beta60_{nm}"] = beta.astype("float32")

    # distance to SMA20 in ATR14 units: needs close (not in v3a1_common.PANEL_COLS)
    if "close" not in panel.columns:
        cl = []
        for c in CODES_V3:
            q = pd.read_parquet(C.PD / f"{c}.parquet", columns=["ts", "code", "close"])
            q["ts"] = pd.to_datetime(q["ts"], utc=True).dt.as_unit("ns")
            q["code"] = q["code"].astype(str)
            cl.append(q)
        cl = pd.concat(cl, ignore_index=True)
        panel = panel.merge(cl, on=["ts", "code"], how="left")
    dist = np.full(len(panel), np.nan)
    for _code, idx in panel.groupby("code", sort=False).indices.items():
        c = panel["close"].to_numpy("float64")[idx]
        atr = panel["atr_14_pct"].to_numpy("float64")[idx] * c
        sma20 = pd.Series(c).rolling(20, min_periods=20).mean().to_numpy()
        with np.errstate(divide="ignore", invalid="ignore"):
            dist[idx] = (c - sma20) / np.where(atr > 0, atr, np.nan)
    panel["x_dist_sma20_atr14"] = dist.astype("float32")

    new_cols = [c for c in panel.columns if c.startswith("x_")]
    diag["n_new_features"] = len(new_cols)
    diag["new_features"] = new_cols
    p17 = panel[panel["ts"] >= pd.Timestamp("2017-01-01", tz="UTC")]
    diag["finite_share_2017plus"] = {c: float(np.isfinite(p17[c].to_numpy("float64")).mean())
                                     for c in new_cols}
    return panel, new_cols, diag


def make_X_ext(df: pd.DataFrame, num_cols: list[str]) -> pd.DataFrame:
    X = df[list(num_cols)].astype("float32").copy()
    X["code"] = pd.Categorical(df["code"].astype(str).to_numpy(), categories=list(CODES_V3))
    X["cls"] = pd.Categorical(df["cls"].astype(str).to_numpy(), categories=list(CLASSES_V3))
    return X


def parse_head(d0_report: Path) -> dict:
    rep = json.loads(Path(d0_report).read_text(encoding="utf-8"))
    name = rep["meta"]["retained_config"]          # e.g. diag/d0/mse_lr0.05_n300 or mse_lr0.05_n300
    short = name.split("/")[-1]
    obj = "lambdarank" if short.startswith("lambdarank") else "mse"
    lr_part, n_part = short.split("_lr")[1].split("_n")
    key = name if name in rep["val_summary"]["mean_val_ic"] else "diag/d0/" + short
    return {"name": short, "objective": obj, "lr": float(lr_part), "n_estimators": int(n_part),
            "mean_val_ic": float(rep["val_summary"]["mean_val_ic"][key])}


def _paths(out_root: Path, fold, seed: int):
    base = Path(out_root) / f"h{H}"
    return base / f"{fold.name}_s{seed}.parquet", base / f"{fold.name}_s{seed}_meta.json"


def train_fold(panel: pd.DataFrame, fold, num_cols: list[str], head: dict,
               out_root: Path = PRED_DIR, seed: int = C.SEED, n_jobs: int = C.N_JOBS,
               shap_rows: int = 0, overwrite: bool = False) -> dict:
    import lightgbm as lgb

    out_path, meta_path = _paths(out_root, fold, seed)
    if out_path.exists() and meta_path.exists() and not overwrite:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    t0 = time.time()
    tr, fit, val, te = D.prepare_fold(panel, fold)
    y_lab = C.rank_labels(tr["z_h20_cs"].to_numpy("float64"), tr["ts"], C.K_QUANTILES)
    X_fit = make_X_ext(fit, num_cols)
    X_val = make_X_ext(val, num_cols)
    X_test = make_X_ext(te, num_cols)
    y_fit = y_lab[fit.index.to_numpy()]
    z_fit = tr.loc[fit.index, "z_h20_cs"].to_numpy("float64")
    z_val = tr.loc[val.index, "z_h20_cs"].to_numpy("float64")

    m = D.make_lgb(head["objective"], head["lr"], head["n_estimators"], seed=seed, n_jobs=n_jobs)
    if head["objective"] == "lambdarank":
        m.fit(X_fit, y_fit, group=C.group_sizes(fit), callbacks=[lgb.log_evaluation(0)])
    else:
        m.fit(X_fit, z_fit, callbacks=[lgb.log_evaluation(0)])
    sc_test = m.predict(X_test).astype("float64")
    sc_val = m.predict(X_val).astype("float64")
    val_ic, _ = D.daily_ic(pd.DataFrame({"ts": val["ts"].to_numpy(), "z_cs": z_val, "score": sc_val}),
                           "score", "z_cs")

    out = pd.DataFrame({
        "ts": te["ts"].to_numpy(), "code": te["code"].astype(str).to_numpy(),
        "cls": te["cls"].astype(str).to_numpy(), "ix": te["ix"].to_numpy(), "fold": fold.name,
        "r_h": te["r_h20"].to_numpy("float64"), "z_h_cs": te["z_h20_cs"].to_numpy("float64"),
        "scale": te["scale"].to_numpy("float64"), "mu": sc_test,
    })
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_path, index=False)

    names = list(X_fit.columns)
    gain = m.booster_.feature_importance(importance_type="gain")
    imp = {str(k): float(v) for k, v in zip(names, gain)}
    shap_abs = {}
    if shap_rows and shap_rows > 0:
        try:
            import shap
            rng = np.random.default_rng(seed)
            k = min(int(shap_rows), len(X_test))
            sel = np.sort(rng.choice(len(X_test), size=k, replace=False))
            ex = shap.TreeExplainer(m)
            sv = ex.shap_values(X_test.iloc[sel])
            if isinstance(sv, list):
                sv = sv[0]
            sv = np.asarray(sv)
            if sv.ndim == 3:
                sv = sv[..., 0]
            shap_abs = {str(c): float(v) for c, v in zip(names, np.abs(sv).mean(axis=0))}
        except Exception as e:  # noqa: BLE001
            shap_abs = {"_error": f"{type(e).__name__}: {e}"}

    meta = {"fold": fold.name, "status": "ok", "path": str(out_path),
            "n_train_fit": int(len(fit)), "n_train_val": int(len(val)), "n_test": int(len(out)),
            "val_ic": float(val_ic), "gain": imp, "shap_abs": shap_abs,
            "elapsed_s": round(time.time() - t0, 1)}
    meta_path.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


def load_preds(pred_dir: Path = PRED_DIR, seed: int = C.SEED) -> pd.DataFrame:
    frames = []
    for f in FOLDS_1D_V3:
        p, _ = _paths(pred_dir, f, seed)
        if p.exists():
            frames.append(pd.read_parquet(p))
    if not frames:
        raise FileNotFoundError(f"no predictions under {pred_dir}/h{H}")
    d = pd.concat(frames, ignore_index=True)
    d["ts"] = pd.to_datetime(d["ts"], utc=True).dt.as_unit("ns")
    return d.sort_values(["ts", "code"]).reset_index(drop=True)


def _load_fits(pred_dir: Path, seed: int) -> dict:
    fits = {}
    for f in FOLDS_1D_V3:
        _, mp = _paths(pred_dir, f, seed)
        if mp.exists():
            fits[f.name] = json.loads(mp.read_text(encoding="utf-8"))
    return fits


def run(args) -> dict:
    t0 = time.time()
    pred_dir = Path(args.out_preds) if args.out_preds else PRED_DIR
    head = parse_head(Path(args.d0_report) if args.d0_report else D0_REPORT)
    panel = C.load_panel()
    panel, new_cols, diag = build_cross_asset_features(panel, include_bonds=True)
    if args.drop_bonds:
        new_cols = [c for c in new_cols if not any(f"_{b}_" in c for b in BOND_DRIVERS)]
    num_cols = list(C.FEATURES_V3) + new_cols
    print(f"D1 head {head['name']} (lr {head['lr']}, n {head['n_estimators']}, val IC {head['mean_val_ic']:+.4f}); "
          f"{len(C.FEATURES_V3)} base + {len(new_cols)} new = {len(num_cols)} numeric features", flush=True)

    if not args.skip_train:
        for fold in FOLDS_1D_V3:
            rec = train_fold(panel, fold, num_cols, head, out_root=pred_dir, seed=args.seed,
                             n_jobs=args.n_jobs, shap_rows=args.shap_rows, overwrite=args.overwrite)
            print(f"{fold.name}: n_fit {rec['n_train_fit']} n_test {rec['n_test']} val_ic {rec['val_ic']:+.4f} "
                  f"({rec['elapsed_s']}s)", flush=True)

    fits = _load_fits(pred_dir, args.seed)
    preds = load_preds(pred_dir, seed=args.seed)
    spreads = C.load_spreads()
    reb, pret = C.rebalance(C.load_panel())
    d_all = preds[preds["ts"].isin(set(reb))].copy()
    dd = d_all[["ts", "code", "scale", "r_h"]].copy()
    dd["score"] = d_all["mu"].to_numpy("float64")
    rec = C.portfolio_eval(dd, pret, spreads, n_trials=int(args.n_trials), n_perm=args.n_perm,
                           perm_seed=args.seed, tag=TRIAL_NAME)
    print(f"{TRIAL_NAME}: {D.fmt_rec(rec)}", flush=True)

    # feature importance aggregated across folds (gain normalized per fold to sum 1; mean over folds)
    gain_share: dict[str, float] = {}
    shap_share: dict[str, float] = {}
    for fname, m in fits.items():
        g = {k: v for k, v in (m.get("gain") or {}).items() if not k.startswith("_")}
        tot = float(sum(g.values()))
        if tot > 0:
            for k, v in g.items():
                gain_share[k] = gain_share.get(k, 0.0) + (v / tot) / len(fits)
        sh = {k: v for k, v in (m.get("shap_abs") or {}).items() if not k.startswith("_")}
        tot_s = float(sum(sh.values()))
        if tot_s > 0:
            for k, v in sh.items():
                shap_share[k] = shap_share.get(k, 0.0) + (v / tot_s) / len(fits)
    gain_rank = sorted(gain_share.items(), key=lambda kv: -kv[1])
    shap_rank = sorted(shap_share.items(), key=lambda kv: -kv[1])

    out: dict = {
        "meta": {
            "experiment": "SKULD v3 diag D1 - cross-asset features + D0 retained head, h=20",
            "worktree": str(ROOT), "git_commit": C.git_commit(), "h": H, "q": C.Q,
            "seed": args.seed, "n_jobs": args.n_jobs,
            "head": head, "d0_report": str(args.d0_report or D0_REPORT),
            "base_features": len(C.FEATURES_V3), "new_features": new_cols,
            "n_numeric_features": len(num_cols), "include_bonds": not bool(args.drop_bonds),
            "drivers": diag["drivers"], "bond_drivers_note": "USTBOND 2018-12+, BUND 2016-05+, "
                                                              "UKGILT 2017-12+; NaN before start handled by LightGBM",
            "vix_note": "VOL.IDX-USD (starts 2022-10) excluded by default per brief",
            "feature_diagnostics": {"finite_share_2017plus": diag["finite_share_2017plus"]},
            "folds": [f.name for f in FOLDS_1D_V3], "folds_bounds": "FOLD_BOUNDS_V3 (2017-2026)",
            "portfolio": "evalp.run_cs_portfolio q=0.15 invvol scale=rv_20*sqrt(20) min_names=10 spreads_v3 cost x1",
            "null": f"permutation, score shuffled within each date, {args.n_perm} draws, seed {args.seed}",
            "n_trials": int(args.n_trials), "trial": TRIAL_NAME,
            "counted_trials": [TRIAL_NAME],
            "n_rows_eval": int(len(d_all)), "n_dates_eval": int(d_all["ts"].nunique()),
        },
        "fits": fits,
        "eval": {TRIAL_NAME: rec},
        "importance_gain_share": dict(gain_rank),
        "importance_shap_abs_share": dict(shap_rank),
        "importance_gain_top40": gain_rank[:40],
        "importance_shap_top40": shap_rank[:40],
        "_elapsed_s": round(time.time() - t0, 1),
    }
    outp = Path(args.out) if args.out else ROOT / "reports" / "exp_v3_diag_d1.json"
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print("top gain:", ", ".join(f"{k}={v:.3f}" for k, v in gain_rank[:12]), flush=True)
    if shap_rank:
        print("top shap:", ", ".join(f"{k}={v:.3f}" for k, v in shap_rank[:12]), flush=True)
    print("wrote", outp, f"({out['_elapsed_s']}s)", flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--drop-bonds", action="store_true")
    ap.add_argument("--d0-report", default=None)
    ap.add_argument("--out-preds", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=C.SEED)
    ap.add_argument("--n-jobs", type=int, default=C.N_JOBS)
    ap.add_argument("--n-perm", type=int, default=100)
    ap.add_argument("--n-trials", type=int, default=N_TRIALS)
    ap.add_argument("--shap-rows", type=int, default=0)
    args = ap.parse_args()
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
