"""W1a: linear (ridge) baseline for the cross-sectional score CS (SKULD phase 2).

For each daily fold (f1..f5) and horizon h in {5, 20}:
  - build the panel exactly as scripts/run_heads.py (add_cs_features + z_h{h}_cs = z_h{h} minus
    its per-date mean), same train/test split, purge and filters;
  - X = numeric features FEATURE_COLS + CS_FEATURES (no `code`, no `cls`), imputed with the
    training median and standardised on train;
  - target = z_h{h}_cs; ridge closed form; alpha chosen on the last 15% of the purged train
    (chronological inner_val_split), then refit on the full train and predict test;
  - save out/preds_ridge/1d/h{h}/f{k}_s0.parquet (ts, code, mu_z_ridge, ...).

Then evaluates:
  (a) daily rank IC (evalp.ic_daily, HAC lag h-1) of mu_z_ridge vs r_h, compared with the GBM
      mu_z_cs from D:/SKULD/out/preds_v2/1d on the exact same rows, per fold and overall;
  (b) P1 portfolio: score = 0.5*(rank mu_z_ridge h5 + rank mu_z_ridge h20) per date, EMA hl=5 per
      code, weights proj_beta_cls (q=0.15, universe 59 names spread_pre2016 <= 15 bps), evaluated
      with exp_cs_seed1.Harness on the clean evalp harness; GBM CS score run on the same rows as
      reference (not counted). One new trial -> N_TRIALS = 191 + 1 = 192.

Writes reports/exp_ridge_cs.json and prints summary tables.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from skuld import evalp  # noqa: E402
from skuld.features import FEATURE_COLS  # noqa: E402
from skuld.features_cs import CS_FEATURES, add_cs_features  # noqa: E402
from skuld.panel import load_panel  # noqa: E402
from skuld.splits import FOLDS, inner_val_split, split_panel  # noqa: E402

N_TRIALS = 192             # 191 (docs/TRIALS.md, wave D2) + 1 new trial (W1a P1 ridge, h5)
N_TRIALS_BEFORE = 191
SR_SD_EMP = 0.0454         # empirical cross-trial per-period SR sd (docs/TRIALS.md, h=5 family)
H_BASE = 5
H_LIST = (5, 20)
Q_DEFAULT = 0.15
HL_DEFAULT = 5.0
VAL_FRAC = 0.15
ALPHA_GRID = [float(a) for a in np.logspace(-1, 8, 19)]
X_COLS = list(FEATURE_COLS) + list(CS_FEATURES)


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=20)
        return out.stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def _fit_ridge_standardised(Z: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    """Ridge on already-centred/standardised Z (no intercept); y centred by caller."""
    p = Z.shape[1]
    XtX = Z.T @ Z
    Xty = Z.T @ y
    return np.linalg.solve(XtX + float(alpha) * np.eye(p, dtype=np.float64), Xty)


def _design(train_df: pd.DataFrame, use: pd.DataFrame, stats: dict | None = None):
    """Median-impute + standardise X (float64). Stats are fitted on train_df when stats is None."""
    Xtr = train_df[X_COLS].to_numpy(dtype=np.float64)
    Xtr = np.where(np.isfinite(Xtr), Xtr, np.nan)
    if stats is None:
        med = np.nanmedian(Xtr, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        Xf = np.where(np.isnan(Xtr), med, Xtr)
        mu = Xf.mean(axis=0)
        sd = Xf.std(axis=0, ddof=0)
        sd = np.where(sd > 1e-12, sd, 1.0)
        stats = {"med": med, "mu": mu, "sd": sd}
    else:
        med, mu, sd = stats["med"], stats["mu"], stats["sd"]
    Xtr = (np.where(np.isnan(Xtr), med, Xtr) - mu) / sd
    Xu = use[X_COLS].to_numpy(dtype=np.float64)
    Xu = np.where(np.isfinite(Xu), Xu, np.nan)
    Xu = (np.where(np.isnan(Xu), med, Xu) - mu) / sd
    return Xtr, Xu, stats


def train_one(fold_name: str, h: int, out_root: Path) -> dict:
    t0 = time.time()
    fold = next(f for f in FOLDS["1d"] if f.name == fold_name)
    out_path = out_root / "1d" / f"h{h}" / f"{fold.name}_s0.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cols = ["ts", "code", "cls", "ix"] + list(FEATURE_COLS) + [f"r_h{h}", f"z_h{h}"]
    panel = load_panel("1d", columns=cols)
    panel = add_cs_features(panel)
    panel[f"z_h{h}_cs"] = (panel[f"z_h{h}"] - panel.groupby("ts")[f"z_h{h}"].transform("mean")).astype("float32")
    train, test = split_panel(panel, fold, h)

    train = train.copy()
    test = test.copy()
    train["scale"] = train["rv_20"].astype("float64") * np.sqrt(h)
    test["scale"] = test["rv_20"].astype("float64") * np.sqrt(h)
    test = test[test["scale"] > 0].reset_index(drop=True)
    train = train[train["rv_20"].notna() & train["rv_60"].notna()].reset_index(drop=True)

    zcs = f"z_h{h}_cs"
    m = np.isfinite(train[zcs].to_numpy("float64"))
    train = train.loc[m].reset_index(drop=True)
    y_all = train[zcs].to_numpy("float64")

    fit, val = inner_val_split(train, VAL_FRAC)
    y_fit = y_all[train.index.get_indexer(fit.index)]
    y_val = y_all[train.index.get_indexer(val.index)]

    Z_fit, Z_val, _ = _design(fit, val)
    ybar = float(y_fit.mean())
    grid = []
    best = (float("inf"), ALPHA_GRID[0])
    for alpha in ALPHA_GRID:
        w = _fit_ridge_standardised(Z_fit, y_fit - ybar, alpha)
        pred_val = Z_val @ w + ybar
        mse = float(np.mean((pred_val - y_val) ** 2))
        grid.append({"alpha": alpha, "val_mse": mse})
        if mse < best[0]:
            best = (mse, alpha)
    best_mse, best_alpha = best

    # refit on full purged train with statistics fitted on the full train
    Z_tr, Z_te, _ = _design(train, test)
    ybar_full = float(y_all.mean())
    w_full = _fit_ridge_standardised(Z_tr, y_all - ybar_full, best_alpha)
    pred = Z_te @ w_full + ybar_full

    out = pd.DataFrame({
        "ts": pd.to_datetime(test["ts"], utc=True).dt.as_unit("ns").to_numpy(),
        "code": test["code"].astype(str).to_numpy(),
        "cls": test["cls"].astype(str).to_numpy(),
        "ix": test["ix"].to_numpy(),
        "r_h": test[f"r_h{h}"].to_numpy(),
        "z_h_cs": test[zcs].to_numpy(),
        "scale": test["scale"].to_numpy(),
        "mu_z_ridge": pred.astype("float64"),
    })
    out.to_parquet(out_path, index=False)

    return {
        "fold": fold_name, "h": h, "status": "ok", "path": str(out_path),
        "n_train_fit": int(len(fit)), "n_train_val": int(len(val)), "n_train_full": int(len(train)),
        "n_test": int(len(out)), "alpha": float(best_alpha), "val_mse": float(best_mse),
        "val_mse_grid": grid,
        "pred_std": float(np.std(pred)), "pred_mean": float(np.mean(pred)),
        "elapsed_s": round(time.time() - t0, 1),
    }


def load_preds(pred_dir: Path, h: int, col: str, extra: list[str]) -> pd.DataFrame:
    frames = []
    for f in sorted((pred_dir / f"h{h}").glob("f*_s0.parquet")):
        cols = ["ts", "code", "fold", col] + extra
        d = pd.read_parquet(f, columns=[c for c in cols if c != "fold"])
        d["fold"] = f.stem.split("_s")[0]
        frames.append(d)
    if not frames:
        raise FileNotFoundError(f"no predictions for h={h} under {pred_dir}")
    d = pd.concat(frames, ignore_index=True)
    d["ts"] = pd.to_datetime(d["ts"], utc=True).dt.as_unit("ns")
    return d


def ic_comparison(ridge_root: Path, v2_root: Path, h: int) -> dict:
    """Daily rank IC of ridge vs GBM mu_z_cs against r_h on the exact same rows."""
    r = load_preds(ridge_root, h, "mu_z_ridge", ["r_h", "scale"])
    g = load_preds(v2_root, h, "mu_z_cs", ["scale"])
    m = r.merge(g[["fold", "ts", "code", "mu_z_cs"]], on=["fold", "ts", "code"], how="inner")
    m = m.rename(columns={"r_h": "ret_h"})
    rec: dict = {"n_rows": int(len(m)), "n_rows_ridge": int(len(r)), "n_rows_gbm": int(len(g))}
    if len(r) != len(m) or len(g) != len(m):
        rec["row_mismatch"] = True
    ic_r = evalp.ic_daily(m, score_col="mu_z_ridge", ret_col="ret_h", lag=h - 1)
    ic_g = evalp.ic_daily(m, score_col="mu_z_cs", ret_col="ret_h", lag=h - 1)
    # per-date IC difference and prediction rank correlation
    diffs, corrs = [], []
    for _ts, grp in m.groupby("ts", sort=True):
        gg = grp[["mu_z_ridge", "mu_z_cs", "ret_h"]].dropna()
        if len(gg) < 5:
            continue
        a = gg["mu_z_ridge"].rank()
        b = gg["mu_z_cs"].rank()
        c = gg["ret_h"].rank()
        ra = a.corr(c)
        rb = b.corr(c)
        if np.isfinite(ra) and np.isfinite(rb):
            diffs.append(float(ra - rb))
        rc = a.corr(b)
        if np.isfinite(rc):
            corrs.append(float(rc))
    d_arr = np.asarray(diffs, dtype=float)
    rec.update({
        "ridge": ic_r, "gbm": ic_g,
        "ic_diff_ridge_minus_gbm": float((ic_r.get("ic") or 0) - (ic_g.get("ic") or 0)),
        "n_dates_diff": int(d_arr.size),
        "frac_dates_ridge_beats_gbm": float((d_arr > 0).mean()) if d_arr.size else None,
        "t_diff_daily": float(d_arr.mean() / (d_arr.std(ddof=1) / np.sqrt(d_arr.size)))
        if d_arr.size > 1 and d_arr.std(ddof=1) > 0 else None,
        "mean_spearman_pred_ridge_vs_gbm": float(np.mean(corrs)) if corrs else None,
        "per_fold": {},
    })
    for fname, gf in m.groupby("fold", sort=True):
        rec["per_fold"][fname] = {
            "n_rows": int(len(gf)),
            "ridge": evalp.ic_daily(gf, score_col="mu_z_ridge", ret_col="ret_h", lag=h - 1),
            "gbm": evalp.ic_daily(gf, score_col="mu_z_cs", ret_col="ret_h", lag=h - 1),
        }
    return rec


def _load_mod():
    spec = importlib.util.spec_from_file_location("exp_cs_seed1", ROOT / "scripts" / "exp_cs_seed1.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_portfolio_frame(ridge_root: Path, v2_root: Path, seed: int = 0) -> pd.DataFrame:
    """Wide daily frame: meta (cls, scale) + mu_z_ridge h5/h20 + GBM mu_z_cs h5/h20."""
    meta = load_preds(v2_root, 5, "mu_z_cs", ["cls", "scale"]).rename(columns={"mu_z_cs": "cs5"})
    c20 = load_preds(v2_root, 20, "mu_z_cs", []).rename(columns={"mu_z_cs": "cs20"})
    r5 = load_preds(ridge_root, 5, "mu_z_ridge", []).rename(columns={"mu_z_ridge": "r5"})
    r20 = load_preds(ridge_root, 20, "mu_z_ridge", []).rename(columns={"mu_z_ridge": "r20"})
    d = meta.merge(c20, on=["fold", "ts", "code"], how="inner")
    d = d.merge(r5, on=["fold", "ts", "code"], how="inner")
    d = d.merge(r20, on=["fold", "ts", "code"], how="inner")
    d = d.drop_duplicates(["ts", "code"], keep="last")
    return d.sort_values(["code", "ts"]).reset_index(drop=True)


def portfolio_eval(ridge_root: Path, v2_root: Path, root: Path, args) -> tuple[dict, pd.DataFrame]:
    CS1 = _load_mod()
    CS1.N_TRIALS = N_TRIALS
    CS1.SR_SD_EMP = SR_SD_EMP
    sp = pd.read_csv(root / "data" / "spreads_pre2016.csv")
    spreads = sp.set_index("code")["spread_bps_med"].astype(float)
    u = sp.loc[sp["spread_bps_med"] <= args.spread_filter]
    codes = sorted(u["code"].unique())
    panel_dir = root / "data" / "panel" / "1d"

    d = build_portfolio_frame(ridge_root, v2_root, seed=0)
    by = d.groupby("ts", observed=True)
    r = lambda col: by[col].rank(pct=True) - 0.5  # noqa: E731
    d["raw_ridge"] = (0.5 * (r("r5") + r("r20"))).astype("float64")
    d["raw_cs"] = (0.5 * (r("cs5") + r("cs20"))).astype("float64")
    d["score_ridge"] = evalp.ema_by_code(d, "raw_ridge", args.hl)
    d["score_cs"] = evalp.ema_by_code(d, "raw_cs", args.hl)

    H = CS1.Harness(root, codes, spreads, panel_dir)
    specs = [
        ("P1_ridge", "score_ridge", True, "W1a NEW trial: P1 ridge score (h5 counted; h20 secondary)"),
        ("P1_cs_ref", "score_cs", False, "reference on same rows: P1 GBM CS (not counted)"),
    ]
    out: dict = {}
    for h in H_LIST:
        for name, col, counted, label in specs:
            c = bool(counted and h == H_BASE)
            rec = H.run(d, col, "proj_beta_cls", h=h, q=args.q, cost_mult=args.cost_mult,
                        counted=c, label=label)
            rec["counted"] = c
            out[f"h{h}/{name}"] = rec
    return out, d


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="D:/SKULD", help="shared data / reference predictions root")
    ap.add_argument("--v2-s0", default=None, help="seed-0 CS preds dir (default <root>/out/preds_v2/1d)")
    ap.add_argument("--out-preds", default=None, help="ridge preds root (default <ROOT>/out/preds_ridge)")
    ap.add_argument("--q", type=float, default=Q_DEFAULT)
    ap.add_argument("--hl", type=float, default=HL_DEFAULT)
    ap.add_argument("--spread-filter", type=float, default=15.0)
    ap.add_argument("--cost-mult", type=float, default=1.0)
    ap.add_argument("--skip-train", action="store_true", help="reuse out/preds_ridge")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    t0 = time.time()
    root = Path(args.root)
    v2_root = Path(args.v2_s0) if args.v2_s0 else root / "out" / "preds_v2" / "1d"
    pred_root = Path(args.out_preds) if args.out_preds else ROOT / "out" / "preds_ridge"
    if not pred_root.is_absolute():
        pred_root = ROOT / pred_root

    fits: dict = {}
    if not args.skip_train:
        for h in H_LIST:
            for fold in FOLDS["1d"]:
                rec = train_one(fold.name, h, pred_root)
                fits[f"h{h}/{fold.name}"] = rec
                print(f"h{h} {fold.name} alpha {rec['alpha']:.3g} val_mse {rec['val_mse']:.5f} "
                      f"n_train {rec['n_train_full']} n_test {rec['n_test']} ({rec['elapsed_s']}s)", flush=True)

    ridge_dir = pred_root / "1d"
    ic = {f"h{h}": ic_comparison(ridge_dir, v2_root, h) for h in H_LIST}
    for h in H_LIST:
        r = ic[f"h{h}"]
        print(f"IC h{h} n {r['n_rows']}: ridge {r['ridge'].get('ic'):+.4f} (t {r['ridge'].get('t_hac'):+.2f}) "
              f"| gbm {r['gbm'].get('ic'):+.4f} (t {r['gbm'].get('t_hac'):+.2f}) "
              f"| diff {r['ic_diff_ridge_minus_gbm']:+.4f} | corr preds {r['mean_spearman_pred_ridge_vs_gbm']:.3f}")

    port, frame = portfolio_eval(ridge_dir, v2_root, root, args)
    for k, rec in port.items():
        print(f"{k:14s} SR {rec['sharpe']:+.3f} t {rec['t_hac']:+.2f} a_t {rec['t_alpha']:+.2f} "
              f"hedge {rec['hedged_rolling_sharpe']:+.3f} beta {rec['beta']:+.3f} "
              f"DSR {rec['dsr_counted'] or 0:.3f} turn {rec['turnover']:.2f} IC {rec['ic']:+.4f} "
              f"n {rec['n_periods']} counted {rec['counted']}")

    outp = Path(args.out) if args.out else ROOT / "reports" / "exp_ridge_cs.json"
    outp.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "meta": {
            "experiment": "W1a: ridge linear baseline for the cross-sectional score CS (z_h_cs target)",
            "root": str(root), "worktree": str(ROOT), "git_commit": git_commit(),
            "tf": "1d", "horizons": list(H_LIST), "h_base_counted": H_BASE,
            "n_features": len(X_COLS), "feature_cols": X_COLS,
            "target": "z_h{h}_cs = z_h{h} - per-date mean (run_heads.py only_cs definition)",
            "model": "ridge closed form on median-imputed features standardised on train (no code, no cls)",
            "alpha_grid": ALPHA_GRID, "val_frac": VAL_FRAC,
            "alpha_selection": "min validation MSE on last 15% of purged train (inner_val_split), refit on full train",
            "q": args.q, "hl": args.hl, "spread_filter": args.spread_filter, "cost_mult": args.cost_mult,
            "n_trials": N_TRIALS, "n_trials_before": N_TRIALS_BEFORE, "sr_sd_emp": SR_SD_EMP,
            "counted_trials": ["P1_ridge (h5)"],
            "pass_criterion": "alpha t_hac > 2 AND hedged rolling Sharpe > 0.5",
            "inputs": {"preds_v2_seed0": str(v2_root), "ridge_preds": str(pred_root),
                       "panel": str(root / "data" / "panel" / "1d")},
            "row_counts": {"portfolio_frame": int(len(frame)), "portfolio_codes": int(frame["code"].nunique())},
        },
        "ridge_fits": fits,
        "ic_daily": ic,
        "portfolio": port,
        "_elapsed_s": round(time.time() - t0, 1),
    }
    outp.write_text(json.dumps(payload, indent=1, default=str))

    print("\n| h | score | Sharpe | t_hac | ann% | maxDD% | turn | beta (t) | alpha t | Sh.couvert | DSR@192 | IC | folds |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for k, rec in port.items():
        fs = "/".join(f"{v:.2f}" if v is not None else "-" for v in (rec.get("fold_sharpe") or {}).values())
        print(f"| {k} | {rec['score_col']} | {rec['sharpe']:+.3f} | {rec['t_hac']:+.2f} | "
              f"{100 * rec['ann_ret']:+.2f} | {100 * rec['maxdd']:+.2f} | {rec['turnover']:.2f} | "
              f"{rec['beta']:+.3f} ({rec['t_beta']:+.2f}) | {rec['t_alpha']:+.2f} | "
              f"{rec['hedged_rolling_sharpe']:+.3f} | {rec['dsr_counted'] or 0:.3f} | {rec['ic']:+.4f} | {fs} |")
    print("\nwrote", outp, f"({payload['_elapsed_s']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
