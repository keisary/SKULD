"""SKULD v3 diagnostic wave — D2: alternative labels, same head / same harness.

Two label variants on the 54 FEATURES_V3 (same folds, same fixed-tree hyper-parameters as the
head retained in D0, selected on inner validation):
  1. risk-adjusted 5d return: risk5 = r_h5 / (rv_20 * sqrt(5)); per-date cross-sectional rank.
     - objective mse: target = per-date percentile rank - 0.5 (continuous);
     - objective lambdarank: K=5 quantile labels of risk5 per date.
  2. triple-barrier tb_h20: 3-class classification (1 / 0 / -1); rows with tb == -2 (same-bar
     double touch, 25 rows in the whole panel = 0.018 %) are EXCLUDED from training (and NaN);
     score = P(+1) - P(-1) from LGBMClassifier(multiclass).
Evaluation of both scores on the v3 harness against r_h20 (same portfolio rules). Comparator:
the D0 z_h20 baseline of the retained head.

Counted trials: 2 (diag/d2/riskadj5_cs_rank, diag/d2/tb_h20_ev) -> N = N_D0 + 1 (D1) + 2.
Writes out/preds_v3_diag_d2/h20/f*_s0.parquet and reports/exp_v3_diag_d2.json.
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
from skuld.splits_v3 import FOLDS_1D_V3  # noqa: E402

warnings.filterwarnings("ignore")

H = C.H
PRED_DIR = ROOT / "out" / "preds_v3_diag_d2"
D0_REPORT = ROOT / "reports" / "exp_v3_diag_d0.json"
N_BEFORE_D2 = D.N_BASE + len(D.countable_d0()) + 1      # 42 (D0 18 + D1 1)
TRIALS = ["diag/d2/riskadj5_cs_rank", "diag/d2/tb_h20_ev"]
N_TRIALS = N_BEFORE_D2 + len(TRIALS)                    # 44


def parse_head(d0_report: Path) -> dict:
    rep = json.loads(Path(d0_report).read_text(encoding="utf-8"))
    name = rep["meta"]["retained_config"]
    short = name.split("/")[-1]
    key = name if name in rep["val_summary"]["mean_val_ic"] else "diag/d0/" + short
    obj = "lambdarank" if short.startswith("lambdarank") else "mse"
    lr_part, n_part = short.split("_lr")[1].split("_n")
    return {"name": short, "objective": obj, "lr": float(lr_part), "n_estimators": int(n_part),
            "mean_val_ic": float(rep["val_summary"]["mean_val_ic"][key]),
            "baseline_eval": rep["eval"][key]}


def cs_pct_centered(y: np.ndarray, ts) -> np.ndarray:
    s = pd.Series(np.asarray(y, dtype="float64"))
    pct = s.groupby(pd.Series(np.asarray(ts)).to_numpy(), observed=True).rank(method="first", pct=True)
    return (pct.to_numpy("float64") - 0.5)


def _paths(out_root: Path, fold, seed: int):
    base = Path(out_root) / f"h{H}"
    return base / f"{fold.name}_s{seed}.parquet", base / f"{fold.name}_s{seed}_meta.json"


def train_fold(panel: pd.DataFrame, fold, head: dict, out_root: Path = PRED_DIR,
               seed: int = C.SEED, n_jobs: int = C.N_JOBS, overwrite: bool = False) -> dict:
    import lightgbm as lgb

    out_path, meta_path = _paths(out_root, fold, seed)
    if out_path.exists() and meta_path.exists() and not overwrite:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    t0 = time.time()
    tr, _fit0, _val0, te = D.prepare_fold(panel, fold)
    X_test = C.make_X(te)
    obj = head["objective"]

    # ---- label 1: risk-adjusted 5d return, CS rank ------------------------------------
    rv = tr["rv_20"].to_numpy("float64")
    r5 = tr["r_h5"].to_numpy("float64") if "r_h5" in tr.columns else pd.to_numeric(tr["r_h5"], errors="coerce").to_numpy("float64")
    with np.errstate(divide="ignore", invalid="ignore"):
        risk5 = r5 / (rv * np.sqrt(5.0))
    ok1 = np.isfinite(risk5) & np.isfinite(rv) & (rv > 0)
    tr1 = tr.loc[ok1].reset_index(drop=True)
    risk1 = risk5[ok1]
    fit1, val1 = C.inner_split_by_date(tr1, C.VAL_FRAC)
    X_fit1, X_val1 = C.make_X(fit1), C.make_X(val1)
    if obj == "lambdarank":
        y1_all = C.rank_labels(risk1, tr1["ts"], C.K_QUANTILES)
        y_fit1 = y1_all[fit1.index.to_numpy()]
    else:
        y1_all = cs_pct_centered(risk1, tr1["ts"])
        y_fit1 = y1_all[fit1.index.to_numpy()]
    m1 = D.make_lgb(obj, head["lr"], head["n_estimators"], seed=seed, n_jobs=n_jobs)
    if obj == "lambdarank":
        m1.fit(X_fit1, y_fit1, group=C.group_sizes(fit1), callbacks=[lgb.log_evaluation(0)])
    else:
        m1.fit(X_fit1, y_fit1, callbacks=[lgb.log_evaluation(0)])
    mu_risk = m1.predict(X_test).astype("float64")
    print(f"  {fold.name} risk5 ({obj}) fit done {time.time() - t0:.0f}s", flush=True)

    # ---- label 2: triple barrier tb_h20 (3 classes, -2 excluded) ---------------------
    tb = pd.to_numeric(tr["tb_h20"], errors="coerce").to_numpy("float64")
    ok2 = np.isfinite(tb) & (tb >= -1) & (tb <= 1)
    tr2 = tr.loc[ok2].reset_index(drop=True)
    tb2 = tb[ok2]
    y2_all = np.where(tb2 < 0, 0, np.where(tb2 > 0, 2, 1)).astype("int32")  # -1->0, 0->1, +1->2
    fit2, val2 = C.inner_split_by_date(tr2, C.VAL_FRAC)
    X_fit2, X_val2 = C.make_X(fit2), C.make_X(val2)
    y_fit2 = y2_all[fit2.index.to_numpy()]
    m2 = D.make_lgb("multiclass", head["lr"], head["n_estimators"], seed=seed, n_jobs=n_jobs)
    m2.fit(X_fit2, y_fit2, callbacks=[lgb.log_evaluation(0)])
    proba = m2.predict_proba(X_test).astype("float64")
    cls = list(m2.classes_)
    p_neg = proba[:, cls.index(0)]
    p_pos = proba[:, cls.index(2)]
    mu_tb = p_pos - p_neg
    print(f"  {fold.name} tb_h20 (multiclass, classes {cls}) fit done {time.time() - t0:.0f}s", flush=True)

    out = pd.DataFrame({
        "ts": te["ts"].to_numpy(), "code": te["code"].astype(str).to_numpy(),
        "cls": te["cls"].astype(str).to_numpy(), "ix": te["ix"].to_numpy(), "fold": fold.name,
        "r_h": te["r_h20"].to_numpy("float64"), "z_h_cs": te["z_h20_cs"].to_numpy("float64"),
        "scale": te["scale"].to_numpy("float64"),
        "mu_risk5": mu_risk, "mu_tb": mu_tb,
    })
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_path, index=False)

    meta = {
        "fold": fold.name, "status": "ok", "path": str(out_path),
        "n_train_fit_risk5": int(len(fit1)), "n_train_fit_tb": int(len(fit2)),
        "n_test": int(len(out)), "classes": [int(c) for c in cls],
        "tb_train_counts": {str(int(k)): int(v) for k, v in
                            zip(*np.unique(y_fit2, return_counts=True))},
        "n_tb_ambiguous_excluded": int((tb == -2).sum()),
        "pred_std_risk5": float(np.std(mu_risk)), "pred_std_tb": float(np.std(mu_tb)),
        "elapsed_s": round(time.time() - t0, 1),
    }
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
    panel = D.load_panel_ext(["r_h5", "tb_h20"])
    print(f"D2 head {head['name']} (lr {head['lr']}, n {head['n_estimators']})", flush=True)
    if not args.skip_train:
        for fold in FOLDS_1D_V3:
            rec = train_fold(panel, fold, head, out_root=pred_dir, seed=args.seed,
                             n_jobs=args.n_jobs, overwrite=args.overwrite)
            print(f"{fold.name}: n_test {rec['n_test']} std_risk {rec['pred_std_risk5']:.3f} "
                  f"std_tb {rec['pred_std_tb']:.3f} ({rec['elapsed_s']}s)", flush=True)

    fits = _load_fits(pred_dir, args.seed)
    preds = load_preds(pred_dir, seed=args.seed)
    spreads = C.load_spreads()
    reb, pret = C.rebalance(C.load_panel())
    d_all = preds[preds["ts"].isin(set(reb))].copy()

    out: dict = {
        "meta": {
            "experiment": "SKULD v3 diag D2 - alternative labels (risk-adjusted 5d CS rank, triple barrier tb_h20)",
            "worktree": str(ROOT), "git_commit": C.git_commit(), "h": H, "q": C.Q,
            "seed": args.seed, "n_jobs": args.n_jobs, "head": {k: v for k, v in head.items() if k != "baseline_eval"},
            "d0_report": str(args.d0_report or D0_REPORT),
            "features": "54 FEATURES_V3 + categorical code/cls (same as D0)",
            "label_riskadj5": "risk5 = r_h5 / (rv_20 * sqrt(5)); per-date CS rank: MSE target = pct rank - 0.5, "
                              "lambdarank target = K=5 quantiles (higher = better)",
            "label_tb": "tb_h20 classes 1/0/-1; -2 (same-bar double touch) excluded from training "
                        "(25 rows / 140583 = 0.018 %), NA excluded; score = P(+1) - P(-1)",
            "evaluation_target": "same harness: portfolio on r_h20 (i.e. 20d period returns at rebalance dates), "
                                 "IC vs r_h20",
            "folds": [f.name for f in FOLDS_1D_V3], "folds_bounds": "FOLD_BOUNDS_V3 (2017-2026)",
            "portfolio": "evalp.run_cs_portfolio q=0.15 invvol scale=rv_20*sqrt(20) min_names=10 spreads_v3 cost x1",
            "null": f"permutation, score shuffled within each date, {args.n_perm} draws, seed {args.seed}",
            "n_trials": int(args.n_trials), "counted_trials": TRIALS,
            "baseline_z_h20_retained_head": {
                "name": head["name"],
                "sharpe": head["baseline_eval"].get("sharpe"),
                "ic": head["baseline_eval"].get("ic", {}).get("ic"),
                "t_alpha": head["baseline_eval"].get("t_alpha"),
            },
            "n_rows_eval": int(len(d_all)), "n_dates_eval": int(d_all["ts"].nunique()),
        },
        "fits": fits,
        "eval": {},
        "_elapsed_s": 0.0,
    }
    for name, col in (("diag/d2/riskadj5_cs_rank", "mu_risk5"), ("diag/d2/tb_h20_ev", "mu_tb")):
        dd = d_all[["ts", "code", "scale", "r_h"]].copy()
        dd["score"] = d_all[col].to_numpy("float64")
        rec = C.portfolio_eval(dd, pret, spreads, n_trials=int(args.n_trials), n_perm=args.n_perm,
                               perm_seed=args.seed, tag=name)
        out["eval"][name] = rec
        print(f"{name}: {D.fmt_rec(rec)}", flush=True)
    out["_elapsed_s"] = round(time.time() - t0, 1)
    outp = Path(args.out) if args.out else ROOT / "reports" / "exp_v3_diag_d2.json"
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print("wrote", outp, f"({out['_elapsed_s']}s)", flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--d0-report", default=None)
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
