"""SKULD v3 — Phase 2.1: cross-sectional rank head (LightGBM lambdarank, groups = dates), h=20.

Design (identical to the phase-2 CS head of scripts/exp_rank_cs.py, on the v3 panel):
  - panel: data/panel_v3/1d/*.parquet (31 codes), ix = per-code cumcount, folds FOLDS_1D_V3
    (2017-2026: f1 2017-18, f2 2019-20, f3 2021-22, f4 2023-24, f5 2025-26), purge h=20 via
    skuld.splits.split_panel;
  - target: per-date cross-sectional quantiles K=5 of z_h20_cs = z_h20 - per-date mean
    -> integer labels 0..4 (higher = better), rank(method='first');
  - X = 54 FEATURES_V3 (float32) + categorical code / cls (fixed categories);
  - model: LGBMRanker(objective='lambdarank', PARAMS of the phase-2 CS head), group = per-date row
    counts (rows sorted by (ts, code)), early stopping (50 rounds) on ndcg@10 over the last 15 %
    of dates of the purged train slice (date-disjoint fit / val);
  - control: LGBMRegressor on z_h20_cs with the same X / params / folds / early stopping (l2);
  - diagnostic variant (counted): same ranker with a FIXED 300 trees and NO early stopping
    (chosen on the inner validation only: the validation daily IC of the ranker rises with the
    number of iterations while ndcg@10 early stopping selects 2..34 trees);
  - predictions: out/preds_v3_rank_s0/h20/f{k}_s0.parquet (ts, code, cls, ix, r_h, z_h_cs, scale,
    mu_rank, mu_rank300, mu_mse, fold);
  - evaluation on the v3 harness (evalp.FOLD_BOUNDS = FOLD_BOUNDS_V3):
      score = mu_rank, scale = rv_20*sqrt(20), q=0.15, invvol, spreads_v3, min_names=10;
      daily rank IC, Sharpe, t_hac, alpha t vs EW, hedged rolling Sharpe, folds, DSR at N counted,
      costs x2/x3, permutation null (100 draws, score shuffled within each date);
      same chain for the MSE control and the fixed-300 variant.

Writes reports/exp_v3_rank.json. Counted trials (docs/EXP_V3_APPROACH1.md § Essais comptes):
  1. rank/lambdarank_h20, 2. rank/mse_control_h20, 3. rank/lambdarank_h20_fix300.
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
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import v3a1_common as C  # noqa: E402
from skuld.splits import split_panel  # noqa: E402
from skuld.splits_v3 import FOLDS_1D_V3  # noqa: E402

warnings.filterwarnings("ignore")

H = C.H
PRED_DIR = ROOT / "out" / "preds_v3_rank_s0"
COUNTED = ["rank/lambdarank_h20", "rank/mse_control_h20", "rank/lambdarank_h20_fix300"]
N_TRIALS = len(COUNTED)     # counted trials up to this report (final N is set by the pipeline)
FIXED_ITERS = 300           # diagnostic variant: fixed trees, no early stopping


def train_fold(panel: pd.DataFrame, fold, out_root: Path = PRED_DIR, seed: int = C.SEED,
               n_jobs: int = C.N_JOBS) -> dict:
    """Train the lambdarank head and the MSE control on one fold's purged train slice."""
    import lightgbm as lgb

    t0 = time.time()
    train, test = split_panel(panel, fold, H)
    tr = train.copy()
    ok = (np.isfinite(tr["z_h20_cs"].to_numpy("float64"))
          & np.isfinite(tr["scale"].to_numpy("float64"))
          & (tr["scale"].to_numpy("float64") > 0))
    tr = tr.loc[ok].sort_values(["ts", "code"]).reset_index(drop=True)
    te = test.sort_values(["ts", "code"]).reset_index(drop=True)

    y_lab = C.rank_labels(tr["z_h20_cs"].to_numpy("float64"), tr["ts"], C.K_QUANTILES)
    fit, val = C.inner_split_by_date(tr, C.VAL_FRAC)
    X_fit, X_val, X_test = C.make_X(fit), C.make_X(val), C.make_X(te)
    y_fit = y_lab[fit.index.to_numpy()]
    y_val = y_lab[val.index.to_numpy()]
    z_fit = tr.loc[fit.index, "z_h20_cs"].to_numpy("float64")
    z_val = tr.loc[val.index, "z_h20_cs"].to_numpy("float64")

    ranker = lgb.LGBMRanker(**C.PARAMS, objective="lambdarank", random_state=seed, n_jobs=n_jobs)
    ranker.fit(
        X_fit, y_fit, group=C.group_sizes(fit),
        eval_set=[(X_val, y_val)], eval_group=[C.group_sizes(val)],
        eval_metric="ndcg", eval_at=[C.EVAL_AT],
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)],
    )
    reg = lgb.LGBMRegressor(**C.PARAMS, objective="regression", random_state=seed, n_jobs=n_jobs)
    reg.fit(
        X_fit, z_fit, eval_set=[(X_val, z_val)], eval_metric="l2",
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)],
    )
    # diagnostic variant: fixed number of trees, no early stopping
    p300 = dict(C.PARAMS)
    p300["n_estimators"] = int(FIXED_ITERS)
    ranker300 = lgb.LGBMRanker(**p300, objective="lambdarank", random_state=seed, n_jobs=n_jobs)
    ranker300.fit(X_fit, y_fit, group=C.group_sizes(fit), callbacks=[lgb.log_evaluation(0)])

    mu_rank = ranker.predict(X_test).astype("float64")
    mu_mse = reg.predict(X_test).astype("float64")
    mu_rank300 = ranker300.predict(X_test).astype("float64")
    out = pd.DataFrame({
        "ts": te["ts"].to_numpy(),
        "code": te["code"].astype(str).to_numpy(),
        "cls": te["cls"].astype(str).to_numpy(),
        "ix": te["ix"].to_numpy(),
        "fold": fold.name,
        "r_h": te["r_h20"].to_numpy("float64"),
        "z_h_cs": te["z_h20_cs"].to_numpy("float64"),
        "scale": te["scale"].to_numpy("float64"),
        "mu_rank": mu_rank,
        "mu_rank300": mu_rank300,
        "mu_mse": mu_mse,
    })
    out_path = Path(out_root) / f"h{H}" / f"{fold.name}_s{seed}.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_path, index=False)
    return {
        "fold": fold.name, "status": "ok", "path": str(out_path),
        "n_train_fit": int(len(fit)), "n_train_val": int(len(val)), "n_train_full": int(len(tr)),
        "n_dates_fit": int(fit["ts"].nunique()), "n_dates_val": int(val["ts"].nunique()),
        "n_test": int(len(out)),
        "best_iteration_rank": int(getattr(ranker, "best_iteration_", 0) or 0),
        "best_iteration_mse": int(getattr(reg, "best_iteration_", 0) or 0),
        "fixed_iters_rank300": int(FIXED_ITERS),
        "n_trees": int(ranker.n_estimators_),
        "val_ndcg10": float(ranker.best_score_["valid_0"][f"ndcg@{C.EVAL_AT}"]),
        "val_l2": float(reg.best_score_["valid_0"]["l2"]),
        "pred_std_rank": float(np.std(mu_rank)), "pred_std_rank300": float(np.std(mu_rank300)),
        "pred_std_mse": float(np.std(mu_mse)),
        "elapsed_s": round(time.time() - t0, 1),
    }


def load_preds(pred_dir: Path = PRED_DIR, seed: int = C.SEED) -> pd.DataFrame:
    frames = []
    for f in FOLDS_1D_V3:
        p = Path(pred_dir) / f"h{H}" / f"{f.name}_s{seed}.parquet"
        if p.exists():
            frames.append(pd.read_parquet(p))
    if not frames:
        raise FileNotFoundError(f"no predictions under {pred_dir}/h{H}")
    d = pd.concat(frames, ignore_index=True)
    d["ts"] = pd.to_datetime(d["ts"], utc=True).dt.as_unit("ns")
    return d.sort_values(["ts", "code"]).reset_index(drop=True)


def _n(v, spec: str = "+.3f") -> str:
    return format(float(v), spec) if v is not None and np.isfinite(float(v)) else "n/a"


def _fmt(rec: dict) -> str:
    fs = "/".join(f"{v:+.2f}" if v is not None else "-" for v in (rec.get("fold_sharpe") or {}).values())
    return (f"SR {_n(rec['sharpe'])} t {_n(rec['t_hac'], '+.2f')} a_t {_n(rec['t_alpha'], '+.2f')} "
            f"hedge {_n(rec['hedged_rolling_sharpe'])} beta {_n(rec['beta'])} "
            f"IC {_n(rec['ic'].get('ic'), '+.4f')} (t {_n(rec['ic'].get('t_hac'), '+.2f')}) "
            f"DSR {_n(rec.get('dsr_counted'), '.3f')} "
            f"turn {_n(rec.get('turnover'), '.2f')} folds {fs} null p {_n(rec['null'].get('p_value'), '.3f')}")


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
            print(f"{fold.name} it_rank {rec['best_iteration_rank']}/{rec['n_trees']} "
                  f"ndcg@10 {rec['val_ndcg10']:.4f} it_mse {rec['best_iteration_mse']} "
                  f"l2 {rec['val_l2']:.4f} n_train {rec['n_train_full']} n_test {rec['n_test']} "
                  f"({rec['elapsed_s']}s)", flush=True)

    preds = load_preds(pred_dir, seed=args.seed)
    d_all = preds[preds["ts"].isin(set(reb))].copy()
    out: dict = {
        "meta": {
            "experiment": "SKULD v3 phase 2.1 - cross-sectional rank head, LightGBM lambdarank h=20 (+ MSE control)",
            "worktree": str(ROOT), "git_commit": C.git_commit(), "h": H, "q": C.Q,
            "k_quantiles": C.K_QUANTILES, "eval_at": C.EVAL_AT, "val_frac": C.VAL_FRAC,
            "seed": args.seed, "n_jobs": args.n_jobs,
            "panel": "data/panel_v3/1d (31 codes)", "spreads": "data/spreads_v3.csv",
            "folds": [f.name for f in FOLDS_1D_V3], "folds_bounds": "FOLDS_1D_V3 / FOLD_BOUNDS_V3 (2017-2026)",
            "target": "per-date K=5 quantiles of z_h20_cs = z_h20 - per-date mean -> labels 0..4 (higher better)",
            "features": "54 FEATURES_V3 (float32) + categorical code/cls (fixed CODES_V3/CLASSES_V3 categories)",
            "model_rank": "LGBMRanker objective=lambdarank, PARAMS num_leaves=63 lr=0.05 n_estimators=600 "
                          "min_child_samples=200 subsample=0.8/freq1 colsample_bytree=0.8 reg_lambda=1; "
                          "group=per-date counts; early_stopping(50) ndcg@10 on last 15% dates of purged train",
            "model_mse": "LGBMRegressor objective=regression on z_h20_cs, same X/params/folds, early_stopping(50) l2",
            "model_rank_fix300": f"same LGBMRanker lambdarank with n_estimators={FIXED_ITERS} fixed and NO early "
                                 "stopping (diagnostic variant, chosen on inner validation: validation IC rises "
                                 "with iterations while ndcg@10 early stopping selects 2..34 trees)",
            "score": "mu_rank (raw lambdarank prediction; per-date rank transform is monotone -> same portfolio)",
            "portfolio": "evalp.run_cs_portfolio q=0.15 invvol scale=rv_20*sqrt(20) min_names=10 spreads_v3 cost x1",
            "null": f"permutation, score shuffled within each date, {args.n_perm} draws, seed {args.seed}",
            "n_trials": int(args.n_trials), "counted_trials": COUNTED,
            "preds_dir": str(pred_dir),
            "n_reb_total": int(len(reb)), "n_rows_eval": int(len(d_all)),
            "n_dates_eval": int(d_all["ts"].nunique()),
        },
        "fits": fits,
        "eval": {},
    }
    for name, col in (("rank_lambdarank", "mu_rank"), ("mse_control", "mu_mse"),
                      ("rank_lambdarank_fix300", "mu_rank300")):
        dd = d_all[["ts", "code", "scale", "r_h"]].copy()
        dd["score"] = d_all[col].to_numpy("float64")
        rec = C.portfolio_eval(dd, pret, spreads, n_trials=int(args.n_trials), n_perm=int(args.n_perm),
                               perm_seed=args.seed, tag=name)
        out["eval"][name] = rec
        print(f"{name:16s} {_fmt(rec)}", flush=True)

    out["_elapsed_s"] = round(time.time() - t0, 1)
    outp = Path(args.out) if args.out else ROOT / "reports" / "exp_v3_rank.json"
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print("wrote", outp, f"({out['_elapsed_s']}s)")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-train", action="store_true", help="reuse out/preds_v3_rank_s0")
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
