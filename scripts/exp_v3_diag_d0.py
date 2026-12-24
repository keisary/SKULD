"""SKULD v3 diagnostic wave — D0: calibration / under-fitting of the rank head.

Re-runs the cross-sectional heads (LightGBM lambdarank AND the MSE control) on the v3 panel
with FIXED n_estimators (100/300/600) x learning_rate (0.02/0.05/0.1), NO early stopping on
ndcg@10: max 600 trees are fitted once per (objective, lr, fold) and predictions are taken at
num_iteration = 100/300/600 (identical trees since LightGBM is additive).  Validation daily IC
is recorded at each grid point (and at 13 checkpoints for lr=0.05: learning curve).

Evaluation on the same v3 harness as exp_v3_rank.py: folds FOLDS_1D_V3, h=20, purged
split_panel, run_cs_portfolio(q=0.15, invvol, scale=rv_20*sqrt(20), spreads_v3, min_names=10),
IC/HAC, Sharpe, alpha t vs EW, folds, DSR at N counted, permutation null (100 draws).

Counted trials: 18 configs (each evaluated on the test) -> N = 23 + 18 = 41.
Writes out/preds_v3_diag_d0/h20/f*_s0.parquet, fits metadata, reports/exp_v3_diag_d0.json.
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
PRED_DIR = ROOT / "out" / "preds_v3_diag_d0"
COUNTED = D.countable_d0()
N_TRIALS = D.N_BASE + len(COUNTED)       # 41


def _paths(out_root: Path, fold, seed: int) -> tuple[Path, Path]:
    base = Path(out_root) / f"h{H}"
    return base / f"{fold.name}_s{seed}.parquet", base / f"{fold.name}_s{seed}_meta.json"


def train_fold(panel: pd.DataFrame, fold, out_root: Path = PRED_DIR, seed: int = C.SEED,
               n_jobs: int = C.N_JOBS, overwrite: bool = False) -> dict:
    import lightgbm as lgb

    out_path, meta_path = _paths(out_root, fold, seed)
    if out_path.exists() and meta_path.exists() and not overwrite:
        return json.loads(meta_path.read_text(encoding="utf-8"))

    t0 = time.time()
    tr, fit, val, te = D.prepare_fold(panel, fold)
    y_lab = C.rank_labels(tr["z_h20_cs"].to_numpy("float64"), tr["ts"], C.K_QUANTILES)
    X_fit, X_val, X_test = C.make_X(fit), C.make_X(val), C.make_X(te)
    y_fit = y_lab[fit.index.to_numpy()]
    z_fit = tr.loc[fit.index, "z_h20_cs"].to_numpy("float64")
    z_val = tr.loc[val.index, "z_h20_cs"].to_numpy("float64")
    val_df = pd.DataFrame({"ts": val["ts"].to_numpy(), "z_cs": z_val})
    g_fit = C.group_sizes(fit)

    out = pd.DataFrame({
        "ts": te["ts"].to_numpy(),
        "code": te["code"].astype(str).to_numpy(),
        "cls": te["cls"].astype(str).to_numpy(),
        "ix": te["ix"].to_numpy(),
        "fold": fold.name,
        "r_h": te["r_h20"].to_numpy("float64"),
        "z_h_cs": te["z_h20_cs"].to_numpy("float64"),
        "scale": te["scale"].to_numpy("float64"),
    })
    val_ic: dict[str, float] = {}
    curve: dict[str, dict[str, float]] = {}
    n_fits = 0
    for obj in D.D0_OBJECTIVES:
        for lr in D.D0_GRID_LR:
            m = D.make_lgb(obj, lr, max(D.D0_GRID_N), seed=seed, n_jobs=n_jobs)
            if obj == "lambdarank":
                m.fit(X_fit, y_fit, group=g_fit, callbacks=[lgb.log_evaluation(0)])
            else:
                m.fit(X_fit, z_fit, callbacks=[lgb.log_evaluation(0)])
            n_fits += 1
            print(f"  {fold.name} {D.cfg_name(obj, lr, max(D.D0_GRID_N))}: fit "
                  f"{m.n_estimators_} trees {time.time() - t0:.0f}s", flush=True)
            for n in D.D0_GRID_N:
                name = D.cfg_name(obj, lr, n)
                out[name] = m.predict(X_test, num_iteration=n).astype("float64")
                pv = m.predict(X_val, num_iteration=n).astype("float64")
                vd = val_df.assign(score=pv)
                val_ic[name], _ = D.daily_ic(vd, "score", "z_cs")
            if abs(lr - 0.05) < 1e-12:
                for it in D.CURVE_ITERS:
                    pv = m.predict(X_val, num_iteration=it).astype("float64")
                    vd = val_df.assign(score=pv)
                    ic, _ = D.daily_ic(vd, "score", "z_cs")
                    curve.setdefault(obj, {})[str(it)] = ic

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_path, index=False)
    meta = {
        "fold": fold.name, "status": "ok", "path": str(out_path),
        "n_train_full": int(len(tr)), "n_train_fit": int(len(fit)), "n_train_val": int(len(val)),
        "n_test": int(len(out)), "n_dates_fit": int(fit["ts"].nunique()),
        "n_dates_val": int(val["ts"].nunique()), "n_fits": int(n_fits),
        "val_ic": val_ic, "curve": curve, "elapsed_s": round(time.time() - t0, 1),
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
    panel = C.load_panel()
    spreads = C.load_spreads()
    reb, pret = C.rebalance(panel)

    if not args.skip_train:
        for fold in FOLDS_1D_V3:
            if args.folds and fold.name not in args.folds:
                continue
            rec = train_fold(panel, fold, out_root=pred_dir, seed=args.seed, n_jobs=args.n_jobs,
                             overwrite=args.overwrite)
            mean_ic = float(np.mean(list(rec["val_ic"].values())))
            print(f"{fold.name}: n_fit {rec['n_train_fit']} n_val {rec['n_train_val']} "
                  f"n_test {rec['n_test']} mean_val_ic {mean_ic:+.4f} ({rec['elapsed_s']}s)",
                  flush=True)

    fits = _load_fits(pred_dir, args.seed)
    preds = load_preds(pred_dir, seed=args.seed)
    d_all = preds[preds["ts"].isin(set(reb))].copy()

    # inner-validation summary: mean IC across folds per config + mean learning curve
    val_mean = {}
    for name in COUNTED:
        vals = [fits[f]["val_ic"][name.split("/")[-1]] for f in fits
                if name.split("/")[-1] in fits[f].get("val_ic", {})]
        val_mean[name] = float(np.mean(vals)) if vals else float("nan")
    curve_mean: dict[str, dict[str, float]] = {}
    for obj in D.D0_OBJECTIVES:
        curve_mean[obj] = {}
        for it in D.CURVE_ITERS:
            vals = [fits[f]["curve"][obj][str(it)] for f in fits
                    if obj in fits[f].get("curve", {}) and str(it) in fits[f]["curve"][obj]]
            if vals:
                curve_mean[obj][str(it)] = float(np.mean(vals))
    order = sorted(val_mean, key=lambda k: (-val_mean[k] if np.isfinite(val_mean[k]) else 1e9, k))
    retained = order[0]

    out: dict = {
        "meta": {
            "experiment": "SKULD v3 diag D0 - fixed-tree calibration grid (lambdarank + MSE), h=20",
            "worktree": str(ROOT), "git_commit": C.git_commit(), "h": H, "q": C.Q,
            "k_quantiles": C.K_QUANTILES, "val_frac": C.VAL_FRAC, "seed": args.seed,
            "n_jobs": args.n_jobs,
            "grid_n_estimators": D.D0_GRID_N, "grid_lr": D.D0_GRID_LR,
            "objectives": D.D0_OBJECTIVES, "curve_iters_lr005": D.CURVE_ITERS,
            "early_stopping": "none (fixed n_estimators; 600 trees fitted once per obj/lr/fold, "
                              "predictions at num_iteration 100/300/600)",
            "features": "54 FEATURES_V3 + categorical code/cls",
            "folds": [f.name for f in FOLDS_1D_V3],
            "folds_bounds": "FOLD_BOUNDS_V3 (2017-2026)",
            "portfolio": "evalp.run_cs_portfolio q=0.15 invvol scale=rv_20*sqrt(20) min_names=10 spreads_v3 cost x1",
            "null": f"permutation, score shuffled within each date, {args.n_perm} draws, seed {args.seed}",
            "n_trials": int(args.n_trials), "counted_trials": COUNTED,
            "val_selection_rule": "retained = config with max mean inner-validation daily IC "
                                  "(last 15% dates of purged train), chosen on train/validation only",
            "retained_config": retained, "retained_mean_val_ic": val_mean[retained],
            "preds_dir": str(pred_dir), "n_reb_total": int(len(reb)),
            "n_rows_eval": int(len(d_all)), "n_dates_eval": int(d_all["ts"].nunique()),
        },
        "fits": fits,
        "val_summary": {"mean_val_ic": val_mean, "learning_curve_mean_lr005": curve_mean,
                        "ranking_val_ic": order, "retained_config": retained},
        "eval": {},
    }
    for name in COUNTED:
        col = name.split("/")[-1]
        dd = d_all[["ts", "code", "scale", "r_h"]].copy()
        dd["score"] = d_all[col].to_numpy("float64")
        rec = C.portfolio_eval(dd, pret, spreads, n_trials=int(args.n_trials), n_perm=args.n_perm,
                               perm_seed=args.seed, tag=name)
        out["eval"][name] = rec
        print(f"{col:26s} valIC {val_mean[name]:+.4f} | {D.fmt_rec(rec)}", flush=True)

    out["_elapsed_s"] = round(time.time() - t0, 1)
    outp = Path(args.out) if args.out else ROOT / "reports" / "exp_v3_diag_d0.json"
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print("wrote", outp, f"({out['_elapsed_s']}s)", flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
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
