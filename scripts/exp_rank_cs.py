"""W1b: ranking objective (LightGBM lambdarank, groups = dates) for the cross-sectional score CS.

For each daily fold (f1..f5) and horizon h in {5, 20}:
  - build the panel exactly as scripts/run_heads.py --only-cs (add_cs_features + z_h{h}_cs =
    z_h{h} minus its per-date mean), same train/test split, purge and filters;
  - X = make_X(fit) (numeric FEATURE_COLS + CS_FEATURES + categorical code/cls), identical
    design matrix as the CS head;
  - label = per-date cross-sectional quantile of z_h{h}_cs discretised to integers 0..K-1
    (K=5, higher = better) via rank(method='first'); group = per-date row counts on rows
    sorted by (ts, code);
  - LightGBM LGBMRanker with the CS-head PARAMS of run_heads.py (num_leaves=63, lr=0.05,
    n_estimators=600, min_child_samples=200, subsample=0.8/freq=1, colsample=0.8, reg_lambda=1),
    early stopping (50 rounds) on the chronological inner_val_split(0.15) validation slice,
    eval metric ndcg@10 (aligned with the q=0.15 portfolio legs);
  - predict test -> out/preds_rank/1d/h{h}/f{k}_s0.parquet (ts, code, cls, ix, r_h, z_h_cs,
    scale, mu_rank).

Then evaluates like W1a (scripts/exp_ridge_cs.py):
  (a) daily rank IC (evalp.ic_daily, HAC lag h-1) of mu_rank vs r_h, compared with the GBM
      regression-head mu_z_cs from D:/SKULD/out/preds_v2/1d on the exact same rows;
  (b) P1 portfolio: score = 0.5*(rank mu_rank h5 + rank mu_rank h20) per date, EMA hl=5 per
      code, weights proj_beta_cls (q=0.15, universe 59 names spread_pre2016 <= 15 bps), evaluated
      with exp_cs_seed1.Harness; GBM CS score on the same rows as reference (not counted).
      One new trial -> N_TRIALS = 192 + 1 = 193.

Writes reports/exp_rank_cs.json and prints summary tables.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from skuld import evalp  # noqa: E402
from skuld.features import FEATURE_COLS  # noqa: E402
from skuld.features_cs import add_cs_features  # noqa: E402
from skuld.models.common import make_X  # noqa: E402
from skuld.panel import load_panel  # noqa: E402
from skuld.splits import FOLDS, inner_val_split, split_panel  # noqa: E402

warnings.filterwarnings("ignore")

N_TRIALS = 193             # 192 (docs/TRIALS.md, wave 1 W1a) + 1 new trial (W1b P1_rank, h5)
N_TRIALS_BEFORE = 192
SR_SD_EMP = 0.0454         # empirical cross-trial per-period SR sd (docs/TRIALS.md, h=5 family)
H_BASE = 5
H_LIST = (5, 20)
Q_DEFAULT = 0.15
HL_DEFAULT = 5.0
VAL_FRAC = 0.15
K_QUANTILES = 5            # label = ceil(rank_pct * K) - 1 in {0..K-1}, higher = better
EVAL_AT = 10               # ndcg@10 for early stopping (~ top/bottom legs at q=0.15)
SEED = 0
N_JOBS = 3

# Same hyperparameters as the CS head in scripts/run_heads.py (PARAMS).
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


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=20)
        return out.stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def rank_labels(z: np.ndarray, ts: pd.Series, k: int) -> np.ndarray:
    """Per-date cross-sectional quantile labels 0..k-1 of z (higher z = higher label)."""
    pct = pd.Series(z, index=ts.index).groupby(ts, observed=True).rank(method="first", pct=True)
    lab = np.ceil(pct.to_numpy("float64") * k) - 1.0
    return np.clip(lab, 0, k - 1).astype(np.int32)


def group_sizes(df: pd.DataFrame) -> np.ndarray:
    """Per-date row counts (rows must be sorted by ts)."""
    return df.groupby("ts", sort=True, observed=True).size().to_numpy("int64")


def train_one(fold_name: str, h: int, out_root: Path, k: int = K_QUANTILES,
              seed: int = SEED, n_jobs: int = N_JOBS) -> dict:
    import lightgbm as lgb

    t0 = time.time()
    fold = next(f for f in FOLDS["1d"] if f.name == fold_name)
    out_path = out_root / "1d" / f"h{h}" / f"{fold.name}_s{seed}.parquet"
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
    scale_tr = train["scale"].to_numpy("float64")
    m = np.isfinite(scale_tr) & (scale_tr > 0) & np.isfinite(train[zcs].to_numpy("float64"))
    train = train.loc[m].sort_values(["ts", "code"]).reset_index(drop=True)
    y_all = rank_labels(train[zcs].to_numpy("float64"), train["ts"], k)

    fit, val = inner_val_split(train, VAL_FRAC)
    y_fit = y_all[fit.index.to_numpy()]
    y_val = y_all[val.index.to_numpy()]

    model = lgb.LGBMRanker(**dict(PARAMS, objective="lambdarank", random_state=seed, n_jobs=n_jobs))
    model.fit(
        make_X(fit), y_fit, group=group_sizes(fit),
        eval_X=make_X(val), eval_y=y_val, eval_group=[group_sizes(val)],
        eval_metric="ndcg", eval_at=[EVAL_AT],
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)],
    )
    pred = model.predict(make_X(test))

    out = pd.DataFrame({
        "ts": pd.to_datetime(test["ts"], utc=True).dt.as_unit("ns").to_numpy(),
        "code": test["code"].astype(str).to_numpy(),
        "cls": test["cls"].astype(str).to_numpy(),
        "ix": test["ix"].to_numpy(),
        "r_h": test[f"r_h{h}"].to_numpy(),
        "z_h_cs": test[zcs].to_numpy(),
        "scale": test["scale"].to_numpy(),
        "mu_rank": pred.astype("float64"),
    })
    out.to_parquet(out_path, index=False)

    best_it = int(getattr(model, "best_iteration_", 0) or 0)
    return {
        "fold": fold_name, "h": h, "status": "ok", "path": str(out_path),
        "n_train_fit": int(len(fit)), "n_train_val": int(len(val)), "n_train_full": int(len(train)),
        "n_dates_fit": int(fit["ts"].nunique()), "n_dates_val": int(val["ts"].nunique()),
        "n_test": int(len(out)), "best_iteration": best_it,
        "n_trees": int(model.n_estimators_),
        "val_ndcg10": float(model.best_score_["valid_0"][f"ndcg@{EVAL_AT}"]),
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


def ic_comparison(rank_root: Path, v2_root: Path, h: int) -> dict:
    """Daily rank IC of mu_rank vs GBM mu_z_cs against r_h on the exact same rows."""
    r = load_preds(rank_root, h, "mu_rank", ["r_h", "scale"])
    g = load_preds(v2_root, h, "mu_z_cs", ["scale"])
    m = r.merge(g[["fold", "ts", "code", "mu_z_cs"]], on=["fold", "ts", "code"], how="inner")
    m = m.rename(columns={"r_h": "ret_h"})
    rec: dict = {"n_rows": int(len(m)), "n_rows_rank": int(len(r)), "n_rows_gbm": int(len(g))}
    if len(r) != len(m) or len(g) != len(m):
        rec["row_mismatch"] = True
    ic_r = evalp.ic_daily(m, score_col="mu_rank", ret_col="ret_h", lag=h - 1)
    ic_g = evalp.ic_daily(m, score_col="mu_z_cs", ret_col="ret_h", lag=h - 1)
    # per-date IC difference and prediction rank correlation
    diffs, corrs = [], []
    for _ts, grp in m.groupby("ts", sort=True):
        gg = grp[["mu_rank", "mu_z_cs", "ret_h"]].dropna()
        if len(gg) < 5:
            continue
        a = gg["mu_rank"].rank()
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
        "rank": ic_r, "gbm": ic_g,
        "ic_diff_rank_minus_gbm": float((ic_r.get("ic") or 0) - (ic_g.get("ic") or 0)),
        "n_dates_diff": int(d_arr.size),
        "frac_dates_rank_beats_gbm": float((d_arr > 0).mean()) if d_arr.size else None,
        "t_diff_daily": float(d_arr.mean() / (d_arr.std(ddof=1) / np.sqrt(d_arr.size)))
        if d_arr.size > 1 and d_arr.std(ddof=1) > 0 else None,
        "mean_spearman_pred_rank_vs_gbm": float(np.mean(corrs)) if corrs else None,
        "per_fold": {},
    })
    for fname, gf in m.groupby("fold", sort=True):
        rec["per_fold"][fname] = {
            "n_rows": int(len(gf)),
            "rank": evalp.ic_daily(gf, score_col="mu_rank", ret_col="ret_h", lag=h - 1),
            "gbm": evalp.ic_daily(gf, score_col="mu_z_cs", ret_col="ret_h", lag=h - 1),
        }
    return rec


def _load_mod():
    spec = importlib.util.spec_from_file_location("exp_cs_seed1", ROOT / "scripts" / "exp_cs_seed1.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_portfolio_frame(rank_root: Path, v2_root: Path) -> pd.DataFrame:
    """Wide daily frame: meta (cls, scale) + mu_rank h5/h20 + GBM mu_z_cs h5/h20."""
    meta = load_preds(v2_root, 5, "mu_z_cs", ["cls", "scale"]).rename(columns={"mu_z_cs": "cs5"})
    c20 = load_preds(v2_root, 20, "mu_z_cs", []).rename(columns={"mu_z_cs": "cs20"})
    r5 = load_preds(rank_root, 5, "mu_rank", []).rename(columns={"mu_rank": "r5"})
    r20 = load_preds(rank_root, 20, "mu_rank", []).rename(columns={"mu_rank": "r20"})
    d = meta.merge(c20, on=["fold", "ts", "code"], how="inner")
    d = d.merge(r5, on=["fold", "ts", "code"], how="inner")
    d = d.merge(r20, on=["fold", "ts", "code"], how="inner")
    d = d.drop_duplicates(["ts", "code"], keep="last")
    return d.sort_values(["code", "ts"]).reset_index(drop=True)


def portfolio_eval(rank_root: Path, v2_root: Path, root: Path, args) -> tuple[dict, pd.DataFrame]:
    CS1 = _load_mod()
    CS1.N_TRIALS = N_TRIALS
    CS1.SR_SD_EMP = SR_SD_EMP
    sp = pd.read_csv(root / "data" / "spreads_pre2016.csv")
    spreads = sp.set_index("code")["spread_bps_med"].astype(float)
    u = sp.loc[sp["spread_bps_med"] <= args.spread_filter]
    codes = sorted(u["code"].unique())
    panel_dir = root / "data" / "panel" / "1d"

    d = build_portfolio_frame(rank_root, v2_root)
    by = d.groupby("ts", observed=True)
    r = lambda col: by[col].rank(pct=True) - 0.5  # noqa: E731
    d["raw_rank"] = (0.5 * (r("r5") + r("r20"))).astype("float64")
    d["raw_cs"] = (0.5 * (r("cs5") + r("cs20"))).astype("float64")
    d["score_rank"] = evalp.ema_by_code(d, "raw_rank", args.hl)
    d["score_cs"] = evalp.ema_by_code(d, "raw_cs", args.hl)

    H = CS1.Harness(root, codes, spreads, panel_dir)
    specs = [
        ("P1_rank", "score_rank", True, "W1b NEW trial: P1 lambdarank score (h5 counted; h20 secondary)"),
        ("P1_cs_ref", "score_cs", False, "reference on same rows: P1 GBM CS regression head (not counted)"),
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
    ap.add_argument("--out-preds", default=None, help="rank preds root (default <ROOT>/out/preds_rank)")
    ap.add_argument("--horizons", nargs="+", type=int, default=list(H_LIST))
    ap.add_argument("--folds", nargs="+", default=None)
    ap.add_argument("--k", type=int, default=K_QUANTILES)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--n-jobs", type=int, default=N_JOBS)
    ap.add_argument("--q", type=float, default=Q_DEFAULT)
    ap.add_argument("--hl", type=float, default=HL_DEFAULT)
    ap.add_argument("--spread-filter", type=float, default=15.0)
    ap.add_argument("--cost-mult", type=float, default=1.0)
    ap.add_argument("--skip-train", action="store_true", help="reuse out/preds_rank")
    ap.add_argument("--skip-portfolio", action="store_true", help="IC comparison only")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    t0 = time.time()
    root = Path(args.root)
    v2_root = Path(args.v2_s0) if args.v2_s0 else root / "out" / "preds_v2" / "1d"
    pred_root = Path(args.out_preds) if args.out_preds else ROOT / "out" / "preds_rank"
    if not pred_root.is_absolute():
        pred_root = ROOT / pred_root
    fold_names = args.folds or [f.name for f in FOLDS["1d"]]

    fits: dict = {}
    if not args.skip_train:
        for h in args.horizons:
            for fn in fold_names:
                rec = train_one(fn, h, pred_root, k=args.k, seed=args.seed, n_jobs=args.n_jobs)
                fits[f"h{h}/{fn}"] = rec
                print(f"h{h} {fn} best_it {rec['best_iteration']}/{rec['n_trees']} "
                      f"val_ndcg@{EVAL_AT} {rec['val_ndcg10']:.4f} n_train {rec['n_train_full']} "
                      f"n_test {rec['n_test']} ({rec['elapsed_s']}s)", flush=True)

    rank_dir = pred_root / "1d"
    ic = {f"h{h}": ic_comparison(rank_dir, v2_root, h) for h in args.horizons if not args.skip_portfolio}
    for h in sorted(ic):
        r = ic[f"h{h}"]
        print(f"IC h{h} n {r['n_rows']}: rank {r['rank'].get('ic'):+.4f} (t {r['rank'].get('t_hac'):+.2f}) "
              f"| gbm {r['gbm'].get('ic'):+.4f} (t {r['gbm'].get('t_hac'):+.2f}) "
              f"| diff {r['ic_diff_rank_minus_gbm']:+.4f} | corr preds {r['mean_spearman_pred_rank_vs_gbm']:.3f}")

    port, frame = ({}, None)
    if not args.skip_portfolio:
        port, frame = portfolio_eval(rank_dir, v2_root, root, args)
        for k, rec in port.items():
            print(f"{k:14s} SR {rec['sharpe']:+.3f} t {rec['t_hac']:+.2f} a_t {rec['t_alpha']:+.2f} "
                  f"hedge {rec['hedged_rolling_sharpe']:+.3f} beta {rec['beta']:+.3f} "
                  f"DSR {rec['dsr_counted'] or 0:.3f} turn {rec['turnover']:.2f} IC {rec['ic']:+.4f} "
                  f"n {rec['n_periods']} counted {rec['counted']}")

    outp = Path(args.out) if args.out else ROOT / "reports" / "exp_rank_cs.json"
    outp.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "meta": {
            "experiment": "W1b: lambdarank objective (groups = dates) for the cross-sectional score CS",
            "root": str(root), "worktree": str(ROOT), "git_commit": git_commit(),
            "tf": "1d", "horizons": list(args.horizons), "h_base_counted": H_BASE,
            "target": "z_h{h}_cs = z_h{h} - per-date mean (run_heads.py only_cs definition)",
            "label": f"per-date quantile of z_h{{h}}_cs -> int 0..{args.k - 1} via "
                     f"rank(method='first') (higher = better), K={args.k}",
            "group": "per-date row counts, rows sorted by (ts, code)",
            "model": "LightGBM LGBMRanker, objective=lambdarank, PARAMS of run_heads.py CS head "
                     "(num_leaves=63, lr=0.05, n_estimators=600, min_child_samples=200, "
                     "subsample=0.8/freq=1, colsample_bytree=0.8, reg_lambda=1)",
            "features": "make_X: FEATURE_COLS + CS_FEATURES + categorical code/cls (same X as CS head)",
            "early_stopping": f"inner_val_split({VAL_FRAC}) chronological slice, ndcg@{EVAL_AT}, "
                              f"stopping rounds 50; fit on the fit slice only (same protocol as the CS head)",
            "seed": args.seed, "k_quantiles": args.k, "eval_at": EVAL_AT,
            "q": args.q, "hl": args.hl, "spread_filter": args.spread_filter, "cost_mult": args.cost_mult,
            "n_trials": N_TRIALS, "n_trials_before": N_TRIALS_BEFORE, "sr_sd_emp": SR_SD_EMP,
            "counted_trials": ["P1_rank (h5)"],
            "pass_criterion": "alpha t_hac > 2 AND hedged rolling Sharpe > 0.5",
            "inputs": {"preds_v2_seed0": str(v2_root), "rank_preds": str(pred_root),
                       "panel": str(root / "data" / "panel" / "1d")},
            "row_counts": {"portfolio_frame": int(len(frame)) if frame is not None else None,
                           "portfolio_codes": int(frame["code"].nunique()) if frame is not None else None},
        },
        "rank_fits": fits,
        "ic_daily": ic,
        "portfolio": port,
        "_elapsed_s": round(time.time() - t0, 1),
    }
    outp.write_text(json.dumps(payload, indent=1, default=str))

    if port:
        print("\n| h | score | Sharpe | t_hac | ann% | maxDD% | turn | beta (t) | alpha t | Sh.couvert | DSR@193 | IC | folds |")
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
