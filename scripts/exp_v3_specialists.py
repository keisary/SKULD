"""SKULD v3 — Phase 2.2: class specialists (fx / index / metal) + global + learned combination.

The 2.1 verdict is: the lambdarank-ES head fails (IC -0.012), the MSE regression control is the only
head with positive IC (0.0455, t 2.58, no alpha vs EW). 2.2 therefore builds on the retained 2.1
head: everything here is the MSE regression head on z_h20_cs (same X = 54 FEATURES_V3 + code/cls,
same folds/purge/early stopping, same harness) so the specialists are not built on a head that
already failed:

  - global       : the 2.1 MSE control predictions (out/preds_v3_rank_s0/h20, column mu_mse);
  - specialists  : 3 LGBMRegressor models, one per class (fx / index / metal), trained on the rows
                   of that class only, predicted on the test rows of that class (column `spec`);
  - combination  : two pre-registered variants on the per-date percentile ranks
                   G = rank(mu_mse) - 0.5 across the 31 names and S = rank(spec) - 0.5 within the
                   row's class (the specialist ranks inside its class):
                     * combination_eq   : G + S (equal-weight mean of the two ranks, no estimation);
                     * combination_nnls : non-negative least squares of the per-date centred rank of
                       z_h20_cs on (G, S) fitted on out-of-fold predictions. Inside each fold's
                       purged train window, N_BLOCKS=4 chronological date blocks; for k = 1..3 the
                       global and the 3 specialists are refit on the dates strictly before the
                       block (purged by h=20 dates) and predict the block -> OOF (G, S). The OOF IC
                       of both heads is ~0 on this pre-2017 window (documented in the report), so
                       the learned weights are tiny; the NNLS coefficients are still reported and
                       the equal-weight variant is the robust primary combination.

Harness evaluations (v3, evalp.FOLD_BOUNDS = FOLD_BOUNDS_V3, q=0.15, invvol, spreads_v3):
  - global alone (min_names=10), combinations (min_names=10);
  - each specialist alone on its own class universe (fx 12, index 12, metal 7 names -> min_names=5
    because metal has only 7 names; q=0.15 -> k=1 name per leg).
Criterion (roadmap 2.2): the combination beats the global alone AND the best specialist alone on
the harness (IC and Sharpe); stability of the combination weights across folds (< 50 % spread).

Predictions: out/preds_v3_spec_s0/h20/f{k}_s0.parquet (ts, code, cls, ix, fold, r_h, z_h_cs, scale,
mu_mse, spec, g_rank, s_rank, mu_combo_eq, mu_combo_nnls). Writes reports/exp_v3_specialists.json.

Counted trials (docs/EXP_V3_APPROACH1.md § Essais comptes):
  4. spec/fx_h20, 5. spec/index_h20, 6. spec/metal_h20,
  7. spec/combination_eq_h20, 8. spec/combination_nnls_h20
  (the global alone is the 2.1 mse_control trial, already counted; an unconstrained ridge on z with
  the same OOF design was evaluated on fold f1 only, found unstable -- negative global weight --
  and discarded before the full evaluation, see the doc).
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
CLASSES = ["fx", "index", "metal"]
PRED_DIR = ROOT / "out" / "preds_v3_spec_s0"
GLOBAL_PRED_DIR = ROOT / "out" / "preds_v3_rank_s0"
N_BLOCKS = 4
RIDGE_ALPHA = 1.0
MIN_NAMES_CLASS = 5
COUNTED = ["spec/fx_h20", "spec/index_h20", "spec/metal_h20", "spec/pooled_h20",
           "spec/combination_eq_h20", "spec/combination_nnls_h20"]
N_TRIALS = 9    # 3 (2.1) + 6 (2.2) counted trials up to this report


def _prep(df: pd.DataFrame) -> pd.DataFrame:
    ok = (np.isfinite(df["z_h20_cs"].to_numpy("float64")) & np.isfinite(df["scale"].to_numpy("float64"))
          & (df["scale"].to_numpy("float64") > 0))
    return df.loc[ok].sort_values(["ts", "code"]).reset_index(drop=True)


def _fit_predict_mse(tr: pd.DataFrame, te: pd.DataFrame, seed: int, n_jobs: int):
    """LGBMRegressor on z_h20_cs (early stopping l2 on the last 15 % dates of ``tr``); predict te."""
    import lightgbm as lgb

    if len(tr) < 100 or len(te) == 0:
        return np.full(len(te), np.nan), 0
    fit, val = C.inner_split_by_date(tr, C.VAL_FRAC)
    reg = lgb.LGBMRegressor(**C.PARAMS, objective="regression", random_state=seed, n_jobs=n_jobs)
    if len(val) > 0 and len(fit) > 0:
        reg.fit(C.make_X(fit), fit["z_h20_cs"].to_numpy("float64"),
                eval_set=[(C.make_X(val), val["z_h20_cs"].to_numpy("float64"))], eval_metric="l2",
                callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)])
    else:
        reg.fit(C.make_X(tr), tr["z_h20_cs"].to_numpy("float64"))
    pred = np.asarray(reg.predict(C.make_X(te)), dtype="float64")
    return pred, int(getattr(reg, "best_iteration_", 0) or 0)


def cs_rank_centred(s: pd.Series, ts: pd.Series) -> np.ndarray:
    """Per-date percentile rank minus 0.5 (aligned to s.index order)."""
    pct = pd.Series(np.asarray(s, dtype="float64")).groupby(pd.Series(np.asarray(ts)).to_numpy(),
                                                            observed=True).rank(pct=True)
    return (pct.to_numpy("float64") - 0.5)


def cls_rank_centred(s: pd.Series, ts: pd.Series, cls: pd.Series) -> np.ndarray:
    """Per-(date, class) percentile rank minus 0.5 (the specialist ranks within its own class)."""
    key = pd.Series(np.asarray(ts)).astype(str).to_numpy() + "|" + pd.Series(np.asarray(cls)).astype(str).to_numpy()
    pct = pd.Series(np.asarray(s, dtype="float64")).groupby(key, observed=True).rank(pct=True)
    return (pct.to_numpy("float64") - 0.5)


def ridge_nnls(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Non-negative least squares of y on X (no intercept, both per-date centred): returns b >= 0."""
    from scipy.optimize import nnls

    X = np.asarray(X, dtype="float64")
    y = np.asarray(y, dtype="float64")
    ok = np.isfinite(X).all(axis=1) & np.isfinite(y)
    b, _ = nnls(X[ok], y[ok])
    return b


def ridge_fit(X: np.ndarray, y: np.ndarray, alpha: float = RIDGE_ALPHA) -> np.ndarray:
    """Ridge with unpenalised intercept: returns [a, b...]."""
    X = np.asarray(X, dtype="float64")
    y = np.asarray(y, dtype="float64")
    ok = np.isfinite(X).all(axis=1) & np.isfinite(y)
    X, y = X[ok], y[ok]
    Xa = np.column_stack([np.ones(len(X)), X])
    A = Xa.T @ Xa
    pen = float(alpha) * np.eye(A.shape[0])
    pen[0, 0] = 0.0
    return np.linalg.solve(A + pen, Xa.T @ y)


def process_fold(panel: pd.DataFrame, cal: pd.DatetimeIndex, fold, global_preds: pd.DataFrame,
                 out_root: Path, seed: int = C.SEED, n_jobs: int = C.N_JOBS) -> dict:
    t0 = time.time()
    train, test = split_panel(panel, fold, H)
    tr = _prep(train)
    te = test.sort_values(["ts", "code"]).reset_index(drop=True)

    # ---- inner chronological blocks -> out-of-fold (global + class specialist) predictions
    dates = np.sort(tr["ts"].unique())
    edges = [dates[min(len(dates) - 1, int(round(k * len(dates) / N_BLOCKS)))] for k in range(N_BLOCKS + 1)]
    oof = []
    for k in range(1, N_BLOCKS):
        b0 = edges[k]
        block = tr[tr["ts"] >= b0] if k == N_BLOCKS - 1 else tr[(tr["ts"] >= b0) & (tr["ts"] < edges[k + 1])]
        pos = int(cal.searchsorted(b0))
        cut = cal[max(0, pos - H - 1)]
        tr_part = tr[tr["ts"] <= cut]
        if len(block) < 50 or len(tr_part) < 500:
            continue
        g_pred, _ = _fit_predict_mse(tr_part, block, seed, n_jobs)
        fr = pd.DataFrame({"ts": block["ts"].to_numpy(), "code": block["code"].astype(str).to_numpy(),
                           "cls": block["cls"].astype(str).to_numpy(),
                           "z": block["z_h20_cs"].to_numpy("float64"), "g_oof": g_pred})
        s_oof = np.full(len(block), np.nan)
        for c in CLASSES:
            m = (block["cls"] == c).to_numpy()
            if m.sum() < 20:
                continue
            trc = tr_part[tr_part["cls"] == c]
            if len(trc) < 500:
                continue
            sp, _ = _fit_predict_mse(trc, block.loc[m], seed, n_jobs)
            s_oof[m] = sp
        fr["s_oof"] = s_oof
        oof.append(fr)
    oof = pd.concat(oof, ignore_index=True)
    oof["G"] = cs_rank_centred(oof["g_oof"], oof["ts"])
    oof["S"] = cls_rank_centred(oof["s_oof"], oof["ts"], oof["cls"])
    oof["R"] = cs_rank_centred(oof["z"], oof["ts"])
    b = ridge_nnls(oof[["G", "S"]].to_numpy("float64"), oof["R"].to_numpy("float64"))
    oof["combo_eq"] = oof["G"] + oof["S"]
    oof["combo_nnls"] = b[0] * oof["G"] + b[1] * oof["S"]
    oof_ic = {}
    for col in ("g_oof", "s_oof", "combo_eq", "combo_nnls"):
        ic = C.evalp.ic_daily(oof.rename(columns={col: "score", "z": "ret"}), score_col="score",
                              ret_col="ret", lag=H - 1)
        oof_ic[col] = {"ic": ic.get("ic"), "t_hac": ic.get("t_hac"), "n": ic.get("n")}

    # ---- final specialists on the full purged train window -> test rows of their class
    spec = np.full(len(te), np.nan)
    spec_it = {}
    for c in CLASSES:
        m_tr = (tr["cls"] == c).to_numpy()
        m_te = (te["cls"] == c).to_numpy()
        if m_te.sum() == 0:
            continue
        sp, it = _fit_predict_mse(tr.loc[m_tr], te.loc[m_te], seed, n_jobs)
        spec[m_te] = sp
        spec_it[c] = {"best_iteration": it, "n_train": int(m_tr.sum()), "n_test": int(m_te.sum())}
    te = te.copy()
    te["spec"] = spec

    # ---- global = 2.1 MSE control predictions on the same rows
    g = global_preds[["ts", "code", "mu_mse"]].copy()
    te = te.merge(g, on=["ts", "code"], how="left")
    if te["mu_mse"].isna().any():
        raise ValueError(f"missing 2.1 global predictions for {int(te['mu_mse'].isna().sum())} test rows")

    te["g_rank"] = cs_rank_centred(te["mu_mse"], te["ts"])
    te["s_rank"] = cls_rank_centred(te["spec"], te["ts"], te["cls"])
    te["mu_combo_eq"] = te["g_rank"] + te["s_rank"]
    te["mu_combo_nnls"] = b[0] * te["g_rank"] + b[1] * te["s_rank"]

    out = pd.DataFrame({
        "ts": te["ts"].to_numpy(), "code": te["code"].astype(str).to_numpy(),
        "cls": te["cls"].astype(str).to_numpy(), "ix": te["ix"].to_numpy(), "fold": fold.name,
        "r_h": te["r_h20"].to_numpy("float64"), "z_h_cs": te["z_h20_cs"].to_numpy("float64"),
        "scale": te["scale"].to_numpy("float64"), "mu_mse": te["mu_mse"].to_numpy("float64"),
        "spec": te["spec"].to_numpy("float64"), "g_rank": te["g_rank"].to_numpy("float64"),
        "s_rank": te["s_rank"].to_numpy("float64"), "mu_combo_eq": te["mu_combo_eq"].to_numpy("float64"),
        "mu_combo_nnls": te["mu_combo_nnls"].to_numpy("float64"),
    })
    out_path = Path(out_root) / f"h{H}" / f"{fold.name}_s{seed}.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_path, index=False)
    bsum = float(b[0] + b[1])
    return {
        "fold": fold.name, "path": str(out_path), "n_oof": int(len(oof)), "n_test": int(len(out)),
        "nnls_coef": {"b_global": float(b[0]), "b_specialist": float(b[1])},
        "spec_share": float(b[1] / bsum) if bsum > 0 else None,
        "oof_ic": oof_ic, "specialists": spec_it,
        "elapsed_s": round(time.time() - t0, 1),
    }


def load_spec_preds(pred_dir: Path = PRED_DIR, seed: int = C.SEED) -> pd.DataFrame:
    frames = []
    for f in FOLDS_1D_V3:
        p = Path(pred_dir) / f"h{H}" / f"{f.name}_s{seed}.parquet"
        if p.exists():
            frames.append(pd.read_parquet(p))
    if not frames:
        raise FileNotFoundError(f"no specialist predictions under {pred_dir}")
    d = pd.concat(frames, ignore_index=True)
    d["ts"] = pd.to_datetime(d["ts"], utc=True).dt.as_unit("ns")
    return d.sort_values(["ts", "code"]).reset_index(drop=True)


def _n(v, spec: str = "+.3f") -> str:
    return format(float(v), spec) if v is not None and np.isfinite(float(v)) else "n/a"


def _fmt(rec: dict) -> str:
    fs = "/".join(f"{v:+.2f}" if v is not None else "-" for v in (rec.get("fold_sharpe") or {}).values())
    return (f"SR {_n(rec['sharpe'])} t {_n(rec['t_hac'], '+.2f')} a_t {_n(rec['t_alpha'], '+.2f')} "
            f"hedge {_n(rec['hedged_rolling_sharpe'])} IC {_n(rec['ic'].get('ic'), '+.4f')} "
            f"(t {_n(rec['ic'].get('t_hac'), '+.2f')}) DSR {_n(rec.get('dsr_counted'), '.3f')} "
            f"turn {_n(rec.get('turnover'), '.2f')} n {rec.get('n_periods')} folds {fs} "
            f"null p {_n(rec['null'].get('p_value'), '.3f')}")


def run(args) -> dict:
    t0 = time.time()
    pred_dir = Path(args.out_preds) if args.out_preds else PRED_DIR
    panel = C.load_panel()
    spreads = C.load_spreads()
    reb, pret = C.rebalance(panel)
    cal = pd.DatetimeIndex(np.sort(panel["ts"].unique()))
    parts = []
    for f in FOLDS_1D_V3:
        parts.append(pd.read_parquet(GLOBAL_PRED_DIR / f"h{H}" / f"{f.name}_s{args.seed}.parquet",
                                     columns=["ts", "code", "mu_mse"]))
    global_preds = pd.concat(parts, ignore_index=True)
    global_preds["ts"] = pd.to_datetime(global_preds["ts"], utc=True).dt.as_unit("ns")

    fits: dict = {}
    fits_path = Path(pred_dir) / "fits.json"
    if not args.skip_train:
        for fold in FOLDS_1D_V3:
            if args.folds and fold.name not in args.folds:
                continue
            rec = process_fold(panel, cal, fold, global_preds, pred_dir, seed=args.seed, n_jobs=args.n_jobs)
            fits[fold.name] = rec
            fits_path.write_text(json.dumps(fits, indent=1, default=str), encoding="utf-8")
            print(f"{fold.name} nnls b_g {rec['nnls_coef']['b_global']:+.4f} b_s {rec['nnls_coef']['b_specialist']:+.4f} "
                  f"spec_share {_n(rec['spec_share'], '+.3f')} "
                  f"oof_ic g {_n(rec['oof_ic']['g_oof']['ic'], '+.4f')} s {_n(rec['oof_ic']['s_oof']['ic'], '+.4f')} "
                  f"eq {_n(rec['oof_ic']['combo_eq']['ic'], '+.4f')} nnls {_n(rec['oof_ic']['combo_nnls']['ic'], '+.4f')} "
                  f"({rec['elapsed_s']}s)", flush=True)
    elif fits_path.exists():
        fits = json.loads(fits_path.read_text(encoding="utf-8"))
        print(f"loaded fits from {fits_path} ({len(fits)} folds)", flush=True)

    d = load_spec_preds(pred_dir, seed=args.seed)
    d = d[d["ts"].isin(set(reb))].copy()
    out: dict = {
        "meta": {
            "experiment": "SKULD v3 phase 2.2 - class specialists (fx/index/metal) + global (2.1 MSE head) "
                          "+ ridge stacking on out-of-fold predictions, h=20",
            "worktree": str(ROOT), "git_commit": C.git_commit(), "h": H, "q": C.Q,
            "head": "MSE regression on z_h20_cs (the retained 2.1 head: IC 0.0455, t 2.58)",
            "global": "2.1 predictions mu_mse (out/preds_v3_rank_s0/h20)",
            "specialists": "one LGBMRegressor per class on the rows of that class (same X/params/early stopping)",
            "combination": f"per-date percentile ranks G=rank(mu_mse)-0.5 (31 names) and S=rank(spec)-0.5 within "
                           f"the row's class; variants: combination_eq = G + S (equal weights), combination_nnls = "
                           f"non-negative LS of the centred rank of z_h20_cs on (G, S) fitted on OOF predictions "
                           f"({N_BLOCKS - 1} chronological date blocks inside each purged train window, purge h=20 "
                           f"before each block)",
            "portfolio": "evalp.run_cs_portfolio q=0.15 invvol scale=rv_20*sqrt(20) spreads_v3; "
                         f"global & combination min_names=10; specialists alone on their class universe "
                         f"(12/12/7 names) min_names={MIN_NAMES_CLASS}",
            "folds": [f.name for f in FOLDS_1D_V3], "seed": args.seed,
            "n_trials": int(args.n_trials), "counted_trials": COUNTED,
            "preds_dir": str(pred_dir), "n_rows_eval": int(len(d)),
            "n_dates_eval": int(d["ts"].nunique()),
        },
        "fits": fits,
        "eval": {},
    }
    specs = [("global_mse", None, "mu_mse", 10), ("spec_fx", "fx", "spec", MIN_NAMES_CLASS),
             ("spec_index", "index", "spec", MIN_NAMES_CLASS), ("spec_metal", "metal", "spec", MIN_NAMES_CLASS),
             ("specialists_pooled", None, "spec", 10),
             ("combination_eq", None, "mu_combo_eq", 10), ("combination_nnls", None, "mu_combo_nnls", 10)]
    for name, cls, col, mn in specs:
        if cls is None:
            dd = d[["ts", "code", "scale", "r_h"]].copy()
            dd["score"] = d[col].to_numpy("float64")
        else:
            sub = d[d["cls"] == cls]
            dd = sub[["ts", "code", "scale", "r_h"]].copy()
            dd["score"] = sub[col].to_numpy("float64")
        rec = C.portfolio_eval(dd, pret, spreads, n_trials=int(args.n_trials), n_perm=int(args.n_perm),
                               perm_seed=args.seed, tag=name, min_names=mn)
        out["eval"][name] = rec
        print(f"{name:18s} {_fmt(rec)}", flush=True)

    # combination weight stability across folds (NNLS on OOF ranks)
    if fits:
        bg = np.array([v["nnls_coef"]["b_global"] for v in fits.values()])
        bs = np.array([v["nnls_coef"]["b_specialist"] for v in fits.values()])
        sh = np.array([v["spec_share"] for v in fits.values() if v["spec_share"] is not None])
        out["weight_stability"] = {
            "b_global": {"mean": float(bg.mean()), "min": float(bg.min()), "max": float(bg.max())},
            "b_specialist": {"mean": float(bs.mean()), "min": float(bs.min()), "max": float(bs.max())},
            "spec_share": ({"mean": float(sh.mean()), "min": float(sh.min()), "max": float(sh.max()),
                            "spread_over_mean": float((sh.max() - sh.min()) / abs(sh.mean())) if sh.size and sh.mean() != 0 else None}
                           if sh.size else None),
            "combination_eq": "fixed equal weights (G + S_cls), no estimation -> stability by construction",
        }
    out["_elapsed_s"] = round(time.time() - t0, 1)
    outp = Path(args.out) if args.out else ROOT / "reports" / "exp_v3_specialists.json"
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print("wrote", outp, f"({out['_elapsed_s']}s)")
    return out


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
