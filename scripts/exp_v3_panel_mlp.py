"""SKULD v3 — Phase 3.1 : Panel MLP / DeepSets + contexte (approche A2, h=20).

Walk-forward sur FOLDS_1D_V3 (purge h=20, split identique à A1), cible = rang cross-sectionnel
continu du rendement futur h=20 (``rank_pct(z_h20) - 0.5`` par date), features v3 (54) +
contexte de date (moyenne/dispersion des 28 features de base + 5 features marché CS), seeds
0 et 1, early stopping sur validation interne chronologique (15 % finaux du train purgé).

Évaluation identique à l'approche 1 (harnais evalp) : IC journalier (HAC lag 19), portefeuille
long/short q=0.15 invvol (scale = rv_20*sqrt(20)), Sharpe, t_hac, alpha t vs EW long, folds,
DSR au N compté, coûts x2/x3, null permutation (100 tirages).

IMPORTANT environnement : ``torch`` n'est pas installé dans D:/SKULD/.venv et pip est interdit
-> PanelMLP est implémenté en NumPy pur (voir src/skuld/models_v3/panel_mlp.py).

Writes reports/exp_v3_panel_mlp.json (+ predictions out/preds_v3_panel_mlp/h20/).
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from skuld import evalp  # noqa: E402
from skuld.features_v3 import BASE_V3, CS_MKT_V3, FEATURES_V3, NEW_BASE_V3  # noqa: E402
from skuld.models_v3.panel_mlp import PanelMLP  # noqa: E402
from skuld.splits import inner_val_split, split_panel  # noqa: E402
from skuld.splits_v3 import FOLDS_1D_V3, FOLD_BOUNDS_V3  # noqa: E402
from skuld.universe_v3 import CODES_V3  # noqa: E402

PD = ROOT / "data" / "panel_v3" / "1d"
OUT_PRED = ROOT / "out" / "preds_v3_panel_mlp" / "h20"
H = 20
Q = 0.15
VAL_FRAC = 0.15
SEEDS = (0, 1)
BASE28 = BASE_V3 + NEW_BASE_V3
MKT = list(CS_MKT_V3)
RANK_COLS = [c for c in FEATURES_V3 if c not in MKT]

# Chaque variante = 1 essai compté (ablation comprise).
VARIANTS = {
    "panel_ctx": {"use_context": True, "use_pool": True,
                  "desc": "Panel MLP/DeepSets: encodeur partagé + mean-pooling inter-actifs + contexte de date"},
    "panel_flat": {"use_context": False, "use_pool": False,
                   "desc": "Ablation: MLP partagé par actif SANS pooling ni contexte de date"},
    "panel_ctx_skip": {"use_context": True, "use_pool": True, "use_skip": True,
                       "desc": "Panel MLP/DeepSets + contexte + skip linéaire direct features->score "
                               "(corrige l'effondrement des canaux actif sous L2)"},
}

# Nombre d'essais comptés dans ce rapport (mis à jour par l'orchestrateur dans TRIALS_V3).
N_TRIALS_COUNTED = None  # rempli dans main() à partir des variantes évaluées

evalp.FOLD_BOUNDS = FOLD_BOUNDS_V3

KEEP = ("n_periods", "sharpe", "t_hac", "ann_ret", "ann_vol", "maxdd", "turnover", "psr",
        "dsr15", "dsr30", "dsr50", "dsr_counted", "fold_sharpe", "gross_sharpe", "sharpe_ci95",
        "yearly")


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=20)
        return out.stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def clean(obj):
    """Recursively replace non-finite floats with None for strict JSON."""
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


# --------------------------------------------------------------------------- data
def load_panel() -> pd.DataFrame:
    cols = list(dict.fromkeys(["ts", "code", "cls", "close", "rv_20", "rv_60", "z_h20", "r_h20"]
                              + list(FEATURES_V3)))
    frames = []
    for c in CODES_V3:
        d = pd.read_parquet(PD / f"{c}.parquet", columns=cols)
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    df = df.sort_values(["code", "ts"]).reset_index(drop=True)
    df["ix"] = df.groupby("code", observed=True).cumcount()
    return df


def build_inputs(panel: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Asset feature matrix X (N,54) and date-context matrix C (N,61), NaN -> 0.

    - 49 features actif (hors cs_mkt_*) : rang percentile cross-sectionnel par date - 0.5
      (causal : n'utilise que la coupe transversale du jour t) ;
    - 5 features cs_mkt_* (niveau de marché, identiques entre actifs) : valeur brute
      (standardisée ensuite sur le train) ;
    - contexte de date (61) : moyenne et écart-type cross-sectionnels des 28 features de base
      (BASE_V3 + NEW_BASE_V3) + les 5 cs_mkt_* bruts.
    """
    n = len(panel)
    X = np.zeros((n, len(FEATURES_V3)), dtype=np.float32)
    for j, c in enumerate(FEATURES_V3):
        if c in MKT:
            v = panel[c].to_numpy(dtype="float64")
        else:
            v = (panel[c].groupby(panel["ts"], observed=True).rank(pct=True) - 0.5).to_numpy(dtype="float64")
        X[:, j] = np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    dcode, _uniq = pd.factorize(panel["ts"], sort=True)
    D = int(dcode.max()) + 1
    parts = []
    for c in BASE28:
        v = panel[c].to_numpy(dtype="float64")
        ok = np.isfinite(v)
        cnt = np.bincount(dcode, weights=ok.astype(float), minlength=D)
        vv = np.where(ok, v, 0.0)
        s1 = np.bincount(dcode, weights=vv, minlength=D)
        s2 = np.bincount(dcode, weights=vv * vv, minlength=D)
        den = np.maximum(cnt, 1.0)
        mean = s1 / den
        var = np.maximum(s2 / den - mean * mean, 0.0)
        std = np.sqrt(var)
        parts.append(mean[dcode])
        parts.append(std[dcode])
    for c in MKT:
        parts.append(panel[c].to_numpy(dtype="float64"))
    C = np.column_stack(parts).astype(np.float32)
    C = np.nan_to_num(C, nan=0.0, posinf=0.0, neginf=0.0)
    return X, C


def standardize_fit(X_fit, X_list):
    mu = X_fit.mean(axis=0)
    sd = X_fit.std(axis=0)
    sd = np.where((sd < 1e-8) | ~np.isfinite(sd), 1.0, sd)
    mu = np.nan_to_num(mu, nan=0.0)
    out = []
    for A in X_list:
        B = (A - mu.astype(np.float32)) / sd.astype(np.float32)
        out.append(np.nan_to_num(B, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32))
    return out


def sorted_subset(sub: pd.DataFrame, X, C, mu, sd, mu_c, sd_c):
    """Re-sort rows by (ts, code), pull precomputed matrices, apply train-fit z-score."""
    sub = sub.sort_values(["ts", "code"]).reset_index(drop=True)
    rows = sub["row"].to_numpy(dtype=np.int64)
    Xs = np.nan_to_num((X[rows] - mu) / sd, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    Cs = np.nan_to_num((C[rows] - mu_c) / sd_c, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    dc = pd.factorize(sub["ts"], sort=True)[0].astype(np.int64)
    return sub, Xs, Cs, dc


# --------------------------------------------------------------------------- training
def train_fold(panel, X, C, fold, variant: str, seed: int, args) -> tuple[pd.DataFrame, dict]:
    t0 = time.time()
    cfg = VARIANTS[variant]
    train, test = split_panel(panel, fold, H)

    # --- train : même sélection que A1 (rv_20 & rv_60 finis, cible rang finie)
    z = train["z_h20"].to_numpy("float64")
    rv20 = train["rv_20"].to_numpy("float64")
    rv60 = train["rv_60"].to_numpy("float64")
    ok = np.isfinite(z) & np.isfinite(rv20) & (rv20 > 0) & np.isfinite(rv60)
    base_idx = train.index.to_numpy()
    tr = train.loc[ok].reset_index(drop=True)
    tr["y"] = (tr["z_h20"].groupby(tr["ts"], observed=True).rank(pct=True).to_numpy("float64") - 0.5)
    tr["row"] = base_idx[ok]
    tr = tr[np.isfinite(tr["y"].to_numpy("float64"))].reset_index(drop=True)

    fit, val = inner_val_split(tr, VAL_FRAC)

    # standardisation apprise sur fit uniquement
    Xfit_raw = X[fit["row"].to_numpy()]
    mu = np.nan_to_num(Xfit_raw.mean(axis=0), nan=0.0).astype(np.float32)
    sd = Xfit_raw.std(axis=0)
    sd = np.where((sd < 1e-8) | ~np.isfinite(sd), 1.0, sd).astype(np.float32)
    Cfit_raw = C[fit["row"].to_numpy()]
    mu_c = np.nan_to_num(Cfit_raw.mean(axis=0), nan=0.0).astype(np.float32)
    sd_c = Cfit_raw.std(axis=0)
    sd_c = np.where((sd_c < 1e-8) | ~np.isfinite(sd_c), 1.0, sd_c).astype(np.float32)

    fit_s, Xf, Cf, dcf = sorted_subset(fit, X, C, mu, sd, mu_c, sd_c)
    val_s, Xv, Cv, dcv = sorted_subset(val, X, C, mu, sd, mu_c, sd_c)
    yf = fit_s["y"].to_numpy("float64")
    yv = val_s["y"].to_numpy("float64")

    model = PanelMLP(n_feat=X.shape[1], n_ctx=C.shape[1], hidden=(64, 32), head=32,
                     use_context=bool(cfg["use_context"]), use_pool=bool(cfg["use_pool"]),
                     use_skip=bool(cfg.get("use_skip", False)), seed=seed,
                     lr=args.lr, weight_decay=args.weight_decay, batch_dates=args.batch_dates,
                     max_epochs=args.max_epochs, patience=args.patience, verbose=args.verbose)
    hist = model.fit(Xf, Cf, yf, dcf, Xv, Cv, yv, dcv)

    # --- test : scale > 0 (comme A1), prédiction sur toutes les lignes test
    test = test.copy()
    test["scale"] = test["rv_20"].astype("float64") * math.sqrt(H)
    test = test[np.isfinite(test["scale"]) & (test["scale"] > 0)]
    test["row"] = test.index
    test_s, Xt, Ct, dct = sorted_subset(test, X, C, mu, sd, mu_c, sd_c)
    score = model.predict(Xt, Ct, dct)
    out = pd.DataFrame({
        "ts": pd.to_datetime(test_s["ts"], utc=True),
        "code": test_s["code"].astype(str).to_numpy(),
        "cls": test_s["cls"].astype(str).to_numpy(),
        "fold": fold.name,
        "variant": variant,
        "seed": int(seed),
        "score": score.astype(np.float64),
        "r_h20": test_s["r_h20"].to_numpy("float64"),
        "z_h20": test_s["z_h20"].to_numpy("float64"),
        "scale": test_s["scale"].to_numpy("float64"),
    })
    info = {
        "fold": fold.name, "variant": variant, "seed": int(seed),
        "n_train": int(len(tr)), "n_fit": int(len(fit_s)), "n_val": int(len(val_s)),
        "n_train_dates": int(tr["ts"].nunique()), "n_fit_dates": int(fit_s["ts"].nunique()),
        "n_val_dates": int(val_s["ts"].nunique()),
        "n_test": int(len(out)), "n_test_dates": int(out["ts"].nunique()),
        "val_mse_const": float(np.var(yv)),
        "history": hist, "elapsed_s": round(time.time() - t0, 1),
    }
    return out, info


# --------------------------------------------------------------------------- evaluation
def eval_scores(frame: pd.DataFrame, tag: str, pret: pd.DataFrame, reb, spreads, bench_rows,
                n_trials: int) -> dict:
    """Full harness evaluation of a score frame [ts, code, score, r_h20, scale]."""
    d = frame.drop_duplicates(["ts", "code"], keep="last").sort_values(["ts", "code"]).reset_index(drop=True)
    ic = evalp.ic_daily(d, score_col="score", ret_col="r_h20", lag=H - 1)
    ic_fold = {}
    for f in FOLD_BOUNDS_V3:
        a, b = FOLD_BOUNDS_V3[f]
        sel = pd.DatetimeIndex(d["ts"]).year
        m = (sel >= a) & (sel <= b)
        ic_fold[f] = evalp.ic_daily(d.loc[m], score_col="score", ret_col="r_h20", lag=H - 1) if m.sum() else {"n": 0}

    sc = d[d["ts"].isin(set(reb))].copy()
    sc = sc[np.isfinite(sc["score"]) & np.isfinite(sc["scale"]) & (sc["scale"] > 0)]
    sc = sc[["ts", "code", "score", "scale"]].reset_index(drop=True)
    pnl, det = evalp.run_cs_portfolio(sc, pret, q=Q, weight_mode="invvol", spreads=spreads,
                                      cost_mult=1.0, min_names=10, scale_col="scale")
    st = evalp.summarize(pnl, det, h=H, n_trials=n_trials)
    bench, _ = evalp.ew_benchmark(sc[["ts", "code"]], pret, spreads=spreads, cost_mult=1.0)
    diag = evalp.regression_diagnostics(pnl, bench, h=H)
    costs = {}
    for cm in (2, 3):
        p2, _d2 = evalp.run_cs_portfolio(sc, pret, q=Q, weight_mode="invvol", spreads=spreads,
                                         cost_mult=float(cm), min_names=10, scale_col="scale")
        costs[f"x{cm}"] = evalp.summarize(p2, None, h=H).get("sharpe")
    null = evalp.permutation_null(sc, pret, q=Q, weight_mode="invvol", spreads=spreads, cost_mult=1.0,
                                  min_names=10, scale_col="scale", n_perm=100, seed=0, h=H)
    rec = {k: st.get(k) for k in KEEP}
    rec.update({
        "tag": tag,
        "ic": ic,
        "ic_by_fold": ic_fold,
        "alpha": diag.get("alpha"), "t_alpha": diag.get("t_alpha"), "beta": diag.get("beta"),
        "t_beta": diag.get("t_beta"),
        "hedged_rolling_sharpe": (diag.get("hedged_rolling") or {}).get("sharpe"),
        "hedged_rolling_t": (diag.get("hedged_rolling") or {}).get("t_hac"),
        "hedged_fullsample_sharpe": (diag.get("hedged_fullsample") or {}).get("sharpe"),
        "costs": costs,
        "null_perm": null,
        "n_score_rows": int(len(sc)), "n_score_dates": int(sc["ts"].nunique()),
        "mean_pred_std": float(d["score"].std()),
    })
    return rec


def ensemble_frame(preds: pd.DataFrame) -> pd.DataFrame:
    """Average per-date percentile ranks of the seeds (same variant)."""
    out = None
    for seed, g in preds.groupby("seed", sort=True):
        gg = g.sort_values(["ts", "code"]).copy()
        gg["r"] = gg["score"].groupby(gg["ts"], observed=True).rank(pct=True) - 0.5
        gg = gg[["ts", "code", "r"]].rename(columns={"r": f"r{seed}"})
        out = gg if out is None else out.merge(gg, on=["ts", "code"], how="inner")
    rank_cols = [c for c in out.columns if c not in ("ts", "code")]
    out["score"] = out[rank_cols].mean(axis=1)
    base = preds.drop_duplicates(["ts", "code"], keep="first")[["ts", "code", "r_h20", "scale"]]
    m = out.merge(base, on=["ts", "code"], how="left")
    return m[["ts", "code", "score", "r_h20", "scale"]].reset_index(drop=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", nargs="+", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS.keys()))
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--batch-dates", type=int, default=24)
    ap.add_argument("--max-epochs", type=int, default=120)
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--n-perm", type=int, default=100)
    ap.add_argument("--n-trials-extra", type=int, default=3,
                    help="essais de pré-sélection d'hyperparamètres (train/val fold f1) à compter")
    ap.add_argument("--n-trials-total", type=int, default=None,
                    help="N total A2 à utiliser pour le DSR (défaut: variantes + extra)")
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--preds-dir", default=None)
    args = ap.parse_args()

    t0 = time.time()
    global N_TRIALS_COUNTED
    N_TRIALS_COUNTED = (int(args.n_trials_total) if args.n_trials_total is not None
                        else len(args.variants) + int(args.n_trials_extra))
    pred_dir = Path(args.preds_dir) if args.preds_dir else OUT_PRED
    pred_dir.mkdir(parents=True, exist_ok=True)
    fold_names = args.folds or [f.name for f in FOLDS_1D_V3]
    folds = {f.name: f for f in FOLDS_1D_V3}

    panel = load_panel()
    X, C = build_inputs(panel)
    print(f"panel rows {len(panel)} features {X.shape[1]} context {C.shape[1]}", flush=True)

    dates = evalp.weekday_dates(panel["ts"])
    reb = evalp.rebalance_dates(dates, H)[:-1]
    pret = evalp.period_returns(PD, CODES_V3, reb)
    spreads = pd.read_csv(ROOT / "data" / "spreads_v3.csv").set_index("code")["spread_bps_med"].astype(float)

    fits: dict = {}
    for variant in args.variants:
        for seed in args.seeds:
            for fn in fold_names:
                path = pred_dir / f"{variant}_{fn}_s{seed}.parquet"
                if args.skip_train and path.exists():
                    print(f"skip train {variant} {fn} s{seed}", flush=True)
                    continue
                pred, info = train_fold(panel, X, C, folds[fn], variant, seed, args)
                pred.to_parquet(path, index=False)
                fits[f"{variant}/{fn}/s{seed}"] = info
                print(f"{variant:10s} {fn} s{seed} best_ep {info['history']['best_epoch']:3d} "
                      f"val_mse {info['history']['best_val_mse']:.5f} (const {info['val_mse_const']:.5f}) "
                      f"n_test {info['n_test']} ({info['elapsed_s']}s)", flush=True)

    out: dict = {
        "meta": {
            "experiment": "Phase 3.1 — Panel MLP / DeepSets + contexte (approche A2)",
            "worktree": str(ROOT), "git_commit": git_commit(),
            "h": H, "q": Q, "target": "rank_pct(z_h20) - 0.5 par date (rang CS continu)",
            "features": "FEATURES_V3 (49 rangs CS par date + 5 cs_mkt bruts), z-score sur fit seul",
            "context": "61 = mean+std CS des 28 features de base (BASE_V3+NEW_BASE_V3) + 5 cs_mkt",
            "architecture": "encodeur MLP partagé 54->64->32 (ReLU), mean-pooling inter-actifs, "
                            "tête MLP [h_i, pool, ctx] 96->32->1",
            "optimizer": f"Adam lr={args.lr} wd={args.weight_decay} batch_dates={args.batch_dates} "
                         f"max_epochs={args.max_epochs} patience={args.patience}",
            "early_stopping": f"inner_val_split({VAL_FRAC}) chronologique, MSE de validation, "
                              "poids du meilleur epoch restaurés",
            "seeds": list(args.seeds), "folds": fold_names,
            "n_trials_counted": N_TRIALS_COUNTED,
            "counted_trials": [f"{v}: {VARIANTS[v]['desc']}" for v in args.variants]
                              + [f"pré-sélection hyperparamètres (train/val fold f1): "
                                 f"{args.n_trials_extra} configs inspectées (lr/wd), 1 retenue "
                                 f"(lr={args.lr}, wd={args.weight_decay})"],
            "n_trials_note": ("N total A2 (3.1 + 3.2) passé via --n-trials-total" if args.n_trials_total
                              else "N = variantes évaluées + essais de pré-sélection"),
            "implementation": "NumPy pur (torch absent du venv projet, pip interdit) — "
                              "src/skuld/models_v3/panel_mlp.py",
            "environment": {"python": sys.version.split()[0], "numpy": np.__version__,
                            "pandas": pd.__version__},
            "inputs": {"panel": str(PD), "spreads": "data/spreads_v3.csv",
                       "preds_dir": str(pred_dir)},
        },
        "fits": fits,
    }

    if not args.skip_eval:
        results: dict = {}
        for variant in args.variants:
            preds = []
            for seed in args.seeds:
                for fn in fold_names:
                    p = pred_dir / f"{variant}_{fn}_s{seed}.parquet"
                    if p.exists():
                        preds.append(pd.read_parquet(p))
            if not preds:
                continue
            pr = pd.concat(preds, ignore_index=True)
            pr["ts"] = pd.to_datetime(pr["ts"], utc=True)
            vres = {}
            for seed in args.seeds:
                g = pr[pr["seed"] == seed]
                if len(g):
                    vres[f"seed{seed}"] = eval_scores(g, f"{variant}/seed{seed}", pret, reb, spreads,
                                                      None, N_TRIALS_COUNTED)
                    print(f"  {variant} s{seed}: SR {vres[f'seed{seed}']['sharpe']:+.3f} "
                          f"t {vres[f'seed{seed}']['t_hac']:+.2f} "
                          f"a_t {vres[f'seed{seed}']['t_alpha']:+.2f} "
                          f"IC {vres[f'seed{seed}']['ic'].get('ic'):+.4f} "
                          f"(t {vres[f'seed{seed}']['ic'].get('t_hac'):+.2f})", flush=True)
            if len(args.seeds) > 1 and all(f"seed{s}" in vres for s in args.seeds):
                ens = ensemble_frame(pr)
                vres["ensemble"] = eval_scores(ens, f"{variant}/ensemble", pret, reb, spreads,
                                               None, N_TRIALS_COUNTED)
                print(f"  {variant} ens: SR {vres['ensemble']['sharpe']:+.3f} "
                      f"t {vres['ensemble']['t_hac']:+.2f} "
                      f"a_t {vres['ensemble']['t_alpha']:+.2f} "
                      f"IC {vres['ensemble']['ic'].get('ic'):+.4f} "
                      f"(t {vres['ensemble']['ic'].get('t_hac'):+.2f})", flush=True)
            results[variant] = vres
        out["results"] = results

    # EW reference (from reports/baselines_v3.json if present)
    bp = ROOT / "reports" / "baselines_v3.json"
    if bp.exists():
        try:
            b = json.loads(bp.read_text(encoding="utf-8"))
            out["reference"] = {"ew_long": b["baselines"]["ew_long"],
                                "source": "reports/baselines_v3.json"}
        except Exception:  # noqa: BLE001
            pass
    out["_elapsed_s"] = round(time.time() - t0, 1)
    outp = Path(args.out) if args.out else ROOT / "reports" / "exp_v3_panel_mlp.json"
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(clean(out), indent=1, allow_nan=False), encoding="utf-8")
    print("wrote", outp, f"({out['_elapsed_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
