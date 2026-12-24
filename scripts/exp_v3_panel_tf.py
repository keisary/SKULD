"""SKULD v3 — Phase 3.2 : Transformer temporel (60 j) + attention cross-actifs (approche A2).

Conditionnel à 3.1 : le Panel MLP/DeepSets a montré un signal de rang réel (IC 0.047, t 2.54,
4/5 folds) mais économiquement marginal (α t 1.92 < 2, DSR 0.70, Sharpe 0.525 < EW 0.663 sur
la même fenêtre) -> on teste si un encodeur temporel (auto-attention sur 60 jours) + attention
cross-actifs par date extrait davantage.

Protocole identique à 3.1 : folds v3, purge h=20, cible rang CS continu de z_h20, features v3
standardisées train, early stopping chronologique, seeds 0 et 1, harnais evalp (IC journalier,
portefeuille q=0.15 invvol, Sharpe, t_hac, alpha t vs EW, folds, DSR au N compté, x2/x3, null).

Writes reports/exp_v3_panel_tf.json (+ preds out/preds_v3_panel_tf/h20/).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import exp_v3_panel_mlp as E  # noqa: E402
from skuld import evalp  # noqa: E402
from skuld.features_v3 import FEATURES_V3  # noqa: E402
from skuld.models_v3.panel_tf import PanelTransformer  # noqa: E402
from skuld.splits import inner_val_split, split_panel  # noqa: E402
from skuld.splits_v3 import FOLDS_1D_V3, FOLD_BOUNDS_V3  # noqa: E402
from skuld.universe_v3 import CODES_V3  # noqa: E402

PD = ROOT / "data" / "panel_v3" / "1d"
OUT_PRED = ROOT / "out" / "preds_v3_panel_tf" / "h20"
H = 20
Q = 0.15
VAL_FRAC = 0.15
SEEDS = (0, 1)
SEQ_LEN = 60
N_TRIALS_BASE = 6  # 3.1 : panel_ctx + panel_flat + panel_ctx_skip + 3 pré-sélections (docs/EXP_V3_PANEL_MLP.md)

evalp.FOLD_BOUNDS = FOLD_BOUNDS_V3
CODE_SLOT = {c: i for i, c in enumerate(CODES_V3)}


def prep_fold(panel: pd.DataFrame, X, fold, rows_mask_ix: int = SEQ_LEN - 1):
    """Split + target + standardization (fit only).  Returns dict of numpy frames."""
    train, test = split_panel(panel, fold, H)

    def base_filter(df, need_label: bool):
        ix = df["ix"].to_numpy("int64")
        rv20 = df["rv_20"].to_numpy("float64")
        ok = (ix >= rows_mask_ix) & np.isfinite(rv20) & (rv20 > 0)
        if need_label:
            z = df["z_h20"].to_numpy("float64")
            rv60 = df["rv_60"].to_numpy("float64")
            ok &= np.isfinite(z) & np.isfinite(rv60)
        return ok

    ok_tr = base_filter(train, True)
    base_idx = train.index.to_numpy()
    tr = train.loc[ok_tr].reset_index(drop=True)
    tr["y"] = tr["z_h20"].groupby(tr["ts"], observed=True).rank(pct=True).to_numpy("float64") - 0.5
    tr["row"] = base_idx[ok_tr]
    tr = tr[np.isfinite(tr["y"].to_numpy("float64"))].reset_index(drop=True)
    fit, val = inner_val_split(tr, VAL_FRAC)

    # standardisation apprise sur fit seul
    Xfit = X[fit["row"].to_numpy()]
    mu = np.nan_to_num(Xfit.mean(axis=0), nan=0.0).astype(np.float32)
    sd = Xfit.std(axis=0)
    sd = np.where((sd < 1e-8) | ~np.isfinite(sd), 1.0, sd).astype(np.float32)
    Xstd = np.nan_to_num((X - mu) / sd, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    def prep(sub):
        sub = sub.sort_values(["ts", "code"]).reset_index(drop=True)
        return {
            "sub": sub,
            "rows": sub["row"].to_numpy("int64"),
            "cs": sub["code"].map(CODE_SLOT).to_numpy("int64"),
            "dts": pd.factorize(sub["ts"], sort=True)[0].astype("int64"),
        }

    test = test.copy()
    test["scale"] = test["rv_20"].astype("float64") * math.sqrt(H)
    ok_te = base_filter(test, False) & np.isfinite(test["scale"].to_numpy()) & (test["scale"].to_numpy() > 0)
    test = test.loc[ok_te]
    test["row"] = test.index
    return {"Xstd": Xstd, "fit": prep(fit), "val": prep(val), "test": prep(test),
            "mu": mu, "sd": sd}


def train_fold(panel, X, fold, seed: int, args) -> tuple[pd.DataFrame, dict]:
    t0 = time.time()
    d = prep_fold(panel, X, fold)
    Xstd = d["Xstd"]
    fit, val, test = d["fit"], d["val"], d["test"]
    yf = fit["sub"]["y"].to_numpy("float64")
    yv = val["sub"]["y"].to_numpy("float64")

    model = PanelTransformer(n_feat=X.shape[1], seq_len=SEQ_LEN, patch=args.patch,
                             d_model=args.d_model,
                             d_ff=args.d_ff, n_slots=len(CODES_V3), seed=seed, lr=args.lr,
                             weight_decay=args.weight_decay, batch_dates=args.batch_dates,
                             max_epochs=args.max_epochs, patience=args.patience,
                             grad_clip=args.grad_clip, verbose=args.verbose)
    hist = model.fit(Xstd, fit["rows"], fit["cs"], fit["dts"], yf,
                     Xstd, val["rows"], val["cs"], val["dts"], yv)
    score = model._forward_frame(Xstd, test["rows"], test["cs"], test["dts"])
    ts = test["sub"]
    out = pd.DataFrame({
        "ts": pd.to_datetime(ts["ts"], utc=True),
        "code": ts["code"].astype(str).to_numpy(),
        "cls": ts["cls"].astype(str).to_numpy(),
        "fold": fold.name,
        "variant": "panel_tf",
        "seed": int(seed),
        "score": score.astype(np.float64),
        "r_h20": ts["r_h20"].to_numpy("float64"),
        "z_h20": ts["z_h20"].to_numpy("float64"),
        "scale": ts["scale"].to_numpy("float64"),
    })
    info = {
        "fold": fold.name, "seed": int(seed),
        "n_train": int(len(fit["sub"]) + len(val["sub"])),
        "n_fit": int(len(fit["sub"])), "n_val": int(len(val["sub"])),
        "n_train_dates": int(fit["sub"]["ts"].nunique() + val["sub"]["ts"].nunique()),
        "n_test": int(len(out)), "n_test_dates": int(out["ts"].nunique()),
        "val_mse_const": float(np.var(yv)), "history": hist,
        "elapsed_s": round(time.time() - t0, 1),
    }
    return out, info


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", nargs="+", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--patch", type=int, default=5,
                    help="jours par token temporel (60 j -> 12 tokens de 5 j, PatchTST-style)")
    ap.add_argument("--d-model", type=int, default=16)
    ap.add_argument("--d-ff", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--batch-dates", type=int, default=16)
    ap.add_argument("--max-epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--grad-clip", type=float, default=5.0)
    ap.add_argument("--n-trials-extra", type=int, default=0,
                    help="essais supplémentaires de pré-sélection à compter")
    ap.add_argument("--n-trials-total", type=int, default=None,
                    help="N total A2 à utiliser pour le DSR (défaut: 6 + 1 + extra)")
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--preds-dir", default=None)
    args = ap.parse_args()
    t0 = time.time()
    n_trials = (int(args.n_trials_total) if args.n_trials_total is not None
                else N_TRIALS_BASE + 1 + int(args.n_trials_extra))  # +1 = variante panel_tf

    pred_dir = Path(args.preds_dir) if args.preds_dir else OUT_PRED
    pred_dir.mkdir(parents=True, exist_ok=True)
    fold_names = args.folds or [f.name for f in FOLDS_1D_V3]
    folds = {f.name: f for f in FOLDS_1D_V3}

    panel = E.load_panel()
    panel["code_slot"] = panel["code"].map(CODE_SLOT).astype("int64")
    X, _C = E.build_inputs(panel)
    print(f"panel rows {len(panel)} features {X.shape[1]} seq_len {SEQ_LEN}", flush=True)

    dates = evalp.weekday_dates(panel["ts"])
    reb = evalp.rebalance_dates(dates, H)[:-1]
    pret = evalp.period_returns(PD, CODES_V3, reb)
    spreads = pd.read_csv(ROOT / "data" / "spreads_v3.csv").set_index("code")["spread_bps_med"].astype(float)

    fits: dict = {}
    for seed in args.seeds:
        for fn in fold_names:
            path = pred_dir / f"panel_tf_{fn}_s{seed}.parquet"
            if args.skip_train and path.exists():
                print(f"skip train {fn} s{seed}", flush=True)
                continue
            pred, info = train_fold(panel, X, folds[fn], seed, args)
            pred.to_parquet(path, index=False)
            fits[f"{fn}/s{seed}"] = info
            print(f"panel_tf {fn} s{seed} best_ep {info['history']['best_epoch']:3d} "
                  f"val_mse {info['history']['best_val_mse']:.5f} (const {info['val_mse_const']:.5f}) "
                  f"n_test {info['n_test']} ({info['elapsed_s']}s)", flush=True)

    out: dict = {
        "meta": {
            "experiment": "Phase 3.2 — Transformer temporel (60 j) + attention cross-actifs (A2)",
            "worktree": str(ROOT), "git_commit": E.git_commit(),
            "conditional": "lancé car 3.1 montre un signal de rang réel (IC 0.0471, t 2.54, 4/5 folds) "
                           "bien que économiquement marginal (voir docs/EXP_V3_PANEL_MLP.md)",
            "h": H, "q": Q, "target": "rank_pct(z_h20) - 0.5 par date (rang CS continu)",
            "features": f"FEATURES_V3 (54) — séquence de {SEQ_LEN} jours par actif, z-score fit seul, "
                        f"patch={args.patch} j par token ({SEQ_LEN // args.patch} tokens)",
            "architecture": f"embed {54 * args.patch}->{args.d_model} (patches {args.patch} j) + position apprise, "
                            f"self-attention temporelle 1 tête sur {SEQ_LEN // args.patch} tokens, "
                            f"LN, FFN {args.d_model}->{args.d_ff}->{args.d_model}, LN, dernier jour; "
                            f"attention cross-actifs 1 tête par date ({len(CODES_V3)} slots masqués); "
                            f"tête MLP {args.d_model}->{args.d_model}->1",
            "optimizer": f"Adam lr={args.lr} wd={args.weight_decay} batch_dates={args.batch_dates} "
                         f"grad_clip={args.grad_clip} max_epochs={args.max_epochs} patience={args.patience}",
            "early_stopping": f"inner_val_split({VAL_FRAC}) chronologique, MSE validation, meilleurs poids restaurés",
            "seeds": list(args.seeds), "folds": fold_names,
            "n_trials_counted": n_trials,
            "counted_trials": ["panel_tf: Transformer temporel 60j + attention cross-actifs (1 essai)"]
                              + ([f"pré-sélection: {args.n_trials_extra} essais"] if args.n_trials_extra else []),
            "prior_trials_a2": N_TRIALS_BASE,
            "implementation": "NumPy pur (torch absent du venv projet, pip interdit) — "
                              "src/skuld/models_v3/panel_tf.py (backprop manuelle, gradient check test)",
            "environment": {"python": sys.version.split()[0], "numpy": np.__version__,
                            "pandas": pd.__version__},
            "inputs": {"panel": str(PD), "spreads": "data/spreads_v3.csv", "preds_dir": str(pred_dir)},
        },
        "fits": fits,
    }

    if not args.skip_eval:
        preds = []
        for seed in args.seeds:
            for fn in fold_names:
                p = pred_dir / f"panel_tf_{fn}_s{seed}.parquet"
                if p.exists():
                    preds.append(pd.read_parquet(p))
        if preds:
            pr = pd.concat(preds, ignore_index=True)
            pr["ts"] = pd.to_datetime(pr["ts"], utc=True)
            vres = {}
            for seed in args.seeds:
                g = pr[pr["seed"] == seed]
                if len(g):
                    vres[f"seed{seed}"] = E.eval_scores(g, f"panel_tf/seed{seed}", pret, reb, spreads,
                                                        None, n_trials)
                    r = vres[f"seed{seed}"]
                    print(f"  panel_tf s{seed}: SR {r['sharpe']:+.3f} t {r['t_hac']:+.2f} "
                          f"a_t {r['t_alpha']:+.2f} IC {r['ic'].get('ic'):+.4f} "
                          f"(t {r['ic'].get('t_hac'):+.2f})", flush=True)
            if len(args.seeds) > 1 and all(f"seed{s}" in vres for s in args.seeds):
                ens = E.ensemble_frame(pr)
                vres["ensemble"] = E.eval_scores(ens, "panel_tf/ensemble", pret, reb, spreads,
                                                 None, n_trials)
                r = vres["ensemble"]
                print(f"  panel_tf ens: SR {r['sharpe']:+.3f} t {r['t_hac']:+.2f} "
                      f"a_t {r['t_alpha']:+.2f} IC {r['ic'].get('ic'):+.4f} "
                      f"(t {r['ic'].get('t_hac'):+.2f})", flush=True)
            out["results"] = {"panel_tf": vres}

    out["_elapsed_s"] = round(time.time() - t0, 1)
    outp = Path(args.out) if args.out else ROOT / "reports" / "exp_v3_panel_tf.json"
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(E.clean(out), indent=1, allow_nan=False), encoding="utf-8")
    print("wrote", outp, f"({out['_elapsed_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
