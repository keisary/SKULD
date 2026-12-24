"""SKULD v3 — Phase 3bis : Transformer panel PyTorch sur GPU (port de exp_v3_panel_tf.py).

Mêmes folds v3, même cible rang h=20, mêmes features/séquences, même harnais evalp que la
référence NumPy-CPU (`scripts/exp_v3_panel_tf.py`) ; entraînement PyTorch GPU (`torch 2.6.0+cu124`,
GTX 1660 Ti), seeds 0/1/2, perte rang listwise ListNet, AdamW, early stopping validation interne
chronologique (MSE), temps GPU mesuré par fold/seed (CUDA events).

Évaluations :
  1. harnais standard : `evalp.run_cs_portfolio` mode invvol q=0.15, + IC jour, IC dates de
     rebalancement, folds, coûts ×2/×3, null permutation (100 tirages) ;
  2. évaluation complémentaire **bêta/classes-neutre** : poids `proj_beta_cls` de
     `scripts/exp_portfolio_v2.weights_projected` (sum w=0, sum w*beta=0, classes neutres)
     sur le score du Transformer (même construction que la phase 2, cf. exp_cs_seed1.py).

Writes reports/exp_v3_panel_tf_torch.json (+ preds out/preds_v3_panel_tf_torch/h20/).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import exp_portfolio_v2 as P2  # noqa: E402
import exp_v3_panel_mlp as E  # noqa: E402
import exp_v3_panel_tf as TF  # noqa: E402
from skuld import evalp  # noqa: E402
from skuld.models_v3.panel_tf_torch import PanelTransformerTorch  # noqa: E402
from skuld.splits_v3 import FOLDS_1D_V3, FOLD_BOUNDS_V3  # noqa: E402
from skuld.universe_v3 import CODES_V3  # noqa: E402

PD = ROOT / "data" / "panel_v3" / "1d"
OUT_PRED = ROOT / "out" / "preds_v3_panel_tf_torch" / "h20"
H = 20
Q = 0.15
SEQ_LEN = TF.SEQ_LEN
SEEDS = (0, 1, 2)
N_TRIALS_PRIOR = 20  # docs/TRIALS_V3.md au 24/12/2026 (A1 13 + A2 7)

evalp.FOLD_BOUNDS = FOLD_BOUNDS_V3
CODE_SLOT = TF.CODE_SLOT


def param_count(model) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


# --------------------------------------------------------------- train one fold/seed
def train_fold(panel, X, fold, seed: int, args) -> tuple[pd.DataFrame, dict]:
    t0 = time.time()
    d = TF.prep_fold(panel, X, fold)
    Xstd = d["Xstd"]
    fit, val, test = d["fit"], d["val"], d["test"]
    yf = fit["sub"]["y"].to_numpy("float64")
    yv = val["sub"]["y"].to_numpy("float64")

    device = None if args.device == "auto" else args.device
    model = PanelTransformerTorch(
        n_feat=X.shape[1], seq_len=SEQ_LEN, patch=args.patch, d_model=args.d_model,
        d_ff=args.d_ff, n_slots=len(CODES_V3), seed=seed, lr=args.lr,
        weight_decay=args.weight_decay, batch_dates=args.batch_dates,
        max_epochs=args.max_epochs, patience=args.patience, grad_clip=args.grad_clip,
        loss_mode=args.loss_mode, tau=args.tau, mse_weight=args.mse_weight,
        device=device, verbose=args.verbose)
    hist = model.fit(Xstd, fit["rows"], fit["cs"], fit["dts"], yf,
                     Xstd, val["rows"], val["cs"], val["dts"], yv)
    score = model.predict_frame(Xstd, test["rows"], test["cs"], test["dts"])
    ts = test["sub"]
    out = pd.DataFrame({
        "ts": pd.to_datetime(ts["ts"], utc=True),
        "code": ts["code"].astype(str).to_numpy(),
        "cls": ts["cls"].astype(str).to_numpy(),
        "fold": fold.name,
        "variant": "panel_tf_torch",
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
        "n_params": param_count(model), "device": hist["device"],
        "gpu_time_s": hist["gpu_time_s"], "fit_wall_s": hist["fit_wall_s"],
        "elapsed_s": round(time.time() - t0, 1),
    }
    return out, info


# --------------------------------------------------------------- beta-neutral evaluation
def permutation_null_projected(xr, pret, spreads, beta_df, n_perm: int = 100, seed: int = 0) -> dict:
    """Null Sharpe of the proj_beta_cls weights: shuffle scores within each date."""
    rng = np.random.default_rng(seed)
    sharpes = []
    for _ in range(int(n_perm)):
        x = xr.copy()
        x["score"] = x.groupby("ts", observed=True)["score"].transform(
            lambda s: rng.permutation(s.to_numpy()))
        w = P2.weights_projected(x, "score", beta_df, "proj_beta_cls", q=Q)
        pnl, _det = evalp.run_weight_portfolio(w, pret, spreads=spreads, cost_mult=1.0)
        if len(pnl) > 5 and pnl.std(ddof=1) > 0:
            sharpes.append(float(pnl.mean() / pnl.std(ddof=1) * np.sqrt(252.0 / H)))
    arr = np.asarray(sharpes, dtype=float)
    if arr.size == 0:
        return {"n": 0}
    return {"n": int(arr.size), "mean": float(arr.mean()), "p95": float(np.quantile(arr, 0.95)),
            "max": float(arr.max())}


def eval_beta_neutral(frame: pd.DataFrame, tag: str, pret: pd.DataFrame, reb, spreads,
                      beta_df: pd.DataFrame, n_trials: int, n_perm: int = 0) -> dict:
    """Evaluate a score with beta/class-neutral weights (proj_beta_cls, phase-2 pattern)."""
    d = frame.drop_duplicates(["ts", "code"], keep="last").sort_values(["ts", "code"]).reset_index(drop=True)
    sc = d[d["ts"].isin(set(reb))].copy()
    sc = sc[np.isfinite(sc["score"]) & np.isfinite(sc["scale"]) & (sc["scale"] > 0)]
    xr = sc[["ts", "code", "cls", "score", "scale"]].reset_index(drop=True)
    w = P2.weights_projected(xr, "score", beta_df, "proj_beta_cls", q=Q)
    pnl, det = evalp.run_weight_portfolio(w, pret, spreads=spreads, cost_mult=1.0)
    st = evalp.summarize(pnl, det, h=H, n_trials=n_trials)
    bench, _ = evalp.ew_benchmark(xr[["ts", "code"]], pret, spreads=spreads, cost_mult=1.0)
    diag = evalp.regression_diagnostics(pnl, bench, h=H)
    costs = {}
    for cm in (2, 3):
        p2, _d2 = evalp.run_weight_portfolio(w, pret, spreads=spreads, cost_mult=float(cm))
        costs[f"x{cm}"] = evalp.summarize(p2, None, h=H).get("sharpe")
    cls_map = xr.drop_duplicates("code").set_index("code")["cls"].to_dict()
    wd = P2.weight_diagnostics(w, beta_df, cls_map)
    maxw = w.assign(aw=w["w"].abs()).groupby("ts")["aw"].max()
    ic = evalp.ic_daily(d, score_col="score", ret_col="r_h20", lag=H - 1)
    ic_reb = evalp.ic_daily(d[d["ts"].isin(set(reb))], score_col="score", ret_col="r_h20", lag=H - 1)
    rec = {k: st.get(k) for k in E.KEEP}
    rec.update({
        "tag": tag, "weights": "proj_beta_cls", "q": Q, "score_col": "score",
        "alpha": diag.get("alpha"), "t_alpha": diag.get("t_alpha"),
        "beta": diag.get("beta"), "t_beta": diag.get("t_beta"), "r2": diag.get("r2"),
        "hedged_rolling_sharpe": (diag.get("hedged_rolling") or {}).get("sharpe"),
        "hedged_rolling_t": (diag.get("hedged_rolling") or {}).get("t_hac"),
        "hedged_fullsample_sharpe": (diag.get("hedged_fullsample") or {}).get("sharpe"),
        "costs": costs,
        "ic": ic, "ic_reb": ic_reb,
        "weight_diag": wd,
        "median_max_abs_w": float(maxw.median()),
        "p99_max_abs_w": float(maxw.quantile(0.99)),
        "max_max_abs_w": float(maxw.max()),
        "n_weight_dates": int(w["ts"].nunique()), "n_weight_rows": int(len(w)),
        "n_score_rows": int(len(xr)), "n_score_dates": int(xr["ts"].nunique()),
    })
    if n_perm and n_perm > 0:
        rec["null_perm"] = permutation_null_projected(xr, pret, spreads, beta_df,
                                                      n_perm=n_perm, seed=0)
    return rec


def eval_standard(frame: pd.DataFrame, tag: str, pret: pd.DataFrame, reb, spreads,
                  n_trials: int, n_perm: int = 100) -> dict:
    """Same harness as exp_v3_panel_tf.eval_scores + IC on rebalance dates + score audit."""
    rec = E.eval_scores(frame, tag, pret, reb, spreads, None, n_trials)
    d = frame.drop_duplicates(["ts", "code"], keep="last").sort_values(["ts", "code"]).reset_index(drop=True)
    dd = d[d["ts"].isin(set(reb))]
    rec["ic_reb"] = evalp.ic_daily(dd, score_col="score", ret_col="r_h20", lag=H - 1)
    g = dd.groupby("ts")["score"].std()
    rec["score_audit"] = {
        "n_dates": int(dd["ts"].nunique()), "n_rows": int(len(dd)),
        "n_dates_const_score": int((~np.isfinite(g) | (g < 1e-12)).sum()),
        "min_rows_per_date": int(dd.groupby("ts").size().min()),
    }
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", nargs="+", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--patch", type=int, default=5)
    ap.add_argument("--d-model", type=int, default=16)
    ap.add_argument("--d-ff", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--batch-dates", type=int, default=16)
    ap.add_argument("--max-epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--grad-clip", type=float, default=5.0)
    ap.add_argument("--loss-mode", default="listnet",
                    choices=["listnet", "quantile5", "pairwise", "mse"])
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--mse-weight", type=float, default=0.0)
    ap.add_argument("--device", default="auto", help="auto|cuda|cpu")
    ap.add_argument("--n-perm", type=int, default=100)
    ap.add_argument("--n-trials-total", type=int, default=None,
                    help="N total compté pour le DSR (défaut: 20 + 2 = 22)")
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--skip-beta-neutral", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--preds-dir", default=None)
    args = ap.parse_args()
    t0 = time.time()
    n_trials = int(args.n_trials_total) if args.n_trials_total is not None else N_TRIALS_PRIOR + 2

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
            path = pred_dir / f"panel_tf_torch_{fn}_s{seed}.parquet"
            if args.skip_train and path.exists():
                print(f"skip train {fn} s{seed}", flush=True)
                continue
            pred, info = train_fold(panel, X, folds[fn], seed, args)
            pred.to_parquet(path, index=False)
            fits[f"{fn}/s{seed}"] = info
            gt = f"{info['gpu_time_s']:.2f}s GPU" if info["gpu_time_s"] is not None else "CPU"
            print(f"panel_tf_torch {fn} s{seed} ep {info['history']['best_epoch']:3d} "
                  f"val_mse {info['history']['best_val_mse']:.5f} (const {info['val_mse_const']:.5f}) "
                  f"n_test {info['n_test']} {gt} / {info['elapsed_s']}s", flush=True)

    gpu_times = [v["gpu_time_s"] for v in fits.values() if v.get("gpu_time_s") is not None]
    out: dict = {
        "meta": {
            "experiment": "Phase 3bis — Transformer panel PyTorch GPU (port de A2 3.2) + évaluation bêta-neutre",
            "worktree": str(ROOT), "git_commit": E.git_commit(),
            "h": H, "q": Q, "target": "rank_pct(z_h20) - 0.5 par date (rang CS continu)",
            "features": f"FEATURES_V3 (54) — séquence de {SEQ_LEN} jours par actif, z-score fit seul, "
                        f"patch={args.patch} j par token ({SEQ_LEN // args.patch} tokens)",
            "architecture": f"PyTorch nn.Module — embed {54 * args.patch}->{args.d_model} (patches {args.patch} j) "
                            f"+ position apprise, self-attention temporelle 1 tête sur {SEQ_LEN // args.patch} tokens, "
                            f"LN (sans affine), FFN {args.d_model}->{args.d_ff}->{args.d_model} ReLU, LN, dernier token; "
                            f"attention cross-actifs 1 tête par date ({len(CODES_V3)} slots masqués); "
                            f"tête MLP {args.d_model}->{args.d_model}->1. Même architecture que panel_tf.py (NumPy)",
            "loss": f"{args.loss_mode} (ListNet listwise par date: softmax rangs cibles / tau={args.tau} vs "
                    f"softmax scores), mse_weight={args.mse_weight}",
            "optimizer": f"AdamW (torch) lr={args.lr} wd={args.weight_decay} (découplé, matrices seules) "
                         f"batch_dates={args.batch_dates} grad_clip={args.grad_clip} "
                         f"max_epochs={args.max_epochs} patience={args.patience}",
            "early_stopping": f"inner_val_split({TF.VAL_FRAC}) chronologique, MSE validation sur cible rang, "
                              "meilleurs poids restaurés (critère identique à la référence CPU)",
            "determinism": "torch.manual_seed(seed) + cuda.manual_seed_all, cudnn.deterministic=True, "
                           "cudnn.benchmark=False, ordre des blocs numpy default_rng(seed+7919) (comme CPU)",
            "seeds": list(args.seeds), "folds": fold_names,
            "n_trials_counted": n_trials,
            "prior_trials_v3": N_TRIALS_PRIOR,
            "counted_trials": [
                "panel_tf_torch: port PyTorch GPU du Transformer panel (ListNet listwise, AdamW, seeds 0/1/2, ensemble) — 1 essai",
                "panel_tf_torch beta-neutre: même score, poids proj_beta_cls (sum w=0, sum w*beta=0, classes neutres; ensemble) — 1 essai",
            ],
            "n_trials_note": "N = 20 (docs/TRIALS_V3.md au 24/12/2026) + 2 essais de cette vague = 22 ; "
                             "les évaluations par seed sont des diagnostics de la même variante",
            "beta_neutral": "poids proj_beta_cls de scripts/exp_portfolio_v2.weights_projected "
                            "(motif phase 2 / exp_cs_seed1.py) ; beta = evalp.estimate_daily_betas "
                            "(250 j OLS sur marché EW panel_v3/1d, min_obs 60, clip 0.1) ; "
                            "même harnais evalp.run_weight_portfolio + regression_diagnostics",
            "implementation": "src/skuld/models_v3/panel_tf_torch.py (PyTorch 2.6.0+cu124, autograd)",
            "environment": {"python": sys.version.split()[0], "numpy": np.__version__,
                            "pandas": pd.__version__,
                            "torch": __import__("torch").__version__,
                            "cuda": bool(__import__("torch").cuda.is_available()),
                            "device": (__import__("torch").cuda.get_device_name(0)
                                       if __import__("torch").cuda.is_available() else "cpu")},
            "timing": {
                "gpu_time_s_per_fold_seed": {k: v.get("gpu_time_s") for k, v in fits.items()},
                "fit_wall_s_per_fold_seed": {k: v.get("fit_wall_s") for k, v in fits.items()},
                "mean_gpu_time_per_fold_seed_s": float(np.mean(gpu_times)) if gpu_times else None,
                "total_gpu_time_s": float(np.sum(gpu_times)) if gpu_times else None,
                "total_elapsed_s": None,
            },
            "inputs": {"panel": str(PD), "spreads": "data/spreads_v3.csv", "preds_dir": str(pred_dir)},
        },
        "fits": fits,
    }

    if not args.skip_eval:
        preds = []
        for seed in args.seeds:
            for fn in fold_names:
                p = pred_dir / f"panel_tf_torch_{fn}_s{seed}.parquet"
                if p.exists():
                    preds.append(pd.read_parquet(p))
        if preds:
            pr = pd.concat(preds, ignore_index=True)
            pr["ts"] = pd.to_datetime(pr["ts"], utc=True)
            vres: dict = {}
            frames: dict = {}
            for seed in args.seeds:
                g = pr[pr["seed"] == seed]
                if len(g):
                    frames[f"seed{seed}"] = g
                    vres[f"seed{seed}"] = eval_standard(g, f"panel_tf_torch/seed{seed}", pret, reb,
                                                        spreads, n_trials, args.n_perm)
                    r = vres[f"seed{seed}"]
                    print(f"  panel_tf_torch s{seed}: SR {r['sharpe']:+.3f} t {r['t_hac']:+.2f} "
                          f"a_t {r['t_alpha']:+.2f} b {r['beta']:+.3f} "
                          f"IC {r['ic'].get('ic'):+.4f} (t {r['ic'].get('t_hac'):+.2f}) "
                          f"ICreb {r['ic_reb'].get('ic'):+.4f}", flush=True)
            if len(args.seeds) > 1 and all(f"seed{s}" in vres for s in args.seeds):
                ens = E.ensemble_frame(pr)
                frames["ensemble"] = ens
                vres["ensemble"] = eval_standard(ens, "panel_tf_torch/ensemble", pret, reb,
                                                 spreads, n_trials, args.n_perm)
                r = vres["ensemble"]
                print(f"  panel_tf_torch ens: SR {r['sharpe']:+.3f} t {r['t_hac']:+.2f} "
                      f"a_t {r['t_alpha']:+.2f} b {r['beta']:+.3f} "
                      f"IC {r['ic'].get('ic'):+.4f} (t {r['ic'].get('t_hac'):+.2f}) "
                      f"ICreb {r['ic_reb'].get('ic'):+.4f}", flush=True)
            out["results"] = {"panel_tf_torch": vres}

            if not args.skip_beta_neutral:
                rets, mkt = evalp.daily_market_returns(PD)
                beta_df = evalp.estimate_daily_betas(PD, CODES_V3, reb, lookback=250, min_obs=60,
                                                     beta_clip=0.1, rets=rets, mkt=mkt)
                bres: dict = {}
                for key, frame in frames.items():
                    # beta-neutral proj_beta_cls requires a 'cls' column (weights_projected merges on cls)
                    has_cls = "cls" in frame.columns
                    n_perm = args.n_perm if (key == "ensemble" and has_cls) else 0
                    try:
                        bres[key] = eval_beta_neutral(frame, f"panel_tf_torch/{key}/proj_beta_cls",
                                                      pret, reb, spreads, beta_df, n_trials,
                                                      n_perm=n_perm)
                        r = bres[key]
                        print(f"  beta-neutre {key:9s}: SR {r['sharpe']:+.3f} t {r['t_hac']:+.2f} "
                              f"a_t {r['t_alpha']:+.2f} b {r['beta']:+.3f} "
                              f"hedge {('%.3f' % r['hedged_rolling_sharpe']) if r['hedged_rolling_sharpe'] is not None else 'n/a'} "
                              f"DSR {r['dsr_counted']:.3f} turn {r['turnover']:.2f}", flush=True)
                    except KeyError:
                        # ensemble without cls column – compute standard only
                        bres[key] = None
                        print(f"  beta-neutre {key:9s}: skipped (no 'cls' column in ensemble frame)", flush=True)
                out["beta_neutral"] = {"panel_tf_torch": bres,
                                       "weights": "proj_beta_cls",
                                       "beta_source": "evalp.estimate_daily_betas(panel_v3/1d, 250j, min_obs 60, clip 0.1)"}

    out["_elapsed_s"] = round(time.time() - t0, 1)
    out["meta"]["timing"]["total_elapsed_s"] = out["_elapsed_s"]
    outp = Path(args.out) if args.out else ROOT / "reports" / "exp_v3_panel_tf_torch.json"
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(E.clean(out), indent=1, allow_nan=False), encoding="utf-8")
    print("wrote", outp, f"({out['_elapsed_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
