"""SKULD v3 — NUIT 2026-12-25 : runner Transformer panel avec early stopping sur val IC.

Nouveau script (n'écrase pas exp_v3_panel_tf_torch.py). Utilise PanelTransformerNight
(dropout, cosine LR, arrêt sur moyenne glissante de l'IC de validation, loss "ic").

Exemples :
  python scripts/night_tf.py --tag e1_lr1e3 --loss-mode mse --lr 1e-3 --dropout 0.1 \
      --cosine --early-stop ic --seeds 0 1 2 --out reports/night_e1_lr1e3.json \
      --preds-dir out/night_e1_lr1e3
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
for _p in (str(ROOT / "src"), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import exp_v3_panel_mlp as E  # noqa: E402
import exp_v3_panel_tf as TF  # noqa: E402
import exp_v3_panel_tf_torch as TFT  # noqa: E402
from skuld import evalp  # noqa: E402
from skuld.models_v3.panel_tf_night import PanelTransformerNight  # noqa: E402
from skuld.splits_v3 import FOLDS_1D_V3, FOLD_BOUNDS_V3  # noqa: E402
from skuld.universe_v3 import CODES_V3  # noqa: E402

evalp.FOLD_BOUNDS = FOLD_BOUNDS_V3

H = 20
Q = 0.15
SEQ_LEN = 60
SEEDS_DEFAULT = (0, 1, 2)


def train_fold(panel, X, fold, seed: int, args) -> tuple[pd.DataFrame, dict]:
    t0 = time.time()
    d = TF.prep_fold(panel, X, fold)
    Xstd = d["Xstd"]
    fit, val, test = d["fit"], d["val"], d["test"]
    yf = fit["sub"]["y"].to_numpy("float64")
    yv = val["sub"]["y"].to_numpy("float64")
    model = PanelTransformerNight(
        n_feat=X.shape[1], seq_len=SEQ_LEN, patch=args.patch, d_model=args.d_model, d_ff=args.d_ff,
        n_slots=len(CODES_V3), seed=seed, lr=args.lr, weight_decay=args.weight_decay,
        batch_dates=args.batch_dates, max_epochs=args.max_epochs, patience=args.patience,
        grad_clip=args.grad_clip, loss_mode=args.loss_mode, tau=args.tau, mse_weight=args.mse_weight,
        dropout=args.dropout, cosine=args.cosine, early_stop=args.early_stop, ic_roll=args.ic_roll,
        min_epochs=args.min_epochs, film=args.film, n_heads=args.n_heads, n_layers=args.n_layers,
        device=None if args.device == "auto" else args.device, verbose=False)
    hist = model.fit(Xstd, fit["rows"], fit["cs"], fit["dts"], yf,
                     Xstd, val["rows"], val["cs"], val["dts"], yv)
    score = model.predict_frame(Xstd, test["rows"], test["cs"], test["dts"])
    ts = test["sub"]
    out = pd.DataFrame({
        "ts": pd.to_datetime(ts["ts"], utc=True), "code": ts["code"].astype(str).to_numpy(),
        "cls": ts["cls"].astype(str).to_numpy(), "fold": fold.name, "variant": args.tag,
        "seed": int(seed), "score": score.astype(np.float64),
        "r_h20": ts["r_h20"].to_numpy("float64"), "z_h20": ts["z_h20"].to_numpy("float64"),
        "scale": ts["scale"].to_numpy("float64"),
    })
    info = {"fold": fold.name, "seed": int(seed), "n_fit": int(len(fit["sub"])), "n_val": int(len(val["sub"])),
            "n_test": int(len(out)), "val_mse_const": float(np.var(yv)), "history": hist,
            "n_params": int(sum(p.numel() for p in model.parameters())),
            "device": hist["device"], "gpu_time_s": hist["gpu_time_s"],
            "elapsed_s": round(time.time() - t0, 1)}
    del model
    if args.device != "cpu":
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass
    return out, info


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--features", default="base", choices=["base", "d1exog", "clean37", "clean37_sqrt2"])
    ap.add_argument("--film", action="store_true")
    ap.add_argument("--n-heads", type=int, default=1)
    ap.add_argument("--n-layers", type=int, default=1)
    ap.add_argument("--folds", nargs="+", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS_DEFAULT))
    ap.add_argument("--patch", type=int, default=5)
    ap.add_argument("--d-model", type=int, default=16)
    ap.add_argument("--d-ff", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--cosine", action="store_true")
    ap.add_argument("--early-stop", default="ic", choices=["ic", "mse"])
    ap.add_argument("--ic-roll", type=int, default=5)
    ap.add_argument("--min-epochs", type=int, default=5)
    ap.add_argument("--loss-mode", default="mse", choices=["mse", "listnet", "quantile5", "pairwise", "ic"])
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--mse-weight", type=float, default=0.0)
    ap.add_argument("--batch-dates", type=int, default=16)
    ap.add_argument("--max-epochs", type=int, default=20)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--grad-clip", type=float, default=5.0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--n-perm", type=int, default=0)
    ap.add_argument("--n-trials", type=int, default=51)
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--preds-dir", default=None)
    args = ap.parse_args()
    t0 = time.time()
    pred_dir = Path(args.preds_dir) if args.preds_dir else ROOT / "out" / f"night_{args.tag}"
    pred_dir.mkdir(parents=True, exist_ok=True)
    fold_names = args.folds or [f.name for f in FOLDS_1D_V3]
    folds = {f.name: f for f in FOLDS_1D_V3}

    panel = E.load_panel()
    panel["code_slot"] = panel["code"].map({c: i for i, c in enumerate(CODES_V3)}).astype("int64")
    if args.features in ("base", "clean37", "clean37_sqrt2"):
        X, _C = E.build_inputs(panel)
        if args.features in ("clean37", "clean37_sqrt2"):
            from skuld.features_v3 import CS_RANK_COLS_V3, CS_RANK_V3, FEATURES_V3 as _F3
            _drop = set(CS_RANK_COLS_V3) | {"dow", "month"}
            _keep = [i for i, c in enumerate(_F3) if c not in _drop]
            X = np.ascontiguousarray(X[:, _keep])
            if args.features == "clean37_sqrt2":
                _names = [_F3[i] for i in _keep]
                _idx = [j for j, c in enumerate(_names) if c in set(CS_RANK_V3)]
                X[:, _idx] = X[:, _idx] * np.float32(np.sqrt(2.0))
                print(f"clean37_sqrt2: X {X.shape}, scaled {len(_idx)} cols (sqrt2)", flush=True)
            else:
                print(f"clean37: X {X.shape}", flush=True)
        if args.film:
            import night2_features as NF2
            reg = NF2.regime_matrix(panel)
            X = np.hstack([X.astype(np.float32), reg])
            print(f"film: X {X.shape}", flush=True)
    else:
        import night2_features as NF
        panel, X, _names = NF.build_panel_X(panel)
        panel["code_slot"] = panel["code"].map({c: i for i, c in enumerate(CODES_V3)}).astype("int64")
        print(f"features d1exog: X {X.shape}", flush=True)
    dates = evalp.weekday_dates(panel["ts"])
    reb = evalp.rebalance_dates(dates, H)[:-1]
    pret = evalp.period_returns(TFT.PD, CODES_V3, reb)
    spreads = pd.read_csv(ROOT / "data" / "spreads_v3.csv").set_index("code")["spread_bps_med"].astype(float)

    fits = {}
    for seed in args.seeds:
        for fn in fold_names:
            path = pred_dir / f"panel_tf_night_{fn}_s{seed}.parquet"
            if args.skip_train and path.exists():
                continue
            pred, info = train_fold(panel, X, folds[fn], seed, args)
            pred.to_parquet(path, index=False)
            fits[f"{fn}/s{seed}"] = info
            h = info["history"]
            print(f"{args.tag} {fn} s{seed}: best_ep {h['best_epoch']:3d} ep_run {h['epochs_run']:3d} "
                  f"best_score {h['best_score']:+.4f} val_ic_last {h['val_ic_curve'][-1]:+.4f} "
                  f"gpu {h['gpu_time_s']:.1f}s", flush=True)

    preds = []
    for seed in args.seeds:
        for fn in fold_names:
            p = pred_dir / f"panel_tf_night_{fn}_s{seed}.parquet"
            if p.exists():
                preds.append(pd.read_parquet(p))
    res = {}
    if preds:
        pr = pd.concat(preds, ignore_index=True)
        pr["ts"] = pd.to_datetime(pr["ts"], utc=True)
        for seed in args.seeds:
            g = pr[pr["seed"] == seed]
            if len(g):
                rec = TFT.eval_standard(g, f"{args.tag}/seed{seed}", pret, reb, spreads, args.n_trials, args.n_perm)
                res[f"seed{seed}"] = rec
                print(f"  {args.tag} s{seed}: SR {rec['sharpe']:+.3f} t {rec['t_hac']:+.2f} a_t {rec['t_alpha']:+.2f} "
                      f"IC {rec['ic'].get('ic'):+.4f} (t {rec['ic'].get('t_hac'):+.2f})", flush=True)
        if len(args.seeds) > 1:
            ens = E.ensemble_frame(pr)
            rec = TFT.eval_standard(ens, f"{args.tag}/ensemble", pret, reb, spreads, args.n_trials, args.n_perm)
            res["ensemble"] = rec
            print(f"  {args.tag} ENS: SR {rec['sharpe']:+.3f} t {rec['t_hac']:+.2f} a_t {rec['t_alpha']:+.2f} "
                  f"IC {rec['ic'].get('ic'):+.4f} (t {rec['ic'].get('t_hac'):+.2f}) DSR {rec['dsr_counted']:.3f}", flush=True)

    out = {"meta": {"tag": args.tag, "date": "2026-12-25", "argv": vars(args),
                    "architecture": "PanelTransformerNight (panel_tf_torch + dropout/cosine/val-IC stop)",
                    "n_trials_used": args.n_trials, "folds": fold_names, "seeds": list(args.seeds),
                    "elapsed_s": round(time.time() - t0, 1)},
           "fits": fits, "results": res}
    outp = Path(args.out) if args.out else ROOT / "reports" / f"night_{args.tag}.json"
    outp.write_text(json.dumps(E.clean(out), indent=1, allow_nan=False), encoding="utf-8")
    print("wrote", outp, f"({out['meta']['elapsed_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
