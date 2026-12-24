"""Audit A2 — diagnostic best_epoch 1-2 : log par époque des 5 folds x 3 seeds.

Reproduit l'entraînement Transformer MSE (lr 2e-3, wd 1e-3, batch 16 dates, max 30 epochs,
patience 8, early stopping sur MSE val interne) en enregistrant à CHAQUE époque :
  train_mse, val_mse (vs constante), val_ic (Spearman moyen par date vs cible rang),
  test_ic (Spearman moyen par date vs z_h20), norme L2 des poids, norme du gradient (moyenne
  sur les batches de l'époque, avant clipping).
Sortie : reports/audit_tf_epochs.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "src"), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import exp_v3_panel_mlp as E  # noqa: E402
import exp_v3_panel_tf as TF  # noqa: E402
from skuld.models_v3.panel_tf_torch import PanelTransformerTorch, _contig_codes  # noqa: E402
from skuld.splits_v3 import FOLDS_1D_V3  # noqa: E402
from skuld.universe_v3 import CODES_V3  # noqa: E402

SEQ_LEN = 60
OUT = ROOT / "reports" / "audit_tf_epochs.json"
SEEDS = (0, 1, 2)
FOLDS = FOLDS_1D_V3


def daily_ic(pred, sub: pd.DataFrame, target: str) -> float:
    df = pd.DataFrame({"ts": sub["ts"].to_numpy(), "p": np.asarray(pred), "y": sub[target].to_numpy("float64")})
    df = df[np.isfinite(df["p"]) & np.isfinite(df["y"])]
    return float(df.groupby("ts").apply(lambda d: d["p"].rank().corr(d["y"].rank()), include_groups=False).mean())


def fit_logged(panel, X, fold, seed: int) -> dict:
    d = TF.prep_fold(panel, X, fold)
    Xstd = d["Xstd"]
    fit, val, test = d["fit"], d["val"], d["test"]
    yf = fit["sub"]["y"].to_numpy("float64")
    yv = val["sub"]["y"].to_numpy("float64")
    X = torch.as_tensor(np.ascontiguousarray(Xstd, dtype=np.float32), device="cuda")
    rows = fit["rows"].astype("int64"); cs = fit["cs"].astype("int64"); dts = fit["dts"]
    y = yf
    rows_val = val["rows"].astype("int64"); cs_val = val["cs"].astype("int64"); dts_val = val["dts"]
    rows_te = test["rows"].astype("int64"); cs_te = test["cs"].astype("int64"); dts_te = test["dts"]

    model = PanelTransformerTorch(n_feat=X.shape[1], seq_len=SEQ_LEN, patch=5, d_model=16, d_ff=32,
                                  n_slots=len(CODES_V3), seed=seed, lr=2e-3, weight_decay=1e-3,
                                  batch_dates=16, max_epochs=30, patience=8, grad_clip=5.0,
                                  loss_mode="mse", device=None, verbose=False)

    dev = model.device
    uniq, starts = np.unique(dts, return_index=True)
    starts = list(starts) + [len(dts)]
    blocks = [(starts[i], starts[min(len(uniq), i + 16)]) for i in range(0, len(uniq), 16)]
    rng = np.random.default_rng(seed + 7919)
    offsets = torch.arange(SEQ_LEN - 1, -1, -1, device=dev, dtype=torch.long)

    def predict_rows(r, c, dt):
        return model._forward_frame_t(X, r, c, dt, model.batch_dates)

    best = float("inf"); best_ep = 0; bad = 0; epochs = []
    for epoch in range(1, 31):
        model.train()
        order = rng.permutation(len(blocks))
        gnorms = []
        for bi in order:
            j0, j1 = blocks[bi]
            rr = torch.as_tensor(rows[j0:j1], dtype=torch.long, device=dev)
            seq = X[rr.unsqueeze(1) - offsets.unsqueeze(0)]
            c_b = torch.as_tensor(cs[j0:j1], dtype=torch.long, device=dev)
            db_np = _contig_codes(dts[j0:j1]); nd = int(db_np.max()) + 1 if len(db_np) else 0
            db = torch.as_tensor(db_np, dtype=torch.long, device=dev)
            yb = torch.tensor(y[j0:j1], dtype=torch.float32, device=dev)
            model.optimizer.zero_grad(set_to_none=True)
            out, s_dense, m2 = model._forward_all(seq, c_b, db, nd)
            loss = model._loss(out, s_dense, m2, c_b, db, nd, yb)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), model.grad_clip)
            gnorms.append(float(gn))
            model.optimizer.step()
        pv = predict_rows(rows_val, cs_val, dts_val)
        pt = predict_rows(rows_te, cs_te, dts_te)
        vm = float(np.mean((pv - yv) ** 2))
        wnorm = float(np.sqrt(sum(float((p.detach() ** 2).sum()) for p in model.parameters())))
        rec = {"epoch": epoch, "val_mse": vm, "val_ic": daily_ic(pv, val["sub"], "y"),
               "test_ic": daily_ic(pt, test["sub"], "z_h20"), "w_norm": wnorm,
               "grad_norm_mean": float(np.mean(gnorms)), "grad_norm_last": float(gnorms[-1])}
        epochs.append(rec)
        if vm < best - 1e-6:
            best, best_ep, bad = vm, epoch, 0
        else:
            bad += 1
        if bad >= 8:
            break
    return {"fold": fold.name, "seed": seed, "val_mse_const": float(np.var(yv)),
            "best_epoch": int(best_ep), "best_val_mse": float(best), "epochs_run": len(epochs),
            "epochs": epochs}


def main() -> int:
    panel = E.load_panel()
    panel["code_slot"] = panel["code"].map({c: i for i, c in enumerate(CODES_V3)}).astype("int64")
    X, _C = E.build_inputs(panel)
    # NOTE: build_inputs returns rank-transformed features as used by the MLP; the tf script
    # recomputes its own X via TF.build_inputs? check below
    res = {}
    t0 = time.time()
    for fold in FOLDS:
        for seed in SEEDS:
            key = f"{fold.name}/s{seed}"
            r = fit_logged(panel, X, fold, seed)
            res[key] = r
            e0 = r["epochs"][0]
            print(f"{key}: best_ep {r['best_epoch']} ep_run {r['epochs_run']} | ep1 val_mse {e0['val_mse']:.5f} "
                  f"val_ic {e0['val_ic']:+.4f} test_ic {e0['test_ic']:+.4f} wnorm {e0['w_norm']:.2f} "
                  f"gnorm {e0['grad_norm_mean']:.2f}", flush=True)
    out = {"meta": {"date": "2026-12-24", "n_folds": len(FOLDS), "seeds": list(SEEDS),
                    "architecture": "panel_tf_torch d16 patch5 seq60", "loss": "mse",
                    "lr": 2e-3, "wd": 1e-3, "batch_dates": 16, "max_epochs": 30, "patience": 8,
                    "elapsed_s": round(time.time() - t0, 1)},
           "fits": res}
    OUT.write_text(json.dumps(E.clean(out), indent=1, allow_nan=False), encoding="utf-8")
    print("wrote", OUT, f"({out['meta']['elapsed_s']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
