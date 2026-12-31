"""SKULD v4 Phase C — M2_tf : Panel Transformer v4 (torch, GTX 1660 Ti, AMP fp16), sorties 4 h × 2 cibles.

Évolution (sous-ensemble) : L=20 pas de temps, 12 features TS, d_model=32, 2 têtes, 1 bloc temporel,
statiques (CS/CSB/ctx) projetées en parallèle, masque NaN explicite, loss 0.4(1−IC)+0.4 Huber+0.2 Pinball,
AdamW + warmup/cosine + EMA + grad_clip, 2 seeds.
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
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from skuld_v4 import phase_c_pipeline as PL  # noqa: E402

PC = PL.PC
TS_SUB = ["ts_ret_1", "ts_ret_5", "ts_ret_20", "ts_ret_60", "ts_rv_5", "ts_rv_10", "ts_rv_20", "ts_rv_60",
          "ts_atr_14_pct", "ts_drawdown_20", "ts_zscore_20", "ts_skew_20"]
L = 20
TAUS = (0.10, 0.50, 0.90)


class PanelTF(nn.Module):
    def __init__(self, f_ts, f_static, d=32, heads=2, L=20, n_out=8, p=0.2):
        super().__init__()
        self.ts_proj = nn.Linear(f_ts, d)
        self.pos = nn.Parameter(torch.zeros(1, L, d))
        enc = nn.TransformerEncoderLayer(d, heads, dim_feedforward=64, dropout=p, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, num_layers=1)
        self.static_proj = nn.Linear(f_static, d)
        self.norm1 = nn.LayerNorm(d)
        self.norm2 = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Dropout(p), nn.Linear(d, d), nn.GELU(), nn.Dropout(p), nn.Linear(d, n_out))

    def forward(self, x_seq, mask, x_static):
        h = self.ts_proj(x_seq) * mask[..., None]
        h = h + self.pos[:, : x_seq.shape[1], :]
        h = self.enc(h, src_key_padding_mask=~mask)
        h = h[:, -1, :]
        s = self.static_proj(x_static)
        return self.head(self.norm1(h) + self.norm2(s))


def build_batch(rows, t_idx, c_idx, W, maskW, S, Z):
    seq_idx = t_idx[rows][:, None] - np.arange(L - 1, -1, -1)[None, :]
    valid = seq_idx >= 0
    seq_idx_c = np.clip(seq_idx, 0, None)
    xs = W[seq_idx_c, c_idx[rows][:, None], :] * valid[..., None].astype(np.float32)
    return (torch.from_numpy(xs), torch.from_numpy(valid), torch.from_numpy(S[rows]), torch.from_numpy(Z[rows]),
            torch.from_numpy(t_idx[rows]))


def hybrid_loss(pred, z, tdates):
    huber = F.smooth_l1_loss(pred, z, beta=1.0)
    # IC par date cross-section
    uniq = torch.unique(tdates)
    ics = []
    for k in range(pred.shape[1]):
        num = 0.0; cnt = 0
        for u in uniq.tolist():
            m = tdates == u
            if int(m.sum()) < 5:
                continue
            a = pred[m, k] - pred[m, k].mean(); b = z[m, k] - z[m, k].mean()
            sa = a.pow(2).sum().sqrt(); sb = b.pow(2).sum().sqrt()
            if sa > 1e-8 and sb > 1e-8:
                num = num + (a * b).sum() / (sa * sb); cnt += 1
        if cnt:
            ics.append(num / cnt)
    ic = torch.stack(ics).mean() if ics else torch.tensor(0.0)
    # pinball (quantiles fixes t_5 standardisés)
    from scipy import stats as st
    qoff = torch.tensor([st.t.ppf(t, PL.NU_T) * math.sqrt((PL.NU_T - 2) / PL.NU_T) for t in TAUS], dtype=torch.float32,
                        device=pred.device)
    pin = 0.0
    for j, tau in enumerate(TAUS):
        u = z - (pred + qoff[j])
        pin = pin + torch.maximum(tau * u, (tau - 1) * u).mean()
    pin = pin / len(TAUS)
    return 0.4 * (1.0 - ic) + 0.4 * huber + 0.2 * pin


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--max_folds", type=int, default=5)
    args = ap.parse_args()
    torch.manual_seed(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df, blocks = PL.load_merged()
    di = PL.date_factor(df)
    folds = PL.folds_from_qc()
    sigma = {h: d[f"sigma_{h}"].to_numpy(float) for h, d in
             [(h, pd.read_parquet(PC / "sigma_oof.parquet")) for h in PL.H_LIST]}
    # sigma complet (train)
    import v4_phase_c_run as RUN
    sf = RUN.build_sigma_full(df)
    sigma = {h: np.where(np.isfinite(sigma[h]), sigma[h], sf[h]) for h in PL.H_LIST}

    ts = df[TS_SUB].to_numpy(np.float32)
    stat_cols = [c for c in df.columns if c.startswith(("cs_", "csb_", "ctx_"))]
    Sraw = df[stat_cols].to_numpy(np.float32)

    udates = np.sort(df["ts"].unique()); tmap = {d: i for i, d in enumerate(udates)}
    t_idx = df["ts"].map(tmap).to_numpy()
    ucodes = np.sort(df["code"].unique()); cmap = {c: i for i, c in enumerate(ucodes)}
    c_idx = df["code"].map(cmap).to_numpy()
    T, N = len(udates), len(ucodes)
    W = np.zeros((T, N, ts.shape[1]), dtype=np.float32)
    maskW = np.zeros((T, N), dtype=bool)
    W[t_idx, c_idx] = np.nan_to_num(ts, nan=0.0)
    maskW[t_idx, c_idx] = np.isfinite(ts).all(axis=1)

    Z = np.zeros((len(df), 8), dtype=np.float32)
    k = 0
    for h in PL.H_LIST:
        s = np.maximum(sigma[h], 1e-9)
        for t in PL.TARGETS:
            y = df[f"{t}_bps_{h}"].to_numpy(float)
            Z[:, k] = np.clip(y / s, -4, 4).astype(np.float32)
            k += 1

    # standardisation des statiques (train de chaque fold)
    out = {"mu": {f"{h}_{t}": np.full(len(df), np.nan) for h in PL.H_LIST for t in PL.TARGETS}}
    seeds = [int(x) for x in args.seeds.split(",")]

    for fi, f in enumerate(folds[: args.max_folds]):
        t0 = time.time()
        tr_dates = np.where(np.arange(T) <= f["train_end"])[0]
        te_dates = np.where((np.arange(T) >= f["test_start"]) & (np.arange(T) <= f["test_end"]))[0]
        tr_rows = np.isin(t_idx, tr_dates) & (np.isfinite(Z).all(axis=1)) & (np.abs(Z).sum(axis=1) > 0)
        # standardisation train-only
        mu_s = np.nanmean(Sraw[tr_rows], axis=0); sd_s = np.nanstd(Sraw[tr_rows], axis=0); sd_s[sd_s == 0] = 1.0
        S = np.clip((Sraw - mu_s) / sd_s, -6, 6); S = np.nan_to_num(S, nan=0.0).astype(np.float32)
        miss_cols = [j for j in range(Sraw.shape[1]) if np.isnan(Sraw[tr_rows, j]).mean() > 0.02]
        Sm = np.concatenate([S, np.isnan(Sraw[:, miss_cols]).astype(np.float32)], axis=1)

        preds_te = []
        for sd in seeds:
            torch.manual_seed(sd); np.random.seed(sd)
            model = PanelTF(len(TS_SUB), Sm.shape[1], d=32, heads=2, L=L, n_out=8, p=0.2).to(dev)
            opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-3)
            rows_tr = np.where(tr_rows)[0]
            n_batches = max(1, len(tr_dates) // 16)
            total_steps = n_batches * args.epochs
            sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / (0.05 * total_steps + 1)) *
                                                      (0.5 * (1 + math.cos(math.pi * min(1.0, s / total_steps)))))
            scaler = torch.cuda.amp.GradScaler(enabled=(dev.type == "cuda"))
            ema = {k2: v.detach().clone() for k2, v in model.state_dict().items()}
            rng = np.random.default_rng(sd)
            step = 0
            for ep in range(args.epochs):
                rng.shuffle(rows_tr)
                for b in range(0, len(rows_tr), 496):   # ~16 dates × 31 codes
                    rows = rows_tr[b:b + 496]
                    xs, mk, st, zz, td = build_batch(rows, t_idx, c_idx, W, maskW, Sm, Z)
                    xs, st, zz = xs.to(dev), st.to(dev), zz.to(dev)
                    with torch.cuda.amp.autocast(enabled=(dev.type == "cuda")):
                        pr = model(xs, mk.to(dev), st)
                        loss = hybrid_loss(pr, zz, td)
                    opt.zero_grad(); scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    scaler.step(opt); scaler.update(); sched.step()
                    step += 1
                    with torch.no_grad():
                        for k2, v in model.state_dict().items():
                            ema[k2].mul_(0.995).add_(v.detach(), alpha=0.005)
            model.load_state_dict(ema)
            model.eval()
            rows_te = np.where(np.isin(t_idx, te_dates))[0]
            pr_list = []
            with torch.no_grad():
                for b in range(0, len(rows_te), 992):
                    rows = rows_te[b:b + 992]
                    xs, mk, st, zz, td = build_batch(rows, t_idx, c_idx, W, maskW, Sm, Z)
                    with torch.cuda.amp.autocast(enabled=(dev.type == "cuda")):
                        pr = model(xs.to(dev), mk.to(dev), st.to(dev))
                    pr_list.append(pr.float().cpu().numpy())
            preds_te.append(np.concatenate(pr_list))
        P = np.mean(preds_te, axis=0)   # (n_te, 8) en z
        k = 0
        for h in PL.H_LIST:
            s = sigma[h][rows_te]
            for t in PL.TARGETS:
                out["mu"][f"{h}_{t}"][rows_te] = P[:, k] * s
                k += 1
        print(f"fold {fi} done in {time.time()-t0:.0f}s", flush=True)

    o = df[["ts", "code"]].copy()
    for k2, v in out["mu"].items():
        o[f"mu_{k2}"] = v
    for h in PL.H_LIST:
        o[f"sigma_{h}"] = sigma[h]
    o.to_parquet(PC / "oof_M2_tf.parquet", index=False)
    print("wrote oof_M2_tf.parquet", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
