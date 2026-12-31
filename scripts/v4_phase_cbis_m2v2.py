"""C14 — M2_tf_v2 : CS+CSB en entrée, Contexte en gating (FiLM sigmoid), loss IC cross-section + Huber, H={10,20,60}."""
from __future__ import annotations

import math, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from skuld_v4 import phase_c_pipeline as PL  # noqa: E402
import v4_phase_c_run as RUN  # noqa: E402
PC = PL.PC; H3 = (10, 20, 60); TG = PL.TARGETS


class TFv2(nn.Module):
    def __init__(self, f_cs, f_ctx, d=32, n_out=6, p=0.2):
        super().__init__()
        self.cs = nn.Linear(f_cs, d)
        self.ctx = nn.Sequential(nn.Linear(f_ctx, d), nn.GELU(), nn.Linear(d, 2 * d))
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Dropout(p), nn.Linear(d, n_out))

    def forward(self, x_cs, x_ctx):
        h = self.cs(x_cs)
        gb = self.ctx(x_ctx)
        g = torch.sigmoid(gb[:, : h.shape[1]]); b = gb[:, h.shape[1]:]
        return self.head(h * (1 + g) + b)


def loss_fn(pred, z, tdates):
    huber = F.smooth_l1_loss(pred, z, beta=1.0)
    ics = []
    for u in torch.unique(tdates).tolist():
        m = tdates == u
        if int(m.sum()) < 5:
            continue
        a = pred[m] - pred[m].mean(0); bb = z[m] - z[m].mean(0)
        num = (a * bb).sum(0); den = a.pow(2).sum(0).sqrt() * bb.pow(2).sum(0).sqrt() + 1e-8
        ics.append((num / den).mean())
    ic = torch.stack(ics).mean() if ics else torch.tensor(0.0)
    return -0.7 * ic + 0.3 * huber


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df, blocks = PL.load_merged()
    di = PL.date_factor(df); folds = PL.folds_from_qc()
    sigma = RUN.load_sigma(df); sf = RUN.build_sigma_full(df)
    sigma = {h: np.where(np.isfinite(sigma[h]), sigma[h], sf[h]) for h in PL.H_LIST}
    cs = [c for c in df.columns if c.startswith(("cs_", "csb_"))]
    ctx = [c for c in df.columns if c.startswith("ctx_")]
    C = np.nan_to_num(df[cs].to_numpy(np.float32), nan=0.0)
    K = df[ctx].to_numpy(np.float32)
    udates = np.sort(df["ts"].unique()); tmap = {d: i for i, d in enumerate(udates)}
    t_idx = df["ts"].map(tmap).to_numpy()
    Z = np.zeros((len(df), 6), np.float32); k = 0
    for h in H3:
        s = np.maximum(sigma[h], 1e-9)
        for t in TG:
            Z[:, k] = np.clip(df[f"{t}_bps_{h}"].to_numpy(float) / s, -4, 4); k += 1
    out = {f"{h}_{t}": np.full(len(df), np.nan) for h in H3 for t in TG}
    for fi, f in enumerate(folds):
        t0 = time.time()
        tr_rows = np.where((t_idx <= f["train_end"]) & (np.abs(Z).sum(1) > 0) & np.isfinite(Z).all(1))[0]
        te_rows = np.where((t_idx >= f["test_start"]) & (t_idx <= f["test_end"]))[0]
        # normalisation train-only du contexte (imputation + standardisation, masque)
        muK = np.nanmean(K[tr_rows], 0); sdK = np.nanstd(K[tr_rows], 0); sdK[sdK == 0] = 1
        Kn = np.clip((K - muK) / sdK, -6, 6); Kn = np.nan_to_num(Kn, nan=0.0).astype(np.float32)
        miss = [j for j in range(K.shape[1]) if np.isnan(K[tr_rows, j]).mean() > 0.02]
        Kn = np.concatenate([Kn, np.isnan(K[:, miss]).astype(np.float32)], 1)
        preds = []
        for sd in (0, 1):
            torch.manual_seed(sd); np.random.seed(sd)
            m = TFv2(C.shape[1], Kn.shape[1], 32, 6, 0.2).to(dev)
            opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=1e-3)
            rng = np.random.default_rng(sd); rows = tr_rows.copy(); step = 0
            nb = max(1, len(rows) // 496); total = nb * 6
            sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / (0.05 * total + 1)) *
                                                    0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
            scaler = torch.cuda.amp.GradScaler(enabled=(dev.type == "cuda"))
            for ep in range(6):
                rng.shuffle(rows)
                for b in range(0, len(rows), 496):
                    r = rows[b:b + 496]
                    xc = torch.from_numpy(C[r]).to(dev); xk = torch.from_numpy(Kn[r]).to(dev)
                    zz = torch.from_numpy(Z[r]).to(dev); td = torch.from_numpy(t_idx[r])
                    with torch.cuda.amp.autocast(enabled=(dev.type == "cuda")):
                        pr = m(xc, xk); loss = loss_fn(pr, zz, td)
                    opt.zero_grad(); scaler.scale(loss).backward()
                    scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0)
                    scaler.step(opt); scaler.update(); sch.step(); step += 1
            m.eval(); pl = []
            with torch.no_grad():
                for b in range(0, len(te_rows), 992):
                    r = te_rows[b:b + 992]
                    with torch.cuda.amp.autocast(enabled=(dev.type == "cuda")):
                        pl.append(m(torch.from_numpy(C[r]).to(dev), torch.from_numpy(Kn[r]).to(dev)).float().cpu().numpy())
            preds.append(np.concatenate(pl))
        P = np.mean(preds, 0); k = 0
        for h in H3:
            s = sigma[h][te_rows]
            for t in TG:
                out[f"{h}_{t}"][te_rows] = P[:, k] * s; k += 1
        print(f"fold {fi} {time.time()-t0:.0f}s", flush=True)
    o = df[["ts", "code"]].copy()
    for kk, v in out.items():
        o[f"mu_{kk}"] = v
    for h in PL.H_LIST:
        o[f"sigma_{h}"] = sigma[h]
    o.to_parquet(PC / "oof_M2_tf_v2.parquet", index=False)
    print("wrote M2_tf_v2", flush=True)


if __name__ == "__main__":
    main()
