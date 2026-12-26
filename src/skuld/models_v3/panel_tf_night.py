"""SKULD v3 — NIGHT variant of the panel Transformer (superset of panel_tf_torch).

Adds (only used by scripts/night_*.py; the validated historical model is untouched):
  - dropout (attention output, FFN output, cross-attention output);
  - cosine LR scheduler (CosineAnnealingLR, T_max = max_epochs);
  - early stopping on a rolling mean of the validation daily rank-IC ("val IC") instead of
    val MSE (the MSE criterion was shown to be noise-flat: see DIAG_SKULD_2026-12 §A3);
  - loss_mode "ic": differentiable cross-sectional Pearson IC loss (negative mean per-date
    correlation between scores and the rank target).
"""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from skuld.models_v3.panel_tf_torch import (
    PanelTransformerTorch, _contig_codes, listnet_loss, pairwise_loss, quantile5_target,
)

__all__ = ["PanelTransformerNight", "ic_loss", "daily_ic_np"]


def ic_loss(s_dense: torch.Tensor, y_dense: torch.Tensor, mask: torch.Tensor,
            min_names: int = 5) -> torch.Tensor:
    """Negative mean cross-sectional Pearson correlation per date (differentiable)."""
    m = mask.to(s_dense.dtype)
    n = m.sum(dim=-1, keepdim=True).clamp(min=1.0)
    ok = m.sum(dim=-1) >= int(min_names)
    if not bool(ok.any()):
        return s_dense.sum() * 0.0
    s = s_dense * m
    y = y_dense * m
    ms = s.sum(dim=-1, keepdim=True) / n
    my = y.sum(dim=-1, keepdim=True) / n
    ds = (s - ms) * m
    dy = (y - my) * m
    cov = (ds * dy).sum(dim=-1)
    vs = (ds * ds).sum(dim=-1)
    vy = (dy * dy).sum(dim=-1)
    corr = cov / (torch.sqrt(vs * vy) + 1e-8)
    corr = torch.where(ok, corr, torch.zeros_like(corr))
    return -corr[ok].mean()


def daily_ic_np(pred: np.ndarray, y: np.ndarray, dates: np.ndarray) -> float:
    """Mean per-date Spearman (rank Pearson) between pred and y."""
    pred = np.asarray(pred, dtype="float64")
    y = np.asarray(y, dtype="float64")
    out = []
    for d in np.unique(dates):
        m = dates == d
        if int(m.sum()) < 3:
            continue
        a = pred[m]; b = y[m]
        ra = np.argsort(np.argsort(a)).astype("float64")
        rb = np.argsort(np.argsort(b)).astype("float64")
        ra -= ra.mean(); rb -= rb.mean()
        den = float(np.sqrt((ra * ra).sum() * (rb * rb).sum()))
        if den > 0:
            out.append(float((ra * rb).sum() / den))
    return float(np.mean(out)) if out else float("nan")


class PanelTransformerNight(PanelTransformerTorch):
    def __init__(self, *args, dropout: float = 0.0, cosine: bool = False,
                 early_stop: str = "mse", ic_roll: int = 3, min_epochs: int = 1,
                 film: bool = False, n_heads: int = 1, n_layers: int = 1, **kwargs):
        lm = kwargs.get("loss_mode", "listnet")
        if lm == "ic":
            kwargs["loss_mode"] = "mse"  # parent validation; we restore self.loss_mode below
        super().__init__(*args, **kwargs)
        self.loss_mode = str(lm)
        self.dropout_p = float(dropout)
        self.cosine = bool(cosine)
        self.early_stop = str(early_stop)
        self.ic_roll = max(1, int(ic_roll))
        self.min_epochs = max(1, int(min_epochs))
        # FiLM (Exp E): regime-conditioned modulation of the token embeddings.
        # The regime vector is the LAST 3 columns of X: [log VIX, US10Y-US2Y slope, cs_mkt_vol_20]
        # (standardised train-only by prep_fold like every other column).
        self.film = bool(film)
        if self.film:
            self.film_fc = nn.Linear(3, 2 * self.d)
            nn.init.zeros_(self.film_fc.weight)
            nn.init.zeros_(self.film_fc.bias)
            dev0 = next(self.parameters()).device
            self.film_fc.to(dev0)
        self.drop = nn.Dropout(self.dropout_p)
        self.scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer,
                                                                     T_max=self.max_epochs)
                          if self.cosine else None)
        # --- Chantier 2 options: multi-head temporal attention / stacked temporal blocks
        self.n_heads = int(n_heads)
        self.n_layers = int(n_layers)
        if self.d % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.head_dim = self.d // self.n_heads
        if self.n_heads > 1 or self.n_layers > 1:
            dev0 = next(self.parameters()).device
            if self.n_layers > 1:
                self.Wq_x = nn.ModuleList([nn.Linear(self.d, self.d, bias=False) for _ in range(self.n_layers - 1)])
                self.Wk_x = nn.ModuleList([nn.Linear(self.d, self.d, bias=False) for _ in range(self.n_layers - 1)])
                self.Wv_x = nn.ModuleList([nn.Linear(self.d, self.d, bias=False) for _ in range(self.n_layers - 1)])
                self.ln1_x = nn.ModuleList([nn.LayerNorm(self.d, elementwise_affine=False) for _ in range(self.n_layers - 1)])
                self.ff1_x = nn.ModuleList([nn.Linear(self.d, self.d_ff) for _ in range(self.n_layers - 1)])
                self.ff2_x = nn.ModuleList([nn.Linear(self.d_ff, self.d) for _ in range(self.n_layers - 1)])
                self.ln2_x = nn.ModuleList([nn.LayerNorm(self.d, elementwise_affine=False) for _ in range(self.n_layers - 1)])
                for mods in (self.Wq_x, self.Wk_x, self.Wv_x, self.ln1_x, self.ff1_x, self.ff2_x, self.ln2_x):
                    mods.to(dev0)
            # rebuild the optimizer (new parameters) and the cosine scheduler on it
            self.optimizer = torch.optim.AdamW(self._param_groups(), lr=self.lr, weight_decay=self.wd)
            if self.cosine:
                self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=self.max_epochs)

    # --------------------------------------------------------------- forward
    def _temporal(self, E: torch.Tensor) -> torch.Tensor:
        """Temporal self-attention block(s), n_heads heads, n_layers stacked blocks."""
        M, T, d = E.shape
        for l in range(self.n_layers):
            if l == 0:
                Wq, Wk, Wv, ln1, ff1, ff2, ln2 = self.Wq, self.Wk, self.Wv, self.ln1, self.ff1, self.ff2, self.ln2
            else:
                Wq, Wk, Wv = self.Wq_x[l - 1], self.Wk_x[l - 1], self.Wv_x[l - 1]
                ln1, ff1, ff2, ln2 = self.ln1_x[l - 1], self.ff1_x[l - 1], self.ff2_x[l - 1], self.ln2_x[l - 1]
            Q = Wq(E); K = Wk(E); V = Wv(E)
            if self.n_heads == 1:
                logits = torch.matmul(Q, K.transpose(1, 2)) * self.scale
                A = torch.softmax(logits, dim=-1)
                O = self.drop(torch.matmul(A, V))
            else:
                h, hd = self.n_heads, self.head_dim
                Qh = Q.view(M, T, h, hd).transpose(1, 2)
                Kh = K.view(M, T, h, hd).transpose(1, 2)
                Vh = V.view(M, T, h, hd).transpose(1, 2)
                logits = torch.matmul(Qh, Kh.transpose(-2, -1)) * (1.0 / (hd ** 0.5))
                Ah = torch.softmax(logits, dim=-1)
                O = torch.matmul(Ah, Vh).transpose(1, 2).reshape(M, T, d)
                O = self.drop(O)
            Y1 = ln1(E + O)
            G = self.drop(ff2(F.relu(ff1(Y1))))
            E = ln2(Y1 + G)
        return E

    def _forward_all(self, seq: torch.Tensor, code_slot: torch.Tensor,
                     date_block: torch.Tensor, n_dates: int):
        if self.n_heads == 1 and self.n_layers == 1:
            return super()._forward_all(seq, code_slot, date_block, n_dates)
        M, L, _F = seq.shape
        tok = seq.reshape(M, self.T, self.F_in)
        E = self.embed(tok) + self.pos.unsqueeze(0)
        if self.film:
            reg = seq[:, -1, -3:]
            gb = self.film_fc(reg)
            E = E * (1.0 + gb[:, : self.d]).unsqueeze(1) + gb[:, self.d :].unsqueeze(1)
        Y2 = self._temporal(E)
        h = Y2[:, -1, :]

        B = int(n_dates); n_slots = self.n_slots; S = B * n_slots
        idx = date_block * n_slots + code_slot
        dense_h = torch.zeros((S, self.d), device=seq.device, dtype=seq.dtype)
        dense_h = dense_h.index_copy(0, idx, h)
        mask = torch.zeros(S, dtype=torch.bool, device=seq.device)
        mask[idx] = True

        qc = self.Wcq(dense_h).view(B, n_slots, self.d)
        kc = self.Wck(dense_h).view(B, n_slots, self.d)
        vc = self.Wcv(dense_h).view(B, n_slots, self.d)
        logits_c = torch.matmul(qc, kc.transpose(1, 2)) * self.scale
        m2 = mask.view(B, n_slots)
        logits_c = logits_c.masked_fill(~m2.unsqueeze(1), -1e9)
        A_c = torch.softmax(logits_c, dim=-1)
        O_c = self.drop(torch.matmul(A_c, vc)) * m2.unsqueeze(-1).to(seq.dtype)
        dense_h2 = dense_h + O_c.reshape(S, self.d)
        dense_hc = self.ln_c(dense_h2) * mask.unsqueeze(-1).to(seq.dtype)
        h2 = dense_hc[idx]
        H1 = F.relu(self.fc1(h2))
        out = self.fc2(H1).squeeze(-1)

        s_flat = torch.zeros(S, device=seq.device, dtype=seq.dtype)
        s_flat = s_flat.index_copy(0, idx, out)
        s_dense = s_flat.view(B, n_slots)
        return out, s_dense, m2

    def _loss(self, out, s_dense, mask, code_slot, date_block, n_dates, y):
        if self.loss_mode == "ic":
            S = int(n_dates) * self.n_slots
            y_flat = torch.zeros(S, device=out.device, dtype=out.dtype)
            idx = date_block * self.n_slots + code_slot
            y_flat = y_flat.index_copy(0, idx, y)
            y_dense = y_flat.view(int(n_dates), self.n_slots)
            loss = ic_loss(s_dense, y_dense, mask, min_names=self.min_names)
            if self.mse_weight > 0:
                loss = loss + self.mse_weight * F.mse_loss(out, y)
            return loss
        return super()._loss(out, s_dense, mask, code_slot, date_block, n_dates, y)

    # ----------------------------------------------------------------- train
    def fit(self, Xstd, row_fit, cs_fit, dates_fit, y_fit,
            Xstd_val, row_val, cs_val, dates_val, y_val) -> dict:
        device = self.device
        X = torch.as_tensor(np.ascontiguousarray(Xstd, dtype=np.float32), device=device)
        rows = np.asarray(row_fit, dtype=np.int64)
        cs = np.asarray(cs_fit, dtype=np.int64)
        dts = np.asarray(dates_fit)
        y = np.asarray(y_fit, dtype=np.float64)
        rows_val = np.asarray(row_val, dtype=np.int64)
        cs_val = np.asarray(cs_val, dtype=np.int64)
        dts_val = np.asarray(dates_val)
        y_val = np.asarray(y_val, dtype=np.float64)

        uniq, starts = np.unique(dts, return_index=True)
        starts = list(starts) + [len(dts)]
        blocks = []
        b = max(1, self.batch_dates)
        for i in range(0, len(uniq), b):
            blocks.append((starts[i], starts[min(len(uniq), i + b)]))
        rng = np.random.default_rng(self.seed + 7919)
        offsets = torch.arange(self.L - 1, -1, -1, device=device, dtype=torch.long)

        def val_pred() -> np.ndarray:
            return self._forward_frame_t(X, rows_val, cs_val, dts_val, self.batch_dates)

        best_score = -float("inf") if self.early_stop == "ic" else float("inf")
        best_epoch = 0
        bad = 0
        va_mse: list[float] = []
        va_ic: list[float] = []
        tr_logs: list[dict] = []
        best_state = None

        if device.type == "cuda":
            torch.cuda.synchronize(device)
            ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ev0.record()
        t_wall0 = time.perf_counter()
        for epoch in range(1, self.max_epochs + 1):
            self.train()
            order = rng.permutation(len(blocks))
            for bi in order:
                j0, j1 = blocks[bi]
                r = torch.as_tensor(rows[j0:j1], dtype=torch.long, device=device)
                seq = X[r.unsqueeze(1) - offsets.unsqueeze(0)]
                cs_b = torch.as_tensor(cs[j0:j1], dtype=torch.long, device=device)
                db_np = _contig_codes(dts[j0:j1])
                nd = int(db_np.max()) + 1 if len(db_np) else 0
                db = torch.as_tensor(db_np, dtype=torch.long, device=device)
                yb = torch.tensor(y[j0:j1], dtype=torch.float32, device=device)
                self.optimizer.zero_grad(set_to_none=True)
                out, s_dense, m2 = self._forward_all(seq, cs_b, db, nd)
                loss = self._loss(out, s_dense, m2, cs_b, db, nd, yb)
                loss.backward()
                if self.grad_clip and self.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(self.parameters(), self.grad_clip)
                self.optimizer.step()
                self._step += 1
            pv = val_pred()
            vm = float(np.mean((pv - y_val) ** 2))
            vi = daily_ic_np(pv, y_val, dts_val)
            va_mse.append(vm)
            va_ic.append(vi)
            tm = None
            if epoch == 1 or epoch % 5 == 0:
                with torch.no_grad():
                    self.eval()
                    pt = np.zeros(len(rows), dtype=np.float64)
                    for bi in range(len(blocks)):
                        j0, j1 = blocks[bi]
                        r = torch.as_tensor(rows[j0:j1], dtype=torch.long, device=device)
                        sq = X[r.unsqueeze(1) - offsets.unsqueeze(0)]
                        cs_b = torch.as_tensor(cs[j0:j1], dtype=torch.long, device=device)
                        db_np = _contig_codes(dts[j0:j1])
                        nd = int(db_np.max()) + 1 if len(db_np) else 0
                        db = torch.as_tensor(db_np, dtype=torch.long, device=device)
                        o, _sd, _m = self._forward_all(sq, cs_b, db, nd)
                        pt[j0:j1] = o.to("cpu", dtype=torch.float64).numpy()
                tm = float(np.mean((pt - y) ** 2))
                tr_logs.append({"epoch": epoch, "train_mse": tm})

            warm = False
            if self.early_stop == "ic":
                if len(va_ic) < self.min_epochs:
                    score = float("nan")
                    improved = False
                    warm = True          # no patience/best update before min_epochs
                else:
                    recent = [x for x in va_ic[-self.ic_roll:] if np.isfinite(x)]
                    score = float(np.mean(recent)) if recent else -float("inf")
                    improved = score > best_score + 1e-5
            else:
                score = vm
                improved = vm < best_score - 1e-6
            if improved:
                best_score = score
                best_epoch = epoch
                bad = 0
                best_state = {k: v.detach().to("cpu").clone() for k, v in self.state_dict().items()}
            elif not warm:
                bad += 1
            if self.scheduler is not None:
                self.scheduler.step()
            if bad >= self.patience:
                break
        fit_wall = time.perf_counter() - t_wall0
        gpu_time = None
        if device.type == "cuda":
            ev1.record(); torch.cuda.synchronize(device)
            gpu_time = float(ev0.elapsed_time(ev1) / 1000.0)
        if best_state is not None:
            self.load_state_dict(best_state)
        self.eval()
        return {
            "best_epoch": int(best_epoch),
            "best_score": float(best_score),
            "criterion": self.early_stop,
            "epochs_run": int(len(va_mse)),
            "final_val_mse": float(va_mse[-1]) if va_mse else None,
            "val_mse_curve": [float(v) for v in va_mse],
            "val_ic_curve": [float(v) for v in va_ic],
            "train_mse_points": tr_logs,
            "gpu_time_s": None if gpu_time is None else round(gpu_time, 3),
            "fit_wall_s": round(float(fit_wall), 3),
            "device": str(device),
        }
