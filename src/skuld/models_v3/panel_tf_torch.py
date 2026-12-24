"""SKULD v3 — Phase 3bis : Transformer panel PyTorch (GPU) — port fidèle de panel_tf.py.

Architecture (identique à la référence NumPy, pour comparaison directe GPU vs CPU) ::

    S_i = 60 derniers jours de features v3 de l'actif i        (L=60, F=54, standardisées fit)
    E_i = S_patches W_e + b_e + P                              patches 5 j -> 12 tokens, d=16
    O_i = softmax(Q_i K_i^T / sqrt(d)) V_i                     self-attention temporelle 1 tête
    Y_i = LN(E_i + O_i);  Z_i = LN(Y_i + FFN(Y_i))             bloc Transformer (sans dropout)
    h_i = Z_i[dernier token]                                   résumé temporel de l'actif
    h'_i = LN(h_i + Attn_cross(h)_i)                           attention cross-actifs par date
    score_i = MLP(h'_i)                                        d -> d -> 1

Différences assumées avec la version NumPy (documentées dans docs/EXP_V3_PANEL_TF_TORCH.md) :
- entraînement **PyTorch sur GPU** (CUDA si disponible), autograd ;
- optimiseur **AdamW** (weight decay découplé sur les matrices, 0 sur biais/position) ;
- perte rang **listwise** ListNet (softmax des rangs cibles / tau vs softmax des scores par date),
  ou quantiles K=5 listwise, ou pairwise (RankNet dense), ou mse — `loss_mode` ;
- early stopping inchangé : MSE de validation interne chronologique sur la cible rang (même
  critère que la référence CPU), meilleurs poids restaurés ;
- déterminisme : torch.manual_seed(seed) à la construction, cudnn.deterministic=True,
  cudnn.benchmark=False, ordre des blocs de dates par numpy default_rng(seed + 7919) comme CPU.
"""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["PanelTransformerTorch", "listnet_loss", "quantile5_target", "pairwise_loss"]

N_SLOTS = 31  # 31 instruments du panier v3


def quantile5_target(y_dense: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Map a per-date rank target in [-0.5, 0.5] to K=5 quantile bucket centres (masked slots 0)."""
    b = torch.floor((y_dense + 0.5).clamp(0.0, 0.999999) * 5.0)
    yq = (b + 0.5) / 5.0 - 0.5
    return torch.where(mask, yq, torch.zeros_like(yq))


def listnet_loss(s_dense: torch.Tensor, y_dense: torch.Tensor, mask: torch.Tensor,
                 tau: float = 0.1, min_names: int = 5) -> torch.Tensor:
    """Listwise ListNet cross-entropy per date on dense (B, n_slots) score / target tensors.

    p_true = softmax(y / tau) over the assets present on the date; p_pred = softmax(s).
    Loss = mean over dates (with >= min_names assets) of CE(p_true, p_pred).
    """
    neg = -1e9
    s = s_dense.masked_fill(~mask, neg)
    y_for_p = y_dense.masked_fill(~mask, neg)
    p_true = torch.softmax(y_for_p / float(tau), dim=-1) * mask.to(s_dense.dtype)
    log_p = torch.log_softmax(s, dim=-1)
    log_p = torch.where(mask, log_p, torch.zeros_like(log_p))
    ce = -(p_true * log_p).sum(dim=-1)
    counts = mask.sum(dim=-1)
    valid = counts >= int(min_names)
    if not bool(valid.any()):
        return s_dense.sum() * 0.0
    return ce[valid].mean()


def pairwise_loss(s_dense: torch.Tensor, y_dense: torch.Tensor, mask: torch.Tensor,
                  tau: float = 0.1) -> torch.Tensor:
    """Pairwise RankNet logistic loss over all ordered pairs (i, j) per date with y_i > y_j."""
    diff = s_dense.unsqueeze(2) - s_dense.unsqueeze(1)          # (B, n, n): s_i - s_j
    dy = y_dense.unsqueeze(2) - y_dense.unsqueeze(1)
    pair_mask = mask.unsqueeze(2) & mask.unsqueeze(1) & (dy > 0)
    if not bool(pair_mask.any()):
        return s_dense.sum() * 0.0
    loss = F.softplus(-diff / float(tau)) * pair_mask.to(s_dense.dtype)
    return loss.sum() / pair_mask.sum().to(s_dense.dtype)


def _contig_codes(values) -> np.ndarray:
    """Contiguous 0..D-1 integer codes for a sorted array of (integer) date codes."""
    v = np.asarray(values)
    if v.size == 0:
        return np.zeros(0, dtype=np.int64)
    uniq, inv = np.unique(v, return_inverse=True)
    return inv.astype(np.int64)


class PanelTransformerTorch(nn.Module):
    def __init__(self, n_feat: int, seq_len: int = 60, patch: int = 5, d_model: int = 16,
                 d_ff: int = 32, n_slots: int = N_SLOTS, seed: int = 0, lr: float = 2e-3,
                 weight_decay: float = 1e-3, batch_dates: int = 16, max_epochs: int = 30,
                 patience: int = 8, grad_clip: float = 5.0, loss_mode: str = "listnet",
                 tau: float = 0.1, mse_weight: float = 0.0, min_names: int = 5,
                 device: str | None = None, verbose: bool = False):
        super().__init__()
        self.n_feat = int(n_feat)
        self.L = int(seq_len)
        self.patch = int(patch)
        if self.L % self.patch != 0:
            raise ValueError("seq_len must be divisible by patch")
        self.T = self.L // self.patch
        self.F_in = self.n_feat * self.patch
        self.d = int(d_model)
        self.d_ff = int(d_ff)
        self.n_slots = int(n_slots)
        self.seed = int(seed)
        self.lr = float(lr)
        self.wd = float(weight_decay)
        self.batch_dates = int(batch_dates)
        self.max_epochs = int(max_epochs)
        self.patience = int(patience)
        self.grad_clip = float(grad_clip)
        self.loss_mode = str(loss_mode)
        if self.loss_mode not in ("listnet", "quantile5", "pairwise", "mse"):
            raise ValueError(f"unknown loss_mode {loss_mode}")
        self.tau = float(tau)
        self.mse_weight = float(mse_weight)
        self.min_names = int(min_names)
        self.verbose = bool(verbose)
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        # --- determinism
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        # --- layers (same definitions as NumPy PanelTransformer)
        d, h, F_in, T = self.d, self.d_ff, self.F_in, self.T
        self.embed = nn.Linear(F_in, d)
        self.pos = nn.Parameter(torch.randn(T, d) * 0.1)
        self.Wq = nn.Linear(d, d, bias=False)
        self.Wk = nn.Linear(d, d, bias=False)
        self.Wv = nn.Linear(d, d, bias=False)
        self.ln1 = nn.LayerNorm(d, elementwise_affine=False)
        self.ff1 = nn.Linear(d, h)
        self.ff2 = nn.Linear(h, d)
        self.ln2 = nn.LayerNorm(d, elementwise_affine=False)
        self.Wcq = nn.Linear(d, d, bias=False)
        self.Wck = nn.Linear(d, d, bias=False)
        self.Wcv = nn.Linear(d, d, bias=False)
        self.ln_c = nn.LayerNorm(d, elementwise_affine=False)
        self.fc1 = nn.Linear(d, d)
        self.fc2 = nn.Linear(d, 1)
        self.scale = 1.0 / float(np.sqrt(d))

        # NumPy-like init for the non-Linear parameters is not needed (torch defaults are fine,
        # documented); keep the seed-fixed construction deterministic.
        self.to(self.device)
        self.optimizer = torch.optim.AdamW(self._param_groups(), lr=self.lr,
                                           weight_decay=self.wd)
        self._step = 0

    def _param_groups(self):
        decay, no_decay = [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim >= 2 and name != "pos":
                decay.append(p)
            else:
                no_decay.append(p)
        return [{"params": decay, "weight_decay": self.wd},
                {"params": no_decay, "weight_decay": 0.0}]

    # --------------------------------------------------------------- forward
    def _forward_all(self, seq: torch.Tensor, code_slot: torch.Tensor,
                     date_block: torch.Tensor, n_dates: int):
        """seq (M,L,F), code_slot (M,), date_block (M,) in 0..n_dates-1.

        Returns (out (M,), s_dense (B, n_slots), mask (B, n_slots)).
        """
        M, L, _F = seq.shape
        tok = seq.reshape(M, self.T, self.F_in)
        E = self.embed(tok) + self.pos.unsqueeze(0)              # (M,T,d)
        Q = self.Wq(E)
        K = self.Wk(E)
        V = self.Wv(E)
        logits = torch.matmul(Q, K.transpose(1, 2)) * self.scale  # (M,T,T)
        A = torch.softmax(logits, dim=-1)
        O = torch.matmul(A, V)
        Y1 = self.ln1(E + O)
        G = self.ff2(F.relu(self.ff1(Y1)))
        Y2 = self.ln2(Y1 + G)
        h = Y2[:, -1, :]                                          # (M,d)

        B = int(n_dates)
        n_slots = self.n_slots
        S = B * n_slots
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
        O_c = torch.matmul(A_c, vc) * m2.unsqueeze(-1).to(seq.dtype)
        dense_h2 = dense_h + O_c.reshape(S, self.d)
        dense_hc = self.ln_c(dense_h2) * mask.unsqueeze(-1).to(seq.dtype)
        h2 = dense_hc[idx]                                        # (M,d)
        H1 = F.relu(self.fc1(h2))
        out = self.fc2(H1).squeeze(-1)                            # (M,)

        s_flat = torch.zeros(S, device=seq.device, dtype=seq.dtype)
        s_flat = s_flat.index_copy(0, idx, out)
        s_dense = s_flat.view(B, n_slots)
        return out, s_dense, m2

    def forward(self, seq, code_slot, date_block, n_dates):
        return self._forward_all(seq, code_slot, date_block, n_dates)[0]

    def _loss(self, out, s_dense, mask, code_slot, date_block, n_dates, y):
        if self.loss_mode == "mse":
            loss = F.mse_loss(out, y)
        else:
            S = int(n_dates) * self.n_slots
            y_flat = torch.zeros(S, device=out.device, dtype=out.dtype)
            idx = date_block * self.n_slots + code_slot
            y_flat = y_flat.index_copy(0, idx, y)
            y_dense = y_flat.view(int(n_dates), self.n_slots)
            if self.loss_mode == "listnet":
                loss = listnet_loss(s_dense, y_dense, mask, tau=self.tau, min_names=self.min_names)
            elif self.loss_mode == "quantile5":
                loss = listnet_loss(s_dense, quantile5_target(y_dense, mask), mask, tau=self.tau,
                                    min_names=self.min_names)
            else:  # pairwise
                loss = pairwise_loss(s_dense, y_dense, mask, tau=self.tau)
            if self.mse_weight > 0:
                loss = loss + self.mse_weight * F.mse_loss(out, y)
        return loss

    # ------------------------------------------------------------- inference
    @torch.no_grad()
    def _forward_frame_t(self, X: torch.Tensor, rows, cs, dts, batch_dates: int) -> np.ndarray:
        self.eval()
        rows = np.asarray(rows, dtype=np.int64)
        cs = np.asarray(cs, dtype=np.int64)
        dts = np.asarray(dts)
        out = np.zeros(len(rows), dtype=np.float64)
        if len(rows) == 0:
            return out
        uniq, starts = np.unique(dts, return_index=True)
        starts = list(starts) + [len(dts)]
        offsets = torch.arange(self.L - 1, -1, -1, device=self.device, dtype=torch.long)
        block = max(1, int(batch_dates))
        for i0 in range(0, len(uniq), block):
            j0 = starts[i0]
            j1 = starts[min(len(uniq), i0 + block)]
            r = torch.as_tensor(rows[j0:j1], dtype=torch.long, device=self.device)
            seq = X[r.unsqueeze(1) - offsets.unsqueeze(0)]
            cs_b = torch.as_tensor(cs[j0:j1], dtype=torch.long, device=self.device)
            db_np = _contig_codes(dts[j0:j1])
            nd = int(db_np.max()) + 1 if len(db_np) else 0
            db = torch.as_tensor(db_np, dtype=torch.long, device=self.device)
            o, _sd, _m = self._forward_all(seq, cs_b, db, nd)
            out[j0:j1] = o.detach().to("cpu", dtype=torch.float64).numpy()
        return out

    def predict_frame(self, Xstd, rows, cs, dates, batch_dates: int | None = None) -> np.ndarray:
        X = torch.as_tensor(np.ascontiguousarray(Xstd, dtype=np.float32), device=self.device)
        return self._forward_frame_t(X, rows, cs, dates,
                                     self.batch_dates if batch_dates is None else batch_dates)

    def predict(self, seq, code_slot, date_block, n_dates) -> np.ndarray:
        """Scores for an explicit batch (numpy arrays), like the NumPy reference API."""
        self.eval()
        with torch.no_grad():
            s = torch.as_tensor(np.asarray(seq, dtype=np.float32), device=self.device)
            cs = torch.as_tensor(np.asarray(code_slot, dtype=np.int64), device=self.device)
            db = torch.as_tensor(np.asarray(date_block, dtype=np.int64), device=self.device)
            out, _sd, _m = self._forward_all(s, cs, db, int(n_dates))
        return out.detach().to("cpu", dtype=torch.float64).numpy()

    # ----------------------------------------------------------------- train
    def fit(self, Xstd, row_fit, cs_fit, dates_fit, y_fit,
            Xstd_val, row_val, cs_val, dates_val, y_val) -> dict:
        """Train with AdamW + early stopping on chronological validation MSE (rank target)."""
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

        def val_mse() -> float:
            pv = self._forward_frame_t(X, rows_val, cs_val, dts_val, self.batch_dates)
            return float(np.mean((pv - y_val) ** 2))

        best_mse = float("inf")
        best_state = None
        best_epoch = 0
        bad = 0
        va_logs: list[float] = []
        tr_logs: list[dict] = []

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
            vm = val_mse()
            va_logs.append(vm)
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
            if vm < best_mse - 1e-6:
                best_mse, best_epoch, bad = vm, epoch, 0
                best_state = {k: v.detach().to("cpu").clone() for k, v in self.state_dict().items()}
            else:
                bad += 1
            if self.verbose and (epoch % 5 == 0 or epoch == 1):
                tms = f"{tm:.5f}" if tm is not None else "  -   "
                print(f"    epoch {epoch:3d} train_mse {tms} val_mse {vm:.5f} "
                      f"best {best_mse:.5f} @ {best_epoch}", flush=True)
            if bad >= self.patience:
                break
        fit_wall = time.perf_counter() - t_wall0
        gpu_time = None
        if device.type == "cuda":
            ev1.record()
            torch.cuda.synchronize(device)
            gpu_time = float(ev0.elapsed_time(ev1) / 1000.0)
        if best_state is not None:
            self.load_state_dict(best_state)
        self.eval()
        return {
            "best_epoch": int(best_epoch),
            "best_val_mse": float(best_mse),
            "epochs_run": int(len(va_logs)),
            "final_val_mse": float(va_logs[-1]) if va_logs else None,
            "train_mse_points": tr_logs,
            "val_mse_curve": [float(v) for v in va_logs],
            "gpu_time_s": None if gpu_time is None else round(gpu_time, 3),
            "fit_wall_s": round(float(fit_wall), 3),
            "device": str(device),
        }
