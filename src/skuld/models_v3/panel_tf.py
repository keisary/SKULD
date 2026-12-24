"""SKULD v3 — approche A2, étape 3.2 : Transformer temporel + attention cross-actifs (NumPy).

Architecture (par date t, sur les actifs présents) ::

    S_i = 60 derniers jours de features v3 de l'actif i        (L=60, F=54, standardisées train)
    E_i = S_i W_e + b_e + P                                     embed + position apprise
    O_i = softmax(Q_i K_i^T / sqrt(d)) V_i                      self-attention temporelle (1 tête)
    Y_i = LN(E_i + O_i);  Z_i = LN(Y_i + FFN(Y_i))              bloc Transformer (sans dropout)
    h_i = Z_i[dernier jour]                                     résumé temporel de l'actif
    h'_i = LN(h_i + Attn_cross(h)_i)                            attention cross-actifs par date
    score_i = MLP(h'_i)                                         54 features -> d=16 -> score

Implémentation NumPy pure (torch absent du venv projet, pip interdit), backprop manuelle vérifiée
par gradient numérique (tests/test_panel_tf_v3.py), Adam, weight decay, early stopping
chronologique, seeds déterministes.  Régularisation : petit d=16, weight decay, early stop,
pas de dropout (déterminisme strict).
"""
from __future__ import annotations

import numpy as np

__all__ = ["PanelTransformer"]

N_SLOTS = 31  # 31 instruments du panier v3


def _softmax(x, axis=-1):
    m = x.max(axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(axis=axis, keepdims=True)


def _ln(x, eps=1e-5):
    mu = x.mean(axis=-1, keepdims=True)
    xc = x - mu
    var = (xc * xc).mean(axis=-1, keepdims=True)
    sigma = np.sqrt(var + eps)
    y = xc / sigma
    return y, (xc, sigma)


def _ln_backward(dy, cache, eps=1e-5):
    xc, sigma = cache
    y = xc / sigma
    d = dy.shape[-1]
    dx = (dy - dy.mean(axis=-1, keepdims=True)
          - y * (dy * y).mean(axis=-1, keepdims=True)) / sigma
    return dx


class PanelTransformer:
    def __init__(self, n_feat: int, seq_len: int = 60, patch: int = 1, d_model: int = 16, d_ff: int = 32,
                 n_slots: int = N_SLOTS, seed: int = 0, lr: float = 2e-3,
                 weight_decay: float = 1e-3, batch_dates: int = 16, max_epochs: int = 40,
                 patience: int = 10, grad_clip: float = 5.0, dtype=np.float32,
                 verbose: bool = False):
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
        self.dtype = np.dtype(dtype)
        self.verbose = bool(verbose)
        self.params: dict[str, np.ndarray] = {}
        self._init_params()
        self._adam_m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._adam_v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._step = 0

    def _init_params(self):
        rng = np.random.default_rng(self.seed)
        F, L, d, h = self.F_in, self.T, self.d, self.d_ff
        dt = self.dtype

        def rn(*shape, scale=None):
            fan = shape[0] if len(shape) > 1 else shape[0]
            sc = np.sqrt(2.0 / fan) if scale is None else scale
            return (rng.standard_normal(shape) * sc).astype(dt)

        self.params = {
            "We": rn(F, d), "be": np.zeros(d, dtype=dt), "P": rn(L, d, scale=0.1),
            "Wq": rn(d, d), "Wk": rn(d, d), "Wv": rn(d, d),
            "Wf1": rn(d, h), "bf1": np.zeros(h, dtype=dt),
            "Wf2": rn(h, d), "bf2": np.zeros(d, dtype=dt),
            "Wcq": rn(d, d), "Wck": rn(d, d), "Wcv": rn(d, d),
            "Wc1": rn(d, d), "bc1": np.zeros(d, dtype=dt),
            "Wc2": rn(d, 1, scale=0.5), "bc2": np.zeros(1, dtype=dt),
        }

    # --------------------------------------------------------------- forward
    def predict(self, seq, code_slot, date_block, n_dates) -> np.ndarray:
        """Scores for rows of a block (rows sorted by date, date_block 0..n_dates-1)."""
        seq = np.asarray(seq, dtype=self.dtype)
        code_slot = np.asarray(code_slot, dtype=np.int64)
        date_block = np.asarray(date_block, dtype=np.int64)
        out = self._forward(seq, code_slot, date_block, int(n_dates), cache=None)
        return np.asarray(out, dtype=np.float64)

    def _forward(self, seq, code_slot, date_block, n_dates, cache=None):
        p = self.params
        dt = self.dtype
        M, L, F = seq.shape
        T = self.T
        d = self.d

        seq_tok = seq.reshape(M, T, self.F_in)               # patches de `patch` jours
        E = seq_tok @ p["We"] + p["be"] + p["P"]             # (M,T,d)
        Q = E @ p["Wq"]
        K = E @ p["Wk"]
        V = E @ p["Wv"]
        scale = dt.type(1.0 / np.sqrt(d))
        logits_t = (Q @ np.swapaxes(K, 1, 2)) * scale        # (M,T,T)
        A_t = _softmax(logits_t, axis=-1)
        O = A_t @ V
        X1 = E + O
        Y1, ln1 = _ln(X1)
        U = Y1 @ p["Wf1"] + p["bf1"]
        R = np.maximum(U, 0)
        G = R @ p["Wf2"] + p["bf2"]
        X2 = Y1 + G
        Y2, ln2 = _ln(X2)
        h = Y2[:, -1, :]                                     # (M,d)

        B = int(n_dates)
        S = B * self.n_slots
        idx = date_block * self.n_slots + code_slot
        mask = np.zeros(S, dtype=bool)
        mask[idx] = True
        dense_h = np.zeros((S, d), dtype=dt)
        dense_h[idx] = h

        dense_q = dense_h @ p["Wcq"]
        dense_k = dense_h @ p["Wck"]
        dense_v = dense_h @ p["Wcv"]
        qc = dense_q.reshape(B, self.n_slots, d)
        kc = dense_k.reshape(B, self.n_slots, d)
        vc = dense_v.reshape(B, self.n_slots, d)
        logits_c = (qc @ np.swapaxes(kc, 1, 2)) * scale      # (B,S,S)
        m2 = mask.reshape(B, self.n_slots)
        logits_c = np.where(m2[:, None, :], logits_c, dt.type(-1e9))
        A_c = _softmax(logits_c, axis=-1)
        O_c = A_c @ vc
        O_c = O_c * m2[:, :, None].astype(dt)
        O_c_flat = O_c.reshape(S, d)
        dense_h2 = dense_h + O_c_flat
        dense_hc, ln_c = _ln(dense_h2)                       # LN par slot (feature dim)
        dense_hc = np.where(mask[:, None], dense_hc, dt.type(0.0))

        h2 = dense_hc[idx]                                   # (M,d)
        H1 = np.maximum(h2 @ p["Wc1"] + p["bc1"], 0)
        out = (H1 @ p["Wc2"] + p["bc2"]).ravel()             # (M,)

        if cache is not None:
            cache.update(dict(seq=seq_tok, code_slot=code_slot, date_block=date_block, n_dates=B,
                              E=E, Q=Q, K=K, V=V, A_t=A_t, O=O, X1=X1, ln1=ln1, Y1=Y1,
                              U=U, R=R, G=G, X2=X2, ln2=ln2, h=h,
                              idx=idx, mask=mask, dense_h=dense_h, dense_q=dense_q,
                              dense_k=dense_k, dense_v=dense_v, A_c=A_c, m2=m2,
                              dense_h2=dense_h2, ln_c=ln_c, dense_hc=dense_hc,
                              h2=h2, H1=H1, out=out))
        return out

    # -------------------------------------------------------------- backward
    def _backward(self, dout, cache):
        p = self.params
        dt = self.dtype
        d = self.d
        M, T, F = cache["seq"].shape
        B = cache["n_dates"]
        S = B * self.n_slots
        scale = 1.0 / np.sqrt(d)
        g: dict[str, np.ndarray] = {}

        dout = np.asarray(dout, dtype=dt).reshape(M, 1)

        # ---- head
        H1 = cache["H1"]
        g["Wc2"] = H1.T @ dout
        g["bc2"] = dout.sum(axis=0)
        dH1 = (dout @ p["Wc2"].T) * (H1 > 0)
        g["Wc1"] = cache["h2"].T @ dH1
        g["bc1"] = dH1.sum(axis=0)
        dh2 = dH1 @ p["Wc1"].T                              # (M,d)

        # ---- scatter to dense slots
        idx = cache["idx"]
        mask = cache["mask"]
        dhc = np.zeros((S, d), dtype=dt)
        np.add.at(dhc, idx, dh2)
        dhc = np.where(mask[:, None], dhc, dt.type(0.0))

        # ---- cross-asset attention backward
        d_h2_dense = _ln_backward(dhc, cache["ln_c"]) * mask[:, None].astype(dt)
        dense_h = cache["dense_h"]
        d_dense_h = d_h2_dense.copy()                       # residual
        dO_flat = d_h2_dense
        dO = dO_flat.reshape(B, self.n_slots, d)
        A_c = cache["A_c"]
        vc = cache["dense_v"].reshape(B, self.n_slots, d)
        kc = cache["dense_k"].reshape(B, self.n_slots, d)
        qc = cache["dense_q"].reshape(B, self.n_slots, d)
        dA_c = dO @ np.swapaxes(vc, 1, 2)
        dVc = np.swapaxes(A_c, 1, 2) @ dO
        dlogits_c = A_c * (dA_c - (dA_c * A_c).sum(axis=-1, keepdims=True))
        dlogits_c = dlogits_c * scale
        dQc = dlogits_c @ kc
        dKc = np.swapaxes(dlogits_c, 1, 2) @ qc
        dQc_f = dQc.reshape(S, d)
        dKc_f = dKc.reshape(S, d)
        dVc_f = dVc.reshape(S, d)
        d_dense_h += dQc_f @ p["Wcq"].T + dKc_f @ p["Wck"].T + dVc_f @ p["Wcv"].T
        g["Wcq"] = dense_h.T @ dQc_f
        g["Wck"] = dense_h.T @ dKc_f
        g["Wcv"] = dense_h.T @ dVc_f
        d_dense_h = np.where(mask[:, None], d_dense_h, dt.type(0.0))

        # ---- temporal backward
        dh = d_dense_h[idx]                                  # (M,d)
        dY2 = np.zeros((M, T, d), dtype=dt)
        dY2[:, -1, :] = dh
        dX2 = _ln_backward(dY2, cache["ln2"])
        # X2 = Y1 + G
        dY1 = dX2.copy()
        dG = dX2
        Y1 = cache["Y1"]
        R = cache["R"]
        g["Wf2"] = R.reshape(M * T, -1).T @ dG.reshape(M * T, d)
        g["bf2"] = dG.sum(axis=(0, 1))
        dR = dG @ p["Wf2"].T
        dU = dR * (cache["U"] > 0)
        g["Wf1"] = Y1.reshape(M * T, d).T @ dU.reshape(M * T, -1)
        g["bf1"] = dU.sum(axis=(0, 1))
        dY1 = dY1 + dU @ p["Wf1"].T
        # LN1 backward
        dX1 = _ln_backward(dY1, cache["ln1"])
        # X1 = E + O
        dE = dX1.copy()
        dO_t = dX1
        A_t = cache["A_t"]
        V = cache["V"]
        K = cache["K"]
        Q = cache["Q"]
        dA_t = dO_t @ np.swapaxes(V, 1, 2)
        dV_t = np.swapaxes(A_t, 1, 2) @ dO_t
        dlogits_t = A_t * (dA_t - (dA_t * A_t).sum(axis=-1, keepdims=True)) * scale
        dQ_t = dlogits_t @ K
        dK_t = np.swapaxes(dlogits_t, 1, 2) @ Q
        dE = dE + dQ_t @ p["Wq"].T + dK_t @ p["Wk"].T + dV_t @ p["Wv"].T
        g["Wq"] = np.tensordot(cache["E"], dQ_t, axes=([0, 1], [0, 1]))
        g["Wk"] = np.tensordot(cache["E"], dK_t, axes=([0, 1], [0, 1]))
        g["Wv"] = np.tensordot(cache["E"], dV_t, axes=([0, 1], [0, 1]))
        # E = seq @ We + be + P
        g["We"] = np.tensordot(cache["seq"], dE, axes=([0, 1], [0, 1]))
        g["be"] = dE.sum(axis=(0, 1))
        g["P"] = dE.sum(axis=0)

        # L2 sur les matrices uniquement
        for k in ("We", "Wq", "Wk", "Wv", "Wf1", "Wf2", "Wcq", "Wck", "Wcv", "Wc1", "Wc2"):
            g[k] = g[k] + self.wd * p[k]
        return g

    # ---------------------------------------------------------------- train
    def _adam_update(self, grads):
        b1, b2, eps = 0.9, 0.999, 1e-8
        # global grad-norm clip
        if self.grad_clip and self.grad_clip > 0:
            norm = float(np.sqrt(sum(float((gr.astype(np.float64) ** 2).sum()) for gr in grads.values())))
            if norm > self.grad_clip:
                f = self.grad_clip / (norm + 1e-12)
                grads = {k: (gr * f).astype(self.dtype) for k, gr in grads.items()}
        self._step += 1
        t = self._step
        for k, gr in grads.items():
            m = self._adam_m[k]
            v = self._adam_v[k]
            m *= b1
            m += (1.0 - b1) * gr
            v *= b2
            v += (1.0 - b2) * (gr * gr)
            mhat = m / (1.0 - b1 ** t)
            vhat = v / (1.0 - b2 ** t)
            self.params[k] -= (self.lr * mhat / (np.sqrt(vhat) + eps)).astype(self.dtype)

    def _forward_frame(self, Xstd, row_idx, code_slot, dates, y=None):
        """Forward over all rows of a frame in date blocks; returns scores aligned to rows."""
        rows = np.asarray(row_idx, dtype=np.int64)
        cs = np.asarray(code_slot, dtype=np.int64)
        dts = np.asarray(dates)
        out = np.zeros(len(rows), dtype=np.float64)
        # dates are sorted non-decreasing; blocks of date groups
        uniq, starts = np.unique(dts, return_index=True)
        starts = list(starts) + [len(dts)]
        block = max(1, self.batch_dates)
        for i0 in range(0, len(uniq), block):
            j0 = starts[i0]
            j1 = starts[min(len(uniq), i0 + block)]
            r = rows[j0:j1]
            idx = r[:, None] - np.arange(self.L - 1, -1, -1)[None, :]   # (m,L)
            seq = Xstd[idx]
            db = pd_factorize_sorted(dts[j0:j1])
            n_dates = int(db.max()) + 1 if len(db) else 0
            out[j0:j1] = self._forward(seq, cs[j0:j1], db, n_dates, cache=None)
        return out

    def fit(self, Xstd, row_fit, cs_fit, dates_fit, y_fit,
            Xstd_val, row_val, cs_val, dates_val, y_val) -> dict:
        """Train with Adam + early stopping on chronological validation MSE."""
        dt = self.dtype
        rows = np.asarray(row_fit, dtype=np.int64)
        cs = np.asarray(cs_fit, dtype=np.int64)
        dts = np.asarray(dates_fit)
        y = np.asarray(y_fit, dtype=np.float64)

        uniq, starts = np.unique(dts, return_index=True)
        starts = list(starts) + [len(dts)]
        blocks = []
        n_dates = len(uniq)
        b = max(1, self.batch_dates)
        for i in range(0, n_dates, b):
            j = min(n_dates, i + b)
            blocks.append((starts[i], starts[j]))
        rng = np.random.default_rng(self.seed + 7919)

        def val_mse():
            pv = self._forward_frame(Xstd_val, row_val, cs_val, dates_val)
            return float(np.mean((pv - np.asarray(y_val, dtype=np.float64)) ** 2))

        def train_mse():
            pt = self._forward_frame(Xstd, row_fit, cs_fit, dates_fit)
            return float(np.mean((pt - y) ** 2))

        best_mse = float("inf")
        best_params = None
        best_epoch = 0
        bad = 0
        tr_logs, va_logs = [], []
        cache: dict = {}
        for epoch in range(1, self.max_epochs + 1):
            order = rng.permutation(len(blocks))
            for bi in order:
                j0, j1 = blocks[bi]
                r = rows[j0:j1]
                idx = r[:, None] - np.arange(self.L - 1, -1, -1)[None, :]
                seq = Xstd[idx]
                dtsb = dts[j0:j1]
                db = pd_factorize_sorted(dtsb)
                nd = int(db.max()) + 1 if len(db) else 0
                out = self._forward(seq, cs[j0:j1], db, nd, cache=cache)
                m = len(out)
                dout = (2.0 / m) * (out - y[j0:j1])
                grads = self._backward(dout, cache)
                self._adam_update(grads)
            vm = val_mse()
            tm = train_mse() if (epoch == 1 or epoch % 10 == 0) else None
            if tm is not None:
                tr_logs.append(tm)
            va_logs.append(vm)
            if vm < best_mse - 1e-6:
                best_mse, best_epoch, bad = vm, epoch, 0
                best_params = {k: v.copy() for k, v in self.params.items()}
            else:
                bad += 1
            if self.verbose and (epoch % 5 == 0 or epoch == 1):
                tms = f"{tm:.5f}" if tm is not None else "  -   "
                print(f"    epoch {epoch:3d} train_mse {tms} val_mse {vm:.5f} best {best_mse:.5f} @ {best_epoch}", flush=True)
            if bad >= self.patience:
                break
        if best_params is not None:
            self.params = best_params
        return {"best_epoch": int(best_epoch), "best_val_mse": float(best_mse),
                "epochs_run": int(len(tr_logs)), "final_val_mse": float(va_logs[-1]) if va_logs else None,
                "final_train_mse": float(tr_logs[-1]) if tr_logs else None}


def pd_factorize_sorted(values) -> np.ndarray:
    """Integer codes 0..D-1 for a sorted array of dates (or date codes), contiguous."""
    v = np.asarray(values)
    if v.size == 0:
        return np.zeros(0, dtype=np.int64)
    if v.dtype.kind in "iu":
        # already integer date codes: make contiguous 0..D-1 in order of appearance
        _, inv = np.unique(v, return_inverse=True)
        return inv.astype(np.int64)
    uniq, inv = np.unique(v, return_inverse=True)
    return inv.astype(np.int64)
