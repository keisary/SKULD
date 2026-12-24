"""Panel MLP / DeepSets + contexte de date (SKULD v3, approche A2 — étape 3.1).

Architecture (DeepSets-like, partagée entre actifs) ::

    h_i   = MLP_enc(x_i)                    encodeur partagé par actif
    p_t   = mean_{i in date t} h_i          pooling mean inter-actifs (contexte appris)
    s_i   = MLP_head([h_i, p_t, c_t])       c_t = contexte de date (moyenne/dispersion marché)

Options (ablation, chaque variante = 1 essai compté) :
  * ``use_pool=False``   : pas de pooling mean (p_t retiré) ;
  * ``use_context=False``: pas de contexte de date (c_t retiré).

Implémentation NumPy pure (torch absent du venv projet, pip interdit) :
  * float32, initialisation He (rng seedé), ReLU, biais, L2 weight decay ;
  * Adam (beta1=0.9, beta2=0.999, eps=1e-8) ;
  * mini-lots = blocs de dates contigus mélangés (le pooling reste exact par date) ;
  * early stopping sur MSE de validation interne chronologique (restaure les meilleurs poids).

Les lignes passées à ``fit``/``predict`` doivent être triées par date (ts croissant) ; les
dates consécutives sont contiguës.  ``build_dates_blocks`` fournit les bornes de dates.
"""
from __future__ import annotations

import numpy as np

__all__ = ["PanelMLP", "build_dates_blocks"]


def build_dates_blocks(date_codes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Row boundaries of contiguous date groups.

    ``date_codes`` : integer code per row, non-decreasing (rows sorted by date).
    Returns (starts, counts) where starts[d] is the first row index of date-group d and
    counts[d] its number of rows.  Dates must be contiguous (no interleaving).
    """
    dc = np.asarray(date_codes)
    if dc.size == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    starts = np.flatnonzero(np.r_[True, dc[1:] != dc[:-1]]).astype(np.int64)
    counts = np.diff(np.r_[starts, dc.size]).astype(np.int64)
    return starts, counts


def _relu(x):
    return np.maximum(x, 0.0, dtype=x.dtype)


def _pool_mean(h, starts, counts):
    """Mean of h over each date group (rows contiguous, sorted by date)."""
    s = np.add.reduceat(h, starts, axis=0)
    p = s / counts[:, None].astype(h.dtype)
    return p, np.repeat(p, counts, axis=0)


class PanelMLP:
    """Shared-encoder MLP with mean-pooling across assets and date context."""

    def __init__(self, n_feat: int, n_ctx: int = 0, hidden=(64, 32), head: int = 32,
                 use_context: bool = True, use_pool: bool = True, use_skip: bool = False,
                 seed: int = 0, lr: float = 2e-3, weight_decay: float = 1e-2,
                 batch_dates: int = 24, max_epochs: int = 120, patience: int = 15,
                 verbose: bool = False):
        self.n_feat = int(n_feat)
        self.n_ctx = int(n_ctx) if use_context else 0
        self.use_context = bool(use_context)
        self.use_pool = bool(use_pool)
        self.use_skip = bool(use_skip)
        self.hidden = tuple(int(h) for h in hidden)
        self.head = int(head)
        self.seed = int(seed)
        self.lr = float(lr)
        self.wd = float(weight_decay)
        self.batch_dates = int(batch_dates)
        self.max_epochs = int(max_epochs)
        self.patience = int(patience)
        self.verbose = bool(verbose)
        self.params: dict[str, np.ndarray] = {}
        self._init_params()

    # ------------------------------------------------------------------ params
    def _init_params(self) -> None:
        rng = np.random.default_rng(self.seed)
        f = self.n_feat
        h1, h2 = self.hidden
        din = h2 + (h2 if self.use_pool else 0) + (self.n_ctx if self.use_context else 0)

        def he(fan_in, fan_out, scale=1.0):
            return (rng.standard_normal((fan_in, fan_out)) * np.sqrt(2.0 / fan_in) * scale).astype(np.float32)

        self.params = {
            "W1": he(f, h1), "b1": np.zeros(h1, dtype=np.float32),
            "W2": he(h1, h2), "b2": np.zeros(h2, dtype=np.float32),
            "W3": he(din, self.head), "b3": np.zeros(self.head, dtype=np.float32),
            "W4": he(self.head, 1, scale=0.5), "b4": np.zeros(1, dtype=np.float32),
        }
        if self.use_skip:
            # chemin linéaire direct features -> score (wide & deep) : empêche l'effondrement
            # des canaux spécifiques actif sous L2 quand le contexte porte tout le signal.
            self.params["Ws"] = np.zeros((f, 1), dtype=np.float32)
        self._adam_m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._adam_v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._step = 0

    # ----------------------------------------------------------------- forward
    def _forward(self, X, C, starts, counts, cache=None):
        p = self.params
        z1 = X @ p["W1"] + p["b1"]
        a1 = _relu(z1)
        z2 = a1 @ p["W2"] + p["b2"]
        h = _relu(z2)
        parts = [h]
        pooled_rows = None
        if self.use_pool:
            pooled, pooled_rows = _pool_mean(h, starts, counts)
            parts.append(pooled_rows)
        if self.use_context:
            parts.append(C)
        Z = np.concatenate(parts, axis=1) if len(parts) > 1 else h
        z3 = Z @ p["W3"] + p["b3"]
        a3 = _relu(z3)
        out = (a3 @ p["W4"] + p["b4"]).ravel()
        if self.use_skip:
            out = out + (X @ p["Ws"]).ravel()
        if cache is not None:
            cache.update(dict(X=X, C=C, starts=starts, counts=counts, z1=z1, a1=a1, z2=z2, h=h,
                              Z=Z, z3=z3, a3=a3, out=out))
        return out

    def _backward(self, dout, cache):
        p = self.params
        g = {}
        h2 = self.hidden[1]
        dout = dout.reshape(-1, 1).astype(np.float32)
        if self.use_skip:
            g["Ws"] = cache["X"].T @ dout
        g["W4"] = cache["a3"].T @ dout
        g["b4"] = dout.sum(axis=0)
        da3 = dout @ p["W4"].T
        dz3 = da3 * (cache["z3"] > 0)
        g["W3"] = cache["Z"].T @ dz3
        g["b3"] = dz3.sum(axis=0)
        dZ = dz3 @ p["W3"].T
        dh = dZ[:, :h2].copy()
        off = h2
        if self.use_pool:
            d_pooled = dZ[:, off:off + h2]
            off += h2
            # adjoint du mean-pooling : chaque ligne reçoit d_pooled[date] / n_t
            dp = np.add.reduceat(d_pooled, cache["starts"], axis=0) / cache["counts"][:, None].astype(np.float32)
            dh += np.repeat(dp, cache["counts"], axis=0)
        # (dC ignoré : le contexte est une entrée, pas un paramètre à prédire)
        dz2 = dh * (cache["z2"] > 0)
        g["W2"] = cache["a1"].T @ dz2
        g["b2"] = dz2.sum(axis=0)
        da1 = dz2 @ p["W2"].T
        dz1 = da1 * (cache["z1"] > 0)
        g["W1"] = cache["X"].T @ dz1
        g["b1"] = dz1.sum(axis=0)
        # L2 sur les matrices uniquement
        for k in ("W1", "W2", "W3", "W4"):
            g[k] = g[k] + self.wd * p[k]
        return g

    def _adam_update(self, grads):
        b1, b2, eps = 0.9, 0.999, 1e-8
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
            self.params[k] -= (self.lr * mhat / (np.sqrt(vhat) + eps)).astype(np.float32)

    # -------------------------------------------------------------------- API
    def predict(self, X, C=None, date_codes=None) -> np.ndarray:
        """Scores (n,) for rows sorted by date.  ``C`` ignored when use_context=False."""
        X = np.asarray(X, dtype=np.float32)
        if C is None:
            C = np.zeros((len(X), 0), dtype=np.float32)
        C = np.asarray(C, dtype=np.float32)
        if self.use_context:
            if C.shape[1] != self.n_ctx:
                raise ValueError(f"context dim {C.shape[1]} != {self.n_ctx}")
        else:
            C = np.zeros((len(X), 0), dtype=np.float32)
        if date_codes is None:
            date_codes = np.zeros(len(X), dtype=np.int64)
        starts, counts = build_dates_blocks(date_codes)
        return self._forward(X, C, starts, counts).astype(np.float64)

    def fit(self, X, C, y, date_codes, X_val, C_val, y_val, date_codes_val) -> dict:
        """Train with Adam + early stopping on validation MSE (restores best weights).

        X, y, date_codes : rows sorted by date, contiguous date groups.
        X_val, C_val, y_val, date_codes_val : chronological internal validation slice.
        C is ignored (passed as None or empty) when ``use_context=False``.
        Returns a history dict (best_epoch, best_val_mse, epochs_run, final_val_mse).
        """
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float64).ravel()
        dc = np.asarray(date_codes)
        C = np.asarray(C, dtype=np.float32) if self.use_context else np.zeros((len(X), 0), dtype=np.float32)
        X_val = np.asarray(X_val, dtype=np.float32)
        y_val = np.asarray(y_val, dtype=np.float64).ravel()
        dc_val = np.asarray(date_codes_val)
        C_val = np.asarray(C_val, dtype=np.float32) if self.use_context else np.zeros((len(X_val), 0), dtype=np.float32)

        starts, counts = build_dates_blocks(dc)
        sv, cv = build_dates_blocks(dc_val)

        # blocs de dates contigus (le pooling reste exact dans chaque bloc)
        n_dates = len(starts)
        blocks = []
        b = max(1, self.batch_dates)
        for i in range(0, n_dates, b):
            j = min(n_dates, i + b)
            blocks.append((int(starts[i]), int(starts[j - 1] + counts[j - 1])))
        rng = np.random.default_rng(self.seed + 7919)

        def val_mse():
            out = self._forward(X_val, C_val, sv, cv)
            return float(np.mean((out - y_val.astype(np.float32)) ** 2))

        def train_mse():
            out = self._forward(X, C, starts, counts)
            return float(np.mean((out - y.astype(np.float32)) ** 2))

        best_mse = float("inf")
        best_params = None
        best_epoch = 0
        bad = 0
        logs = []
        tr_logs = []
        cache: dict = {}
        for epoch in range(1, self.max_epochs + 1):
            order = rng.permutation(len(blocks))
            for bi in order:
                i0, i1 = blocks[bi]
                xb = X[i0:i1]
                yb = y[i0:i1].astype(np.float32)
                cb = C[i0:i1]
                # bornes locales des dates dans le bloc
                dcb = dc[i0:i1]
                sb, cntb = build_dates_blocks(dcb)
                out = self._forward(xb, cb, sb, cntb, cache=cache)
                n = len(xb)
                dout = (2.0 / n) * (out - yb)
                grads = self._backward(dout, cache)
                self._adam_update(grads)
            vm = val_mse()
            logs.append(vm)
            tm = train_mse()
            tr_logs.append(tm)
            if vm < best_mse - 1e-6:
                best_mse, best_epoch, bad = vm, epoch, 0
                best_params = {k: v.copy() for k, v in self.params.items()}
            else:
                bad += 1
            if self.verbose and (epoch % 10 == 0 or epoch == 1):
                print(f"    epoch {epoch:3d} train_mse {tm:.5f} val_mse {vm:.5f} best {best_mse:.5f} @ {best_epoch}", flush=True)
            if bad >= self.patience:
                break
        if best_params is not None:
            self.params = best_params
        return {"best_epoch": int(best_epoch), "best_val_mse": float(best_mse),
                "epochs_run": int(len(logs)), "final_val_mse": float(logs[-1]) if logs else None,
                "final_train_mse": float(tr_logs[-1]) if tr_logs else None}
