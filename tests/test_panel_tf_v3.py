"""Unit tests for the NumPy PanelTransformer (SKULD v3, approach A2, 3.2) — incl. gradient check."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from skuld.models_v3.panel_tf import PanelTransformer  # noqa: E402


def _toy(seed=0, M=12, L=6, F=4, d=4, hff=6, n_slots=4, n_dates=3):
    rng = np.random.default_rng(seed)
    seq = rng.standard_normal((M, L, F)).astype(np.float32)
    # rows sorted by date, code_slot subset per date
    per_date = M // n_dates
    date_block = np.repeat(np.arange(n_dates), per_date)
    code_slot = np.tile(np.arange(n_slots), n_dates)[:M]
    y = rng.standard_normal(M).astype(np.float64)
    return seq, code_slot, date_block, n_dates, y


def test_forward_shape_and_determinism():
    seq, cs, db, nd, y = _toy()
    a = PanelTransformer(n_feat=4, seq_len=6, d_model=4, d_ff=6, n_slots=4, seed=0)
    b = PanelTransformer(n_feat=4, seq_len=6, d_model=4, d_ff=6, n_slots=4, seed=0)
    pa = a.predict(seq, cs, db, nd)
    pb = b.predict(seq, cs, db, nd)
    assert pa.shape == (len(seq),)
    assert np.allclose(pa, pb)


def test_gradient_check():
    seq, cs, db, nd, y = _toy(seed=1)
    m = PanelTransformer(n_feat=4, seq_len=6, d_model=4, d_ff=6, n_slots=4, seed=0,
                         weight_decay=0.0, dtype=np.float64)
    cache: dict = {}
    out = m._forward(seq.astype(np.float64), cs, db, nd, cache=cache)
    dout = (2.0 / len(out)) * (out - y)
    grads = m._backward(dout, cache)
    eps = 1e-6

    def loss():
        o = m._forward(seq.astype(np.float64), cs, db, nd, cache=None)
        return float(np.mean((o - y) ** 2))

    checks = [("We", (0, 0)), ("be", (0,)), ("P", (0, 0)), ("Wq", (0, 1)), ("Wk", (1, 0)),
              ("Wv", (0, 0)), ("Wf1", (0, 0)), ("Wf2", (0, 1)), ("Wcq", (0, 1)),
              ("Wck", (1, 0)), ("Wcv", (0, 0)), ("Wc1", (0, 1)), ("Wc2", (0, 0))]
    for key, idx in checks:
        w = m.params[key]
        orig = w[idx]
        w[idx] = orig + eps
        lp = loss()
        w[idx] = orig - eps
        lm = loss()
        w[idx] = orig
        num = (lp - lm) / (2 * eps)
        ana = float(grads[key][idx])
        assert abs(num - ana) < 2e-2 * max(1.0, abs(num)), (key, num, ana)


def test_patch_forward_and_grad():
    seq, cs, db, nd, y = _toy(seed=2, M=12, L=6, F=4, d=4, hff=6, n_slots=4, n_dates=3)
    m = PanelTransformer(n_feat=4, seq_len=6, patch=2, d_model=4, d_ff=6, n_slots=4, seed=0,
                         weight_decay=0.0, dtype=np.float64)
    cache: dict = {}
    out = m._forward(seq.astype(np.float64), cs, db, nd, cache=cache)
    assert out.shape == (len(seq),)
    dout = (2.0 / len(out)) * (out - y)
    grads = m._backward(dout, cache)
    eps = 1e-6
    w = m.params["We"]
    orig = w[0, 0]
    w[0, 0] = orig + eps
    lp = float(np.mean((m._forward(seq.astype(np.float64), cs, db, nd) - y) ** 2))
    w[0, 0] = orig - eps
    lm = float(np.mean((m._forward(seq.astype(np.float64), cs, db, nd) - y) ** 2))
    w[0, 0] = orig
    num = (lp - lm) / (2 * eps)
    assert abs(num - float(grads["We"][0, 0])) < 2e-2 * max(1.0, abs(num))


def test_learning_reduces_val_mse():
    rng = np.random.default_rng(2)
    M, L, F = 48, 8, 4
    seq = rng.standard_normal((M, L, F)).astype(np.float32)
    nd = 4
    per = M // nd
    db = np.repeat(np.arange(nd), per)
    cs = np.tile(np.arange(per), nd)
    # signal: last-day feature 0 predicts y (- for some), plus cross-asset mean
    y = (0.5 * seq[:, -1, 0] - 0.3 * seq[:, -1, 1]).astype(np.float64)
    Xstd = SeqWrap(seq, L, F)
    tr = db < 3
    va = db >= 3
    m = PanelTransformer(n_feat=F, seq_len=L, d_model=8, d_ff=12, n_slots=per, seed=0, lr=3e-3,
                         weight_decay=0.0, max_epochs=25, patience=5, batch_dates=3)
    hist = m.fit(Xstd, np.arange(M)[tr], cs[tr], db[tr], y[tr], Xstd, np.arange(M)[va], cs[va], db[va], y[va])
    pv = m.predict(seq[va], cs[va], db[va] - db[va].min(), 1)
    m0 = PanelTransformer(n_feat=F, seq_len=L, d_model=8, d_ff=12, n_slots=per, seed=0)
    p0 = m0.predict(seq[va], cs[va], db[va] - db[va].min(), 1)
    assert np.mean((pv - y[va]) ** 2) < np.mean((p0 - y[va]) ** 2)
    assert hist["best_val_mse"] < np.var(y[va])


class SeqWrap:
    """Minimal Xstd-like container: rows index the sequences directly (identity gather)."""

    def __init__(self, seq, L, F):
        self.seq = seq

    def __getitem__(self, idx):
        # idx shape (m, L); seq[row, :] are already windows -> map window index to row
        return self.seq[idx[:, -1]]
