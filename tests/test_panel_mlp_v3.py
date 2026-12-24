"""Unit tests for the NumPy PanelMLP (SKULD v3, approach A2)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from skuld.models_v3.panel_mlp import PanelMLP, build_dates_blocks  # noqa: E402


def _toy(n_dates=30, n_assets=8, f=6, k=4, seed=0):
    rng = np.random.default_rng(seed)
    rows = n_dates * n_assets
    dc = np.repeat(np.arange(n_dates), n_assets)
    X = rng.standard_normal((rows, f)).astype(np.float32)
    C = rng.standard_normal((rows, k)).astype(np.float32)
    # target = linear in x0 minus date-pooled mean of x1 + noise (so context/pool matter)
    y = (0.5 * X[:, 0] - X[:, 1]).astype(np.float64)
    return X, C, y, dc


def test_build_dates_blocks():
    dc = np.array([0, 0, 0, 1, 1, 2])
    s, c = build_dates_blocks(dc)
    assert s.tolist() == [0, 3, 5]
    assert c.tolist() == [3, 2, 1]


def test_forward_shapes_and_determinism():
    X, C, y, dc = _toy()
    m1 = PanelMLP(n_feat=6, n_ctx=4, hidden=(16, 8), head=8, seed=0)
    m2 = PanelMLP(n_feat=6, n_ctx=4, hidden=(16, 8), head=8, seed=0)
    p1 = m1.predict(X, C, dc)
    p2 = m2.predict(X, C, dc)
    assert p1.shape == (len(X),)
    assert np.allclose(p1, p2)
    # different seed -> different init
    m3 = PanelMLP(n_feat=6, n_ctx=4, hidden=(16, 8), head=8, seed=1)
    assert not np.allclose(p1, m3.predict(X, C, dc))


def test_learning_reduces_val_mse():
    X, C, y, dc = _toy(n_dates=60, seed=1)
    nd = 60
    tr = dc < 45
    va = dc >= 45
    m = PanelMLP(n_feat=6, n_ctx=4, hidden=(16, 8), head=8, seed=0, lr=5e-3,
                 max_epochs=40, patience=10, batch_dates=10)
    hist = m.fit(X[tr], C[tr], y[tr], dc[tr], X[va], C[va], y[va], dc[va])
    pred0 = PanelMLP(n_feat=6, n_ctx=4, hidden=(16, 8), head=8, seed=0).predict(X[va], C[va], dc[va])
    pred = m.predict(X[va], C[va], dc[va])
    mse0 = float(np.mean((pred0 - y[va]) ** 2))
    mse1 = float(np.mean((pred - y[va]) ** 2))
    assert mse1 < mse0
    assert hist["best_val_mse"] <= mse0


def test_no_context_and_no_pool_forward():
    X, C, y, dc = _toy()
    m = PanelMLP(n_feat=6, n_ctx=4, hidden=(16, 8), head=8, use_context=False, use_pool=False, seed=0)
    p = m.predict(X, None, dc)
    assert p.shape == (len(X),)
    assert np.isfinite(p).all()


def test_numeric_gradient_small():
    rng = np.random.default_rng(3)
    X = rng.standard_normal((10, 4)).astype(np.float32)
    C = rng.standard_normal((10, 2)).astype(np.float32)
    y = rng.standard_normal(10).astype(np.float64)
    dc = np.repeat(np.arange(5), 2)
    m = PanelMLP(n_feat=4, n_ctx=2, hidden=(6, 4), head=5, seed=0, weight_decay=0.0)
    s, c = build_dates_blocks(dc)
    cache: dict = {}
    out = m._forward(X, C, s, c, cache=cache)
    dout = (2.0 / len(X)) * (out - y.astype(np.float32))
    grads = m._backward(dout, cache)
    eps = 1e-3
    for key, idx in (("W1", (0, 0)), ("W2", (1, 2)), ("W3", (0, 0)), ("W4", (0, 0))):
        w = m.params[key]
        orig = w[idx]
        w[idx] = orig + eps
        l_plus = float(np.mean((m._forward(X, C, s, c) - y.astype(np.float32)) ** 2))
        w[idx] = orig - eps
        l_minus = float(np.mean((m._forward(X, C, s, c) - y.astype(np.float32)) ** 2))
        w[idx] = orig
        num = (l_plus - l_minus) / (2 * eps)
        ana = float(grads[key][idx])
        assert abs(num - ana) < 5e-2 * max(1.0, abs(num)), (key, num, ana)
