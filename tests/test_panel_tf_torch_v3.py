"""Unit tests for the PyTorch panel Transformer (SKULD v3 phase 3bis) — CPU only, fast."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from skuld.models_v3.panel_tf_torch import (  # noqa: E402
    PanelTransformerTorch, listnet_loss, pairwise_loss, quantile5_target,
)


def _toy(seed=0, M=12, L=6, F=4, d=4, hff=6, n_slots=4, n_dates=3):
    rng = np.random.default_rng(seed)
    seq = rng.standard_normal((M, L, F)).astype(np.float32)
    per_date = M // n_dates
    date_block = np.repeat(np.arange(n_dates), per_date)
    code_slot = np.tile(np.arange(n_slots), n_dates)[:M]
    y = rng.standard_normal(M).astype(np.float64)
    return seq, code_slot, date_block, n_dates, y


def _panel_toy(seed=3, n_dates=12, n_slots=4, L=6, F=4):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n_dates * n_slots, F)).astype(np.float32)
    rows = np.arange(n_dates * n_slots)
    dts = np.repeat(np.arange(n_dates), n_slots)
    cs = np.tile(np.arange(n_slots), n_dates)
    y = np.zeros(len(rows), dtype=np.float64)
    for t in range(L - 1, n_dates):
        r = np.arange(t * n_slots, (t + 1) * n_slots)
        v = 0.5 * X[r, 0] - 0.3 * X[r, 1]
        y[r] = (np.argsort(np.argsort(v)) / (n_slots - 1.0)) - 0.5
    keep = dts >= L - 1
    return X, rows[keep], cs[keep], dts[keep], y[keep]


def test_forward_shape_and_determinism():
    seq, cs, db, nd, _y = _toy()
    torch.manual_seed(0)
    a = PanelTransformerTorch(n_feat=4, seq_len=6, patch=2, d_model=4, d_ff=6, n_slots=4,
                              seed=0, device="cpu")
    b = PanelTransformerTorch(n_feat=4, seq_len=6, patch=2, d_model=4, d_ff=6, n_slots=4,
                              seed=0, device="cpu")
    pa = a.predict(seq, cs, db, nd)
    pb = b.predict(seq, cs, db, nd)
    assert pa.shape == (len(seq),)
    assert np.isfinite(pa).all()
    assert np.allclose(pa, pb)


def test_losses_finite_and_backward():
    B, n = 3, 5
    s = torch.randn(B, n, requires_grad=True)
    y = torch.tensor([[-0.5, -0.25, 0.0, 0.25, 0.5], [0.5, 0.25, 0.0, -0.5, -0.25],
                      [-0.3, 0.2, 0.0, 0.1, 0.4]])
    mask = torch.ones(B, n, dtype=torch.bool)
    mask[1, 4] = False
    for loss in (listnet_loss(s, y, mask, tau=0.1),
                 listnet_loss(s, quantile5_target(y, mask), mask, tau=0.1),
                 pairwise_loss(s, y, mask, tau=0.1)):
        s.grad = None
        assert float(loss) > 0 and torch.isfinite(loss)
        loss.backward()
        assert s.grad is not None and torch.isfinite(s.grad).all()


def test_quantile5_target():
    y = torch.tensor([[-0.5, -0.25, 0.0, 0.25, 0.5]])
    m = torch.ones(1, 5, dtype=torch.bool)
    q = quantile5_target(y, m)
    # buckets: [-0.5,-0.3) -> -0.4 ; [-0.3,-0.1) -> -0.2 ; [-0.1,0.1) -> 0 ; [0.1,0.3) -> 0.2 ; [0.3,0.5] -> 0.4
    assert torch.allclose(q, torch.tensor([[-0.4, -0.2, 0.0, 0.2, 0.4]]), atol=1e-4)


def test_fit_reduces_val_mse_and_is_deterministic():
    X, rows, cs, dts, y = _panel_toy(seed=3, n_dates=30, n_slots=4)
    fit = dts < 23
    val = dts >= 23
    kw = dict(n_feat=4, seq_len=6, patch=2, d_model=8, d_ff=12, n_slots=4, seed=0, lr=5e-3,
              weight_decay=0.0, max_epochs=40, patience=10, batch_dates=8, min_names=3,
              device="cpu")
    m = PanelTransformerTorch(**kw)
    p0 = m.predict_frame(X, rows[val], cs[val], dts[val])
    hist = m.fit(X, rows[fit], cs[fit], dts[fit], y[fit],
                 X, rows[val], cs[val], dts[val], y[val])
    p1 = m.predict_frame(X, rows[val], cs[val], dts[val])
    assert hist["best_val_mse"] < float(np.mean((p0 - y[val]) ** 2))
    assert np.mean((p1 - y[val]) ** 2) <= hist["best_val_mse"] + 1e-5
    m2 = PanelTransformerTorch(**kw)
    m2.fit(X, rows[fit], cs[fit], dts[fit], y[fit],
           X, rows[val], cs[val], dts[val], y[val])
    p2 = m2.predict_frame(X, rows[val], cs[val], dts[val])
    assert np.allclose(p1, p2, atol=1e-6)
    assert hist["gpu_time_s"] is None


def test_mse_loss_mode():
    X, rows, cs, dts, y = _panel_toy()
    m = PanelTransformerTorch(n_feat=4, seq_len=6, patch=2, d_model=8, d_ff=12, n_slots=4,
                              seed=0, loss_mode="mse", max_epochs=2, batch_dates=4, device="cpu")
    h = m.fit(X, rows, cs, dts, y, X, rows, cs, dts, y)
    assert h["epochs_run"] == 2 and np.isfinite(h["best_val_mse"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_forward_matches_cpu():
    seq, cs, db, nd, _y = _toy(seed=5)
    kw = dict(n_feat=4, seq_len=6, patch=2, d_model=4, d_ff=6, n_slots=4, seed=1)
    mc = PanelTransformerTorch(device="cpu", **kw)
    mg = PanelTransformerTorch(device="cuda", **kw)
    mg.load_state_dict(mc.state_dict())
    pc = mc.predict(seq, cs, db, nd)
    pg = mg.predict(seq, cs, db, nd)
    assert np.allclose(pc, pg, atol=1e-4)
