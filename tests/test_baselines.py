"""Unit tests for the GARCH(1,1)-t baseline path (regression: silent constant fallback)."""
from __future__ import annotations

import numpy as np

from skuld.models.baselines import garch_sigma_path, student_t_quantiles


def _synthetic_garch_t(n: int = 3000, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    omega, alpha, beta = 2e-6, 0.08, 0.90
    z = rng.standard_t(5, size=n) / np.sqrt(5 / 3)  # unit variance t(5)
    r = np.empty(n)
    var = omega / (1 - alpha - beta)
    r[0] = np.sqrt(var) * z[0]
    for i in range(1, n):
        var = omega + alpha * r[i - 1] ** 2 + beta * var
        r[i] = np.sqrt(var) * z[i]
    return r


def test_garch_sigma_path_is_not_the_constant_fallback():
    r = _synthetic_garch_t()
    train, test = r[:2500], r[2500:]
    sig, nu = garch_sigma_path(train, test)
    assert len(sig) == len(test)
    assert np.isfinite(sig).all() and (sig > 0).all()
    # the fallback is a constant sigma + nu == 8.0; a real fit gives a varying path
    assert float(np.std(sig)) > 0.0
    assert nu != 8.0


def test_garch_sigma_path_short_train_falls_back():
    sig, nu = garch_sigma_path(np.random.default_rng(1).normal(0, 0.01, 50), np.zeros(10))
    assert np.allclose(sig, sig[0]) and nu == 8.0


def test_student_t_quantiles_shape_and_monotone():
    q = student_t_quantiles(np.ones(4), 5.0, [0.05, 0.25, 0.5, 0.75, 0.95])
    assert q.shape == (4, 5)
    assert (np.diff(q, axis=1) > 0).all()
    assert np.allclose(q[:, 2], 0.0)
