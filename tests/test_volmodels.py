"""Unit tests for src/skuld/volmodels.py (HAR design, forward variance, GJR helpers)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from skuld.volmodels import (fit_ols, forward_variance, gjr_horizon_sigma, gjr_sigma_path,
                             gjr_sigma_path_full, har_design)


def test_forward_variance_toy():
    close = np.array([100.0, 101.0, 102.0, 103.0, 104.0, 105.0])
    lr = np.diff(np.log(close))
    fwd = forward_variance(close, h=2)
    assert np.isclose(fwd[0], np.mean(lr[:2] ** 2))
    assert np.isclose(fwd[3], np.mean(lr[3:5] ** 2))
    assert np.isnan(fwd[4]) and np.isnan(fwd[5])


def test_har_design_columns_and_values():
    n = 10
    df = pd.DataFrame({
        "ret_1": np.linspace(-0.02, 0.02, n),
        "rv_5": np.full(n, 0.01), "rv_20": np.full(n, 0.015), "rv_60": np.full(n, 0.02),
        "garman_klass_20": np.full(n, 0.02), "parkinson_20": np.full(n, 0.018),
        "atr_14_pct": np.full(n, 0.025),
    })
    D = har_design(df)
    assert list(D.columns) == ["log_rv1", "log_rv5", "log_rv20", "log_rv60",
                               "neg_ret1", "log_gk", "log_park", "log_atr"]
    assert np.all(np.isfinite(D.to_numpy()))
    assert np.isclose(D["log_rv20"].iloc[0], np.log(0.015 + 1e-12), rtol=1e-9)
    assert D["neg_ret1"].iloc[0] < 0 and D["neg_ret1"].iloc[-1] == 0.0


def test_fit_ols_recovers_coefficients():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 3))
    y = 1.5 + X @ np.array([0.7, -1.2, 0.3])
    coef = fit_ols(X, y)
    assert np.allclose(coef, [1.5, 0.7, -1.2, 0.3], atol=1e-8)


def test_gjr_horizon_sigma_properties():
    s1 = np.array([0.01, 0.05])
    h1 = gjr_horizon_sigma(s1, omega=1e-5, alpha=0.05, gamma=0.10, beta=0.85, h=1)
    assert np.allclose(h1, s1)
    h20 = gjr_horizon_sigma(s1, omega=1e-5, alpha=0.05, gamma=0.10, beta=0.85, h=20)
    assert np.all(np.isfinite(h20)) and np.all(h20 > 0)
    # the 20-day aggregated sigma is larger than the one-day sigma for the calm case
    assert h20[0] > s1[0]
    # higher current sigma -> higher 20-day sigma
    assert h20[1] > h20[0]


def test_gjr_sigma_path_synthetic():
    rng = np.random.default_rng(3)
    n = 1500
    z = rng.standard_t(5, size=n) / np.sqrt(5 / 3)
    r = np.empty(n)
    var = 1e-4
    for i in range(n):
        r[i] = np.sqrt(var) * z[i] * 0.01
        e2 = (r[i] * 100) ** 2
        var = 0.01 + 0.04 * e2 * 0.01 + 0.10 * e2 * 0.01 * (r[i] < 0) + 0.85 * var
    sig, nu, om, al, ga, be = gjr_sigma_path(r[:1200], r[1200:])
    assert sig is not None and len(sig) == 300
    assert np.all(np.isfinite(sig)) and (sig > 0).all()
    assert nu is not None and 2.5 <= nu <= 60.0
    assert float(np.std(sig)) > 0.0


def test_gjr_sigma_path_full_train_alignment():
    rng = np.random.default_rng(5)
    n = 600
    r = rng.normal(0.0, 0.01, size=n)
    s_tr, s_te, nu, om, al, ga, be = gjr_sigma_path_full(r[:450], r[450:])
    assert s_tr is not None and s_te is not None
    assert len(s_tr) == 450 and len(s_te) == 150
    assert np.all(np.isfinite(s_tr)) and np.all(np.isfinite(s_te))
    assert np.all(s_tr > 0) and np.all(s_te > 0)
    assert np.isfinite(nu) and np.isfinite(om) and om >= 0
    # wrapper agrees with the full helper
    sig, nu2, om2, al2, ga2, be2 = gjr_sigma_path(r[:450], r[450:])
    assert np.allclose(sig, s_te) and np.isfinite(nu2) and np.isclose(om, om2)
