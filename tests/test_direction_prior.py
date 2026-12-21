"""Tests for drift prior pi, logit offset and make_X(drop_code)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from skuld.features import FEATURE_COLS
from skuld.features_cs import CS_FEATURES
from skuld.models.common import (
    DRIFT_PRIOR_K,
    drift_offset,
    drift_prior,
    logit,
    make_X,
    sigmoid,
)


def test_drift_prior_formula_and_default_k():
    assert DRIFT_PRIOR_K == 1000.0
    codes = np.array(["A", "A", "A", "A", "B"])
    y = np.array([1.0, 1.0, 1.0, 0.0, 0.0])
    br_glob = 0.6
    out = drift_prior(codes, y, np.array(["A", "B", "C"]))
    assert out[0] == pytest.approx((3 + 1000 * br_glob) / (4 + 1000))
    assert out[1] == pytest.approx((0 + 1000 * br_glob) / (1 + 1000))
    assert out[2] == pytest.approx(br_glob)
    out_k1 = drift_prior(codes, y, np.array(["A", "B"]), k=1.0)
    assert out_k1[0] == pytest.approx((3 + 1 * br_glob) / (4 + 1))
    assert out_k1[1] == pytest.approx((0 + 1 * br_glob) / (1 + 1))


def test_drift_prior_bounds_and_edge_cases():
    rng = np.random.default_rng(0)
    codes = rng.choice(["A", "B", "C"], size=500)
    y = rng.integers(0, 2, size=500).astype(float)
    br_glob = y.mean()
    out = drift_prior(codes, y, np.array(["A", "B", "C", "ZZ"]), k=50.0)
    assert np.all((out > 0.0) & (out < 1.0))
    assert out[-1] == pytest.approx(br_glob)
    for i, c in enumerate(["A", "B", "C"]):
        br = y[codes == c].mean()
        assert min(br, br_glob) - 1e-12 <= out[i] <= max(br, br_glob) + 1e-12
    out1 = drift_prior(np.array(["A", "A"]), np.array([1.0, 1.0]), np.array(["A"]))
    assert 0.0 < out1[0] < 1.0
    assert drift_prior(np.array(["A"]), np.array([np.nan]), np.array(["A"]))[0] == pytest.approx(0.5)
    with pytest.raises(ValueError):
        drift_prior(np.array(["A"]), np.array([1.0, 0.0]), np.array(["A"]))


def test_drift_offset_identity_when_prior_equals_base():
    p = np.array([0.1, 0.42, 0.5, 0.77, 0.93])
    out = drift_offset(p, prior=0.55, base=0.55, w=0.5)
    assert np.allclose(out, p, atol=1e-12)


def test_drift_offset_formula_and_w():
    p = np.array([0.3, 0.6, 0.8])
    prior, base, w = 0.58, 0.5, 0.5
    expected = sigmoid(logit(p) + w * (logit(prior) - logit(base)))
    assert np.allclose(drift_offset(p, prior, base, w=w), expected)
    assert np.allclose(drift_offset(p, prior, base, w=0.0), p)
    out = drift_offset(p, prior, base, w=w)
    assert np.all(out > p)  # prior > base shifts every log-odds up
    assert np.all(drift_offset(p, base, prior, w=w) < p)
    assert np.all((out > 0.0) & (out < 1.0))
    # w=1 and p=base re-centres the probability on the prior
    assert np.allclose(drift_offset(np.array([base]), prior, base, w=1.0), prior)


def test_make_X_drop_code_keeps_cls_and_features():
    n = 3
    df = pd.DataFrame({c: np.zeros(n, dtype="float32") for c in list(FEATURE_COLS) + list(CS_FEATURES)})
    df["code"] = pd.Series(["A", "B", "C"], dtype="object")
    df["cls"] = pd.Series(["fx", "fx", "index"], dtype="object")
    X = make_X(df)
    assert "code" in X.columns and "cls" in X.columns
    assert str(X["code"].dtype) == "category" and str(X["cls"].dtype) == "category"
    Xr = make_X(df, drop_code=True)
    assert "code" not in Xr.columns and "cls" in Xr.columns
    assert list(Xr.columns) == [c for c in X.columns if c != "code"]
