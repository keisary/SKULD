"""Tests for the SKULD v3 feature library (src/skuld/features_v3.py)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from skuld.features_v3 import (
    BASE_V3, CS_RANK_COLS_V3, FEATURES_V3, NEW_BASE_V3, add_cs_features_v3, compute_features_v3,
)
from skuld.universe_v3 import CODES_V3, UNIVERSE_V3


def _bars(n: int = 400, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-01", periods=n, tz="UTC")
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, n)))
    open_ = close * np.exp(rng.normal(0.0, 0.002, n))
    high = np.maximum(open_, close) * np.exp(rng.uniform(0.0, 0.004, n))
    low = np.minimum(open_, close) * np.exp(-rng.uniform(0.0, 0.004, n))
    vol = rng.uniform(1e3, 1e4, n)
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": vol},
                        index=idx)


def test_universe_v3() -> None:
    assert len(UNIVERSE_V3) == 31
    assert len(set(CODES_V3)) == 31
    cls = pd.Series([i.cls for i in UNIVERSE_V3]).value_counts().to_dict()
    assert cls == {"fx": 12, "index": 12, "metal": 7}


def test_features_v3_columns_and_finite() -> None:
    f = compute_features_v3(_bars())
    assert list(f.columns) == BASE_V3 + NEW_BASE_V3
    arr = f.iloc[160:].to_numpy("float64")
    assert np.isfinite(arr).all()


def test_features_v3_causality() -> None:
    b = _bars()
    f1 = compute_features_v3(b)
    b2 = b.copy()
    b2.iloc[-1, b2.columns.get_loc("close")] *= 1.5
    b2.iloc[-1, b2.columns.get_loc("high")] *= 1.5
    f2 = compute_features_v3(b2)
    a, c = f1.iloc[:-1].to_numpy("float64"), f2.iloc[:-1].to_numpy("float64")
    assert np.allclose(a, c, equal_nan=True)


def test_cs_features_ranks() -> None:
    n, k = 12, 5
    rows = []
    rng = np.random.default_rng(1)
    for t in range(n):
        for code, cls in zip(["A", "B", "C", "D", "E"], ["fx", "fx", "index", "index", "metal"]):
            r = {"ts": pd.Timestamp("2020-01-01", tz="UTC") + pd.Timedelta(days=t), "code": code,
                 "cls": cls}
            for c in BASE_V3:
                r[c] = rng.normal()
            r["rv_20"] = float(rng.uniform(0.005, 0.05))
            rows.append(r)
    panel = pd.DataFrame(rows)
    out = add_cs_features_v3(panel)
    for c in CS_RANK_COLS_V3:
        assert c in out.columns
        assert out[c].between(-0.5, 0.5).all()
        assert np.allclose(out.groupby("ts")[c].sum().to_numpy(), 0.0, atol=1e-6)
    for c in ("cs_mkt_ret_1", "cs_disp_20", "cs_breadth_20", "cs_vol_class_rel", "beta_60",
              "corr_60_cls"):
        assert c in out.columns
    assert "cs_vol_class_rel" in FEATURES_V3
    assert out["cs_vol_class_rel"].notna().all()
