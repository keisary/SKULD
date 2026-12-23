"""SKULD v3 feature library — swing 1d, multi-market panel (31 instruments).

Two layers:

* ``compute_features_v3(bars)`` — per-instrument, strictly causal, built on the phase-2
  ``compute_features`` (kept columns = "noyau") + 4 new ones (rolling skew/kurtosis and a
  1-year vol-regime).  Input: validated OHLCV bars already filtered to weekdays (dow <= 4).
* ``add_cs_features_v3(panel)`` — cross-sectional layer computed on the full panel at each
  date: percentile ranks of core features, market aggregates, relatives, class-relative vol,
  60-day rolling beta to the equal-weight basket and 60-day rolling correlation with the
  equal-weight class return.

Everything uses information <= t only (no future).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from skuld.features import compute_features

__all__ = [
    "BASE_V3", "NEW_BASE_V3", "CS_RANK_V3", "CS_RANK_COLS_V3", "CS_MKT_V3", "CS_REL_V3",
    "CS_PANEL_V3", "FEATURES_V3", "WARMUP_V3", "compute_features_v3", "add_cs_features_v3",
]

# ---- noyau (validated by feat_audit_v3: |IC| 0.035-0.046 for the vol block)
BASE_V3: list[str] = [
    "ret_1", "ret_5", "ret_20", "ret_60",
    "rv_5", "rv_10", "rv_20", "rv_60", "parkinson_20", "garman_klass_20", "atr_14_pct",
    "vol_of_vol_20_60",
    "zscore_20", "zscore_50", "drawdown_20", "drawup_20", "sma_ratio_20_60",
    "hl_range", "body_frac", "upper_wick", "lower_wick", "gap",
    "dow", "month",
]

# ---- ajouts (cadrage v3 §3)
NEW_BASE_V3: list[str] = ["skew_10", "skew_20", "kurt_20", "vol_regime"]

# ---- cross-sectional ranks (features whose per-date rank is informative)
CS_RANK_V3: list[str] = [
    "ret_1", "ret_5", "ret_20", "ret_60",
    "rv_5", "rv_10", "rv_20", "rv_60", "parkinson_20", "atr_14_pct", "vol_of_vol_20_60",
    "hl_range", "zscore_20", "drawdown_20", "drawup_20",
]
CS_RANK_COLS_V3: list[str] = [f"cs_{c}" for c in CS_RANK_V3]

CS_MKT_V3: list[str] = ["cs_mkt_ret_1", "cs_mkt_ret_20", "cs_mkt_vol_20", "cs_disp_20",
                        "cs_breadth_20"]
CS_REL_V3: list[str] = ["cs_ret20_rel", "cs_ret60_rel", "cs_vol_rel", "cs_vol_class_rel"]
CS_PANEL_V3: list[str] = ["beta_60", "corr_60_cls"]

FEATURES_V3: list[str] = (BASE_V3 + NEW_BASE_V3 + CS_RANK_COLS_V3 + CS_MKT_V3 + CS_REL_V3
                          + CS_PANEL_V3)

# Warmup: vol_regime needs 252 (min 120) on top of rv_20 (20) => first finite ~ row 140.
WARMUP_V3: int = 160


def compute_features_v3(bars: pd.DataFrame) -> pd.DataFrame:
    """Per-instrument v3 features (noyau + new base ones). Causal, index = bars index."""
    f = compute_features(bars, "1d")[BASE_V3].copy()
    c = bars["close"].astype("float64")
    r1 = np.log(c).diff()
    f["skew_10"] = r1.rolling(10, min_periods=10).skew()
    f["skew_20"] = r1.rolling(20, min_periods=20).skew()
    f["kurt_20"] = r1.rolling(20, min_periods=20).kurt()
    rv20 = pd.Series(f["rv_20"].to_numpy("float64"), index=f.index)
    med = rv20.rolling(252, min_periods=120).median()
    f["vol_regime"] = np.log(rv20 / med.replace(0.0, np.nan))
    return f.replace([np.inf, -np.inf], np.nan)


def add_cs_features_v3(panel: pd.DataFrame) -> pd.DataFrame:
    """Append the cross-sectional layer.  Requires columns: ts, code, cls + BASE_V3."""
    out = panel.copy()
    g = out.groupby("ts", observed=True)

    # percentile ranks per date, centred on the date (exact zero-sum across names)
    for c in CS_RANK_V3:
        r = g[c].rank(pct=True)
        out[f"cs_{c}"] = (r - r.groupby(out["ts"]).transform("mean")).astype("float32")

    mkt_ret1 = g["ret_1"].transform("mean")
    mkt_ret20 = g["ret_20"].transform("mean")
    mkt_vol = g["rv_20"].transform("mean")
    out["cs_mkt_ret_1"] = mkt_ret1.astype("float32")
    out["cs_mkt_ret_20"] = mkt_ret20.astype("float32")
    out["cs_mkt_vol_20"] = mkt_vol.astype("float32")
    out["cs_disp_20"] = g["ret_20"].transform("std").astype("float32")
    out["cs_breadth_20"] = g["ret_20"].transform(lambda s: (s > 0).mean()).astype("float32")

    out["cs_ret20_rel"] = (out["ret_20"] - mkt_ret20).astype("float32")
    out["cs_ret60_rel"] = (out["ret_60"] - g["ret_60"].transform("mean")).astype("float32")
    out["cs_vol_rel"] = (out["rv_20"] / mkt_vol.replace(0, np.nan)).astype("float32")
    cls_med = out.groupby(["ts", "cls"], observed=True)["rv_20"].transform("median")
    out["cs_vol_class_rel"] = np.log(out["rv_20"] / cls_med.replace(0, np.nan)).astype("float32")

    # rolling beta to the basket and rolling correlation to the class (60 days)
    out = out.sort_values(["code", "ts"]).reset_index(drop=True)
    cls_ret = out.groupby(["ts", "cls"], observed=True)["ret_1"].transform("mean")
    beta = np.full(len(out), np.nan)
    corr = np.full(len(out), np.nan)
    for _, idx in out.groupby("code", sort=False).indices.items():
        rs = pd.Series(out["ret_1"].to_numpy("float64")[idx])
        ms = pd.Series(out["cs_mkt_ret_1"].to_numpy("float64")[idx])
        cs_ = pd.Series(cls_ret.to_numpy("float64")[idx])
        b = rs.rolling(60, min_periods=40).cov(ms) / ms.rolling(60, min_periods=40).var()
        beta[idx] = b.to_numpy()
        corr[idx] = rs.rolling(60, min_periods=40).corr(cs_).to_numpy()
    out["beta_60"] = beta.astype("float32")
    out["corr_60_cls"] = corr.astype("float32")
    return out
