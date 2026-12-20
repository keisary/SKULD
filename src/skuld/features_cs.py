"""Cross-sectional features for SKULD: per-date ranks across instruments + market aggregates.

All features are contemporaneous across instruments at a given timestamp (no future data).
Applied once to the full panel (all instruments) before splitting.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CS_RANK_COLS: list[str] = [
    "ret_1", "ret_5", "ret_20", "ret_60", "rv_20", "rsi_14",
    "hl_range", "range_ratio_20", "vol_ratio_20", "zscore_20", "drawdown_20", "drawup_20",
]
CS_FEATURES: list[str] = [f"cs_{c}" for c in CS_RANK_COLS] + [
    "cs_mkt_ret_1", "cs_mkt_ret_20", "cs_mkt_vol_20", "cs_disp_20", "cs_breadth_20",
    "cs_ret20_rel", "cs_ret60_rel", "cs_vol_rel",
]


def add_cs_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with cross-sectional features appended (requires ts, code)."""
    out = df.copy()
    g = out.groupby("ts")
    for c in CS_RANK_COLS:
        out[f"cs_{c}"] = g[c].rank(pct=True).astype("float32") - 0.5

    mkt_ret1 = g["ret_1"].transform("mean")
    mkt_ret20 = g["ret_20"].transform("mean")
    mkt_vol = g["rv_20"].transform("mean")
    disp = g["ret_20"].transform("std")
    breadth = g["ret_20"].transform(lambda s: (s > 0).mean())
    out["cs_mkt_ret_1"] = mkt_ret1.astype("float32")
    out["cs_mkt_ret_20"] = mkt_ret20.astype("float32")
    out["cs_mkt_vol_20"] = mkt_vol.astype("float32")
    out["cs_disp_20"] = disp.astype("float32")
    out["cs_breadth_20"] = breadth.astype("float32")
    out["cs_ret20_rel"] = (out["ret_20"] - mkt_ret20).astype("float32")
    out["cs_ret60_rel"] = (out["ret_60"] - g["ret_60"].transform("mean")).astype("float32")
    out["cs_vol_rel"] = (out["rv_20"] / mkt_vol.replace(0, np.nan)).astype("float32")
    return out
