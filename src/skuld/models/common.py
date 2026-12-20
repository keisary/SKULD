"""Shared helpers for SKULD model training and evaluation."""
from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from ..features import FEATURE_COLS
from ..features_cs import CS_FEATURES
from ..panel import HORIZONS, load_panel
from ..splits import Fold

CAT_COLS = ["code", "cls"]
META_COLS = ["ts", "code", "cls", "ix", "open", "high", "low", "close", "volume"]


def target_cols(h: int) -> list[str]:
    return [f"r_h{h}", f"z_h{h}", f"dir_h{h}", f"tb_h{h}", f"M_h{h}", f"m_h{h}"]


def load_tf_panel(tf: str, codes: list[str] | None = None, with_meta: bool = True) -> pd.DataFrame:
    """Load the full panel for one timeframe with every column needed by the models."""
    cols = None
    if not with_meta:
        cols = None
    df = load_panel(tf, codes=codes, columns=cols)
    return df


def design_columns(extra: Iterable[str] = ()) -> list[str]:
    return list(FEATURE_COLS) + list(CS_FEATURES) + list(extra) + CAT_COLS


def make_X(df: pd.DataFrame, extra: Iterable[str] = ()) -> pd.DataFrame:
    """Design matrix: float features (incl. cross-sectional) + categorical code/cls."""
    cols = list(FEATURE_COLS) + list(CS_FEATURES) + list(extra)
    X = df[cols + CAT_COLS].copy()
    for c in cols:
        X[c] = X[c].astype("float32")
    for c in CAT_COLS:
        X[c] = X[c].astype("category")
    return X


def horizon_list(tf: str) -> list[int]:
    return HORIZONS[tf]


def scale_t_from_panel(df: pd.DataFrame, h: int) -> np.ndarray:
    """sigma_t * sqrt(h) recovered from the z label (r_h / z_h) — NaN-safe."""
    r = df[f"r_h{h}"].to_numpy("float64")
    z = df[f"z_h{h}"].to_numpy("float64")
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.where(np.abs(z) > 1e-9, r / z, np.nan)
    return s
