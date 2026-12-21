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


def make_X(df: pd.DataFrame, extra: Iterable[str] = (), drop_code: bool = False) -> pd.DataFrame:
    """Design matrix: float features (incl. cross-sectional) + categorical code/cls.

    ``drop_code=True`` omits the categorical ``code`` column (keeps ``cls``).
    """
    cols = list(FEATURE_COLS) + list(CS_FEATURES) + list(extra)
    cats = [c for c in CAT_COLS if not (drop_code and c == "code")]
    X = df[cols + cats].copy()
    for c in cols:
        X[c] = X[c].astype("float32")
    for c in cats:
        X[c] = X[c].astype("category")
    return X


DRIFT_PRIOR_K = 1000.0
_PRIOR_EPS = 1e-6


def logit(p, eps: float = 1e-12) -> np.ndarray:
    """Log-odds of probabilities ``p``, clipped to [eps, 1 - eps]."""
    arr = np.clip(np.asarray(p, dtype="float64"), eps, 1.0 - eps)
    return np.log(arr / (1.0 - arr))


def sigmoid(x) -> np.ndarray:
    """Logistic function, numerically stable for large negative/positive inputs."""
    arr = np.asarray(x, dtype="float64")
    out = np.empty_like(arr, dtype="float64")
    pos = arr >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-arr[pos]))
    ex = np.exp(arr[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


def drift_prior(codes_train, y_train, codes_test, k: float = DRIFT_PRIOR_K) -> np.ndarray:
    """Smoothed per-instrument drift prior (binary base rate).

    ``pi_code = (n_code * br_code + k * br_glob) / (n_code + k)`` where ``br_code`` is the mean
    of ``y_train`` for the instrument on the purged training rows, ``br_glob`` the global mean
    and ``k`` the shrinkage strength. Instruments missing from ``y_train`` receive ``br_glob``.
    The result is clipped to ``(eps, 1 - eps)`` so that log-odds stay finite.
    """
    y = np.asarray(y_train, dtype="float64").ravel()
    ct = pd.Series(np.asarray(codes_train, dtype="object"))
    if y.size != len(ct):
        raise ValueError("codes_train and y_train must have the same length")
    ok = np.isfinite(y)
    if ok.sum() == 0:
        return np.full(len(codes_test), 0.5, dtype="float64")
    ct = ct[ok].reset_index(drop=True)
    y = y[ok]
    br_glob = float(y.mean())
    grp = pd.DataFrame({"code": ct, "y": y}).groupby("code", observed=True)["y"].agg(["sum", "count"])
    pi = (grp["sum"] + float(k) * br_glob) / (grp["count"] + float(k))
    pi = pi.clip(_PRIOR_EPS, 1.0 - _PRIOR_EPS)
    mapped = pd.Series(np.asarray(codes_test, dtype="object")).map(pi)
    fallback = min(max(br_glob, _PRIOR_EPS), 1.0 - _PRIOR_EPS)
    return mapped.fillna(fallback).to_numpy("float64")


def drift_offset(p, prior, base, w: float = 0.5) -> np.ndarray:
    """Shift a direction probability by ``w`` times the log-odds gap between prior and base.

    ``p_offset = sigmoid(logit(p) + w * (logit(prior) - logit(base)))``. When ``prior == base``
    the offset is the identity on ``p``.
    """
    p_arr = np.asarray(p, dtype="float64")
    pr_arr = np.asarray(prior, dtype="float64")
    b_arr = np.asarray(base, dtype="float64")
    return sigmoid(logit(p_arr) + float(w) * (logit(pr_arr) - logit(b_arr)))


def horizon_list(tf: str) -> list[int]:
    return HORIZONS[tf]


def scale_t_from_panel(df: pd.DataFrame, h: int) -> np.ndarray:
    """sigma_t * sqrt(h) recovered from the z label (r_h / z_h) — NaN-safe."""
    r = df[f"r_h{h}"].to_numpy("float64")
    z = df[f"z_h{h}"].to_numpy("float64")
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.where(np.abs(z) > 1e-9, r / z, np.nan)
    return s
