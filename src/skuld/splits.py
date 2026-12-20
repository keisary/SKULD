"""Purged walk-forward split utilities for SKULD.

Every fold = (train_end, test_start, test_end). Training rows are purged per instrument so that
no training label (which looks h bars ahead) can reach into the test window:
    keep train rows with  ix <= (first test ix of that instrument) - h - 1
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

import pandas as pd

UTC = timezone.utc


@dataclass(frozen=True)
class Fold:
    name: str
    train_end: str  # inclusive last calendar date of the train window (before purge)
    test_start: str  # inclusive
    test_end: str  # inclusive


# Daily: expanding train, 2-year test blocks from 2016.
FOLDS_1D: list[Fold] = [
    Fold("f1", "2015-12-31", "2016-01-01", "2017-12-31"),
    Fold("f2", "2017-12-31", "2018-01-01", "2019-12-31"),
    Fold("f3", "2019-12-31", "2020-01-01", "2021-12-31"),
    Fold("f4", "2021-12-31", "2022-01-01", "2023-12-31"),
    Fold("f5", "2023-12-31", "2024-01-01", "2026-12-31"),
]

# Hourly: expanding train, 2-year test blocks from 2021.
FOLDS_1H: list[Fold] = [
    Fold("f1", "2020-12-31", "2021-01-01", "2022-12-31"),
    Fold("f2", "2022-12-31", "2023-01-01", "2024-12-31"),
    Fold("f3", "2024-12-31", "2025-01-01", "2026-12-31"),
]

FOLDS = {"1d": FOLDS_1D, "1h": FOLDS_1H}


def _ts(s: str) -> pd.Timestamp:
    return pd.Timestamp(datetime.fromisoformat(s).replace(tzinfo=UTC))


def fold_consistency(folds: list[Fold]) -> bool:
    """True when fold windows are ordered, non-overlapping and train ends before test starts."""
    for a, b in zip(folds, folds[1:]):
        if not (a.test_end < b.test_start and a.train_end < a.test_start):
            return False
    return all(a.train_end < a.test_start and a.test_start <= a.test_end for a in folds)


def purge_train(train: pd.DataFrame, test: pd.DataFrame, h: int, code_col: str = "code", ix_col: str = "ix") -> pd.DataFrame:
    """Drop training rows whose label horizon (h bars) overlaps the test window.

    Requires an integer bar index column `ix` increasing in time within each `code`.
    For each code, first test ix = min ix in test; keep train rows with ix <= first_test_ix - h - 1.
    """
    if len(test) == 0 or len(train) == 0:
        return train.iloc[0:0]
    first_test = test.groupby(code_col, observed=True)[ix_col].min()
    lim = first_test - h - 1
    bounds = train[code_col].map(lim)
    keep = train[ix_col].le(bounds) | bounds.isna()
    return train[keep]


def split_panel(
    panel: pd.DataFrame,
    fold: Fold,
    h: int,
    ts_col: str = "ts",
    code_col: str = "code",
    ix_col: str = "ix",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (train, test) dataframes for one fold, train purged against test overlap."""
    t_end_train = _ts(fold.train_end)
    t0 = _ts(fold.test_start)
    t1 = _ts(fold.test_end) + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)

    ts = panel[ts_col]
    train = panel[ts <= t_end_train]
    test = panel[(ts >= t0) & (ts <= t1)]
    train = purge_train(train, test, h, code_col=code_col, ix_col=ix_col)
    return train, test


def inner_val_split(train: pd.DataFrame, val_frac: float = 0.15, ts_col: str = "ts") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chronological last-fraction split of a training frame (for early stopping only)."""
    if len(train) == 0:
        return train, train
    cutoff = train[ts_col].quantile(1.0 - val_frac)
    fit = train[train[ts_col] < cutoff]
    val = train[train[ts_col] >= cutoff]
    if len(val) == 0 or len(fit) == 0:
        return train, train.iloc[0:0]
    return fit, val
