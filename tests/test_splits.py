"""Tests for purged walk-forward splits."""
from __future__ import annotations

import pandas as pd

from skuld.splits import FOLDS_1D, fold_consistency, inner_val_split, purge_train, split_panel


def _panel():
    rows = []
    for code in ("A", "B"):
        for i in range(30):
            ts = pd.Timestamp("2020-01-01", tz="UTC") + pd.Timedelta(days=i)
            rows.append({"code": code, "ix": i, "ts": ts, "x": i})
    return pd.DataFrame(rows)


def test_purge_train_removes_overlap():
    p = _panel()
    train = p[p["ts"] <= pd.Timestamp("2020-01-20", tz="UTC")]
    test = p[p["ts"] >= pd.Timestamp("2020-01-21", tz="UTC")]
    h = 5
    out = purge_train(train, test, h)
    # first test ix is 20 -> train rows must have ix <= 20 - 5 - 1 = 14
    assert out["ix"].max() == 14
    assert len(out) == 15 * 2


def test_purge_empty_test_returns_empty():
    p = _panel()
    empty = p.iloc[0:0]
    out = purge_train(p, empty, 5)
    assert len(out) == 0


def test_split_panel_dates_and_purge():
    p = _panel()
    fold = FOLDS_1D[0].__class__("fx", "2020-01-10", "2020-01-11", "2020-01-20")
    train, test = split_panel(p, fold, h=3)
    assert train["ts"].max() <= pd.Timestamp("2020-01-10", tz="UTC")
    assert test["ts"].min() >= pd.Timestamp("2020-01-11", tz="UTC")
    # first test ix = 10, so train ix <= 10 - 3 - 1 = 6
    assert train["ix"].max() == 6


def test_inner_val_split_is_chronological():
    p = _panel()
    fit, val = inner_val_split(p, val_frac=0.2)
    assert len(fit) > 0 and len(val) > 0
    assert fit["ts"].max() < val["ts"].min()


def test_fold_consistency():
    # fold windows must be ordered and non-overlapping
    for tf_folds in (FOLDS_1D,):
        for a, b in zip(tf_folds, tf_folds[1:]):
            assert a.test_end < b.test_start
            assert a.train_end < a.test_start
    assert fold_consistency(FOLDS_1D) is True
