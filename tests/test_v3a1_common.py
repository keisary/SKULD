"""Tests for the A1 phase-2 helpers (scripts/v3a1_common.py)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import v3a1_common as C  # noqa: E402
from skuld.features_v3 import FEATURES_V3  # noqa: E402
from skuld.universe_v3 import CODES_V3  # noqa: E402


def _frame(n_dates: int = 4, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2020-01-01", periods=n_dates, freq="B", tz="UTC")
    rows = []
    for t in ts:
        for c in CODES_V3[:5]:
            rows.append({"ts": t, "code": c, "cls": "fx" if c.startswith("EUR") or "USD" in c else "index",
                         "z_h20_cs": float(rng.normal())})
    return pd.DataFrame(rows)


def test_rank_labels_direction_range() -> None:
    df = _frame(3, seed=1)
    lab = C.rank_labels(df["z_h20_cs"].to_numpy(), df["ts"], 5)
    assert lab.min() >= 0 and lab.max() <= 4
    for _ts, g in df.assign(lab=lab).groupby("ts"):
        top = g["z_h20_cs"].idxmax()
        bot = g["z_h20_cs"].idxmin()
        assert g.loc[top, "lab"] == 4 and g.loc[bot, "lab"] == 0
        assert sorted(g["lab"].tolist()) == [0, 1, 2, 3, 4]


def test_group_sizes_sorted_dates() -> None:
    df = _frame(4, seed=2)
    gs = C.group_sizes(df)
    assert gs.tolist() == [5, 5, 5, 5]


def test_inner_split_by_date_disjoint() -> None:
    ts = pd.date_range("2020-01-01", periods=40, freq="B", tz="UTC")
    df = pd.DataFrame({"ts": np.repeat(ts, 3), "v": np.arange(120)})
    fit, val = C.inner_split_by_date(df, 0.15)
    assert fit["ts"].max() < val["ts"].min()
    assert set(fit["ts"]).isdisjoint(set(val["ts"]))
    assert len(val) > 0 and len(fit) + len(val) == len(df)


def test_cls_rank_centred_within_class() -> None:
    import exp_v3_specialists as S

    df = _frame(3, seed=3)
    df["cls"] = ["fx", "fx", "index", "index", "metal"] * 3
    r = S.cls_rank_centred(df["z_h20_cs"], df["ts"], df["cls"])
    d = df.assign(r=r)
    for _k, g in d.groupby(["ts", "cls"]):
        assert g["r"].between(-0.5, 0.5).all()
        # within a (date, class) group the centred rank is non-decreasing in z
        s = g.sort_values("z_h20_cs")
        assert np.all(np.diff(s["r"].to_numpy()) > 0)
    # metal (1 name per date) -> rank pct 1.0 - 0.5
    assert np.allclose(d.loc[d["cls"] == "metal", "r"].to_numpy(), 0.5)


def test_make_X_columns_and_categories() -> None:
    df = _frame(2, seed=4)
    for c in FEATURES_V3:
        df[c] = 0.0
    X = C.make_X(df)
    assert list(X.columns) == list(FEATURES_V3) + ["code", "cls"]
    assert str(X["code"].dtype) == "category"
    assert list(X["code"].cat.categories) == list(CODES_V3)


def test_fold_of_year() -> None:
    assert C.fold_of_year(2017) == "f1" and C.fold_of_year(2020) == "f2"
    assert C.fold_of_year(2026) == "f5" and C.fold_of_year(2015) is None
