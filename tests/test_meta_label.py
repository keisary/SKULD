"""Tests for scripts/meta_label.py — cost/label logic, purge no-lookahead, CLI smoke."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from skuld.features import FEATURE_COLS
from skuld.splits import Fold, split_panel

ROOT = Path(__file__).resolve().parents[1]


def _load():
    name = "meta_label_script"
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "meta_label.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cost_and_label_construction():
    mod = _load()
    # cost = 0.5 * spread_bps * 1e-4
    assert float(mod.meta_cost(10.0)) == pytest.approx(5e-4)
    assert float(mod.meta_cost(96.6)) == pytest.approx(0.5 * 96.6 * 1e-4)

    cost = float(mod.meta_cost(10.0))
    sign = np.array([1, 1, 1, -1, -1, -1, 1, 0, 1])
    r_h = np.array([cost + 1e-6, cost, cost - 1e-6, -(cost + 1e-6), -cost, -cost + 1e-6, np.nan, 0.01, np.nan])
    spread = np.full(len(sign), 10.0)
    y = mod.meta_labels(sign, r_h, spread)
    # strict inequality: (sign * r_h - cost) > 0
    assert y[0] == 1.0
    assert y[1] == 0.0  # exactly at cost -> 0
    assert y[2] == 0.0
    assert y[3] == 1.0  # short and price falls more than cost
    assert y[4] == 0.0  # exactly at cost -> 0
    assert y[5] == 0.0
    assert np.isnan(y[6])  # missing return
    assert np.isnan(y[7])  # undefined primary sign
    assert np.isnan(y[8])

    # cost scales with spread: 100 bps -> cost 0.005
    y2 = mod.meta_labels(np.array([1, 1]), np.array([0.004, 0.006]), np.array([100.0, 100.0]))
    assert y2[0] == 0.0
    assert y2[1] == 1.0


def test_primary_signals_values_and_causality():
    mod = _load()
    n = 420
    ts = pd.bdate_range("2020-01-01", periods=n, tz="UTC")
    ix = np.arange(n)
    up = pd.DataFrame({"ts": ts, "code": "X", "ix": ix, "close": np.linspace(100.0, 150.0, n)})
    out = mod.compute_primary_signals(up, "1d")
    # SMA200 undefined for first 199 rows, then +1 on a strictly rising series
    assert (out["primary_sign_sma200"].to_numpy()[:199] == 0).all()
    assert (out["primary_sign_sma200"].to_numpy()[199:] == 1).all()
    # TSMOM lookback 252
    assert (out["primary_sign_tsmom"].to_numpy()[:252] == 0).all()
    assert (out["primary_sign_tsmom"].to_numpy()[252:] == 1).all()

    down = up.copy()
    down["close"] = np.linspace(150.0, 100.0, n)
    outd = mod.compute_primary_signals(down, "1d")
    assert (outd["primary_sign_sma200"].to_numpy()[199:] == -1).all()
    assert (outd["primary_sign_tsmom"].to_numpy()[252:] == -1).all()

    # causality: truncating the series must not change earlier signal values
    trunc = mod.compute_primary_signals(up.iloc[:300].copy(), "1d")
    pd.testing.assert_frame_equal(
        trunc[["primary_sign_sma200", "primary_sign_tsmom"]],
        out[["primary_sign_sma200", "primary_sign_tsmom"]].iloc[:300].reset_index(drop=True),
    )


def _two_code_panel(h: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2019-01-01", "2020-12-31", tz="UTC")
    parts = []
    for code, drift in (("A-USD", 0.05), ("B-USD", -0.03)):
        n = len(dates)
        close = 100.0 + drift * np.arange(n) + np.cumsum(rng.normal(0, 0.2, n))
        close = np.maximum(close, 1.0)
        p = pd.DataFrame({
            "ts": dates, "code": code, "cls": "fx", "ix": np.arange(n, dtype="int32"),
            "close": close, f"r_h{h}": rng.normal(0, 0.01, n),
            "spread_bps_med": 1.5,
        })
        parts.append(p)
    panel = pd.concat(parts, ignore_index=True)
    return panel


def test_no_lookahead_purge_train_label_window_cannot_touch_test():
    mod = _load()
    fold = Fold("fx", "2020-06-30", "2020-07-01", "2020-12-31")
    for h in (1, 5):
        base = _two_code_panel(h)
        base["primary_sign_sma200"] = 1
        train, test = split_panel(base, fold, h)
        tr, te = mod.build_meta_split(train, test, h, "sma200")
        first_test_ix = test.groupby("code")["ix"].min()
        last_train_ix = tr.groupby("code")["ix"].max()
        # last train row's h-bar label window ends strictly before the first test bar
        assert (last_train_ix + h < first_test_ix).all()
        # temporal separation in calendar time too
        assert tr["ts"].max() <= pd.Timestamp("2020-06-30", tz="UTC")
        assert te["ts"].min() >= pd.Timestamp("2020-07-01", tz="UTC")
        assert tr["ts"].max() < te["ts"].min()

        # and the actual signal/label computation is causal: recomputing labels on the
        # train slice alone gives the same y (they only use that row's own r_h)
        tr2, _ = mod.build_meta_split(train.copy(), test.copy(), h, "sma200")
        pd.testing.assert_series_equal(tr["y"], tr2["y"])


def _write_synthetic_panel(tmp_path: Path, horizons: list[int], codes=("AAA-USD", "BBB-USD", "CCC-USD")) -> Path:
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2014-01-01", "2017-12-31", tz="UTC")
    n = len(dates)
    panel_dir = tmp_path / "panel" / "1d"
    panel_dir.mkdir(parents=True)
    classes = {"AAA-USD": "fx", "BBB-USD": "fx", "CCC-USD": "metal"}
    for code in codes:
        close = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.005, n)))
        data = {
            "ts": dates,
            "code": code,
            "cls": classes.get(code, "fx"),
            "ix": np.arange(n, dtype="int32"),
            "close": close,
        }
        for c in FEATURE_COLS:
            data[c] = rng.normal(0.0, 1.0, n).astype("float32")
        for h in horizons:
            data[f"r_h{h}"] = rng.normal(0.0, 0.005 * np.sqrt(h), n).astype("float32")
        df = pd.DataFrame(data)
        df["code"] = df["code"].astype("category")
        df["cls"] = df["cls"].astype("category")
        df.to_parquet(panel_dir / f"{code}.parquet", index=False)
    spreads = pd.DataFrame({
        "code": list(codes), "cls": [classes.get(c, "fx") for c in codes],
        "n": 100, "spread_bps_med": [1.0, 2.0, 5.0],
    })
    spreads.to_csv(tmp_path / "spreads.csv", index=False)
    return tmp_path


def test_cli_smoke_tiny_synthetic_frame(tmp_path):
    horizons = [1, 5]
    _write_synthetic_panel(tmp_path, horizons)
    out_dir = tmp_path / "out_meta"
    report = tmp_path / "report.json"
    cmd = [
        sys.executable, str(ROOT / "scripts" / "meta_label.py"),
        "--tf", "1d", "--horizons", *[str(h) for h in horizons], "--folds", "f1",
        "--workers", "1", "--n-jobs", "1", "--n-estimators", "10", "--early-stopping", "5",
        "--thresholds", "0.50", "0.60", "--top-fracs", "0.50",
        "--panel-dir", str(tmp_path / "panel"), "--spreads", str(tmp_path / "spreads.csv"),
        "--out-dir", str(out_dir), "--report", str(report),
    ]
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr[-3000:]

    for h in horizons:
        p = out_dir / "1d" / f"h{h}" / "f1_s0.parquet"
        assert p.exists(), f"missing {p}"
        df = pd.read_parquet(p)
        required = {"rule", "fold", "ts", "code", "cls", "ix", "p_meta", "primary_sign",
                    "r_h", "spread_bps_med"}
        assert required.issubset(df.columns)
        assert set(df["rule"]) == {"sma200", "tsmom"}
        assert (df["fold"] == "f1").all()
        assert df["p_meta"].between(0.0, 1.0).all()
        assert set(df["primary_sign"].unique()) <= {-1, 1}
        # test rows of fold f1 start in 2016
        assert pd.to_datetime(df["ts"], utc=True).min() >= pd.Timestamp("2016-01-01", tz="UTC")
        assert np.isfinite(df["r_h"]).all()
        assert df["spread_bps_med"].notna().all()

    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["tf"] == "1d"
    assert len(payload["fits"]) >= 4  # 2 horizons x 2 rules
    assert all(f["status"] == "ok" for f in payload["fits"])
    assert all(f["n_train"] > 0 and f["n_test"] > 0 for f in payload["fits"])
    assert payload["results"]
    for h in horizons:
        variants = {(r["rule"], r["variant"]) for r in payload["results"] if r["h"] == h}
        assert ("sma200", "primary_raw") in variants
        assert ("sma200", "tau") in variants
        assert ("sma200", "top_frac") in variants
        assert ("always1", "always_long") in variants
        assert all(r["n_periods"] > 0 for r in payload["results"] if r["h"] == h)
