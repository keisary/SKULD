"""Tests Phase B v4 : causalité (max_abs_diff == 0), as-of strict, labels t+1, splits, breadth, Q0."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from skuld_v4 import breadth as BR  # noqa: E402
from skuld_v4 import features_v4 as F4  # noqa: E402
from skuld_v4 import labels_v4 as L4  # noqa: E402

SUBSET = ["USA500.IDX-USD", "USA30.IDX-USD", "EUR-USD", "GBP-USD", "AUD-USD", "USD-JPY", "USD-CAD",
          "USD-CHF", "XAU-USD", "XAG-USD", "LIGHT.CMD-USD", "BRENT.CMD-USD"]


@pytest.fixture(scope="module")
def panel_small():
    p = F4.load_panel()
    dates = sorted(p["ts"].unique())[-500:]
    q = p[p["code"].isin(SUBSET) & p["ts"].isin(dates)].reset_index(drop=True)
    return q


# --------------------------------------------------------------------------- causalité TS / CS
def test_ts_cs_future_perturbation_zero(panel_small):
    blocks = {c: ("fx" if "-" in c and ".IDX-" not in c and ".CMD-" not in c else "idx") for c in SUBSET}
    ts0 = F4.build_ts(panel_small)
    cs0 = F4.build_cs(ts0, blocks)
    cut = sorted(panel_small["ts"].unique())[300]
    pert = panel_small.copy()
    after = pert["ts"] > cut
    for c in F4.TS_FEATURES:
        pert.loc[after, c] = pert.loc[after, c] * 3.0 + 7.0
    ts1 = F4.build_ts(pert)
    cs1 = F4.build_cs(ts1, blocks)
    # lignes ≤ cut identiques
    a = ts0[ts0["ts"] <= cut].reset_index(drop=True)
    b = ts1[ts1["ts"] <= cut].reset_index(drop=True)
    assert float(np.nanmax(np.abs(a.drop(columns=["ts", "code"]).to_numpy()
                                - b.drop(columns=["ts", "code"]).to_numpy()))) == 0.0
    a = cs0[cs0["ts"] <= cut].reset_index(drop=True)
    b = cs1[cs1["ts"] <= cut].reset_index(drop=True)
    assert float(np.nanmax(np.abs(a.drop(columns=["ts", "code"]).to_numpy()
                                - b.drop(columns=["ts", "code"]).to_numpy()))) == 0.0


def test_ts_standardization_and_clip(panel_small):
    ts = F4.build_ts(panel_small)
    col = "ts_ret_1"
    v = ts[col].dropna()
    assert v.abs().max() <= 4.0 + 1e-9
    assert v.abs().median() < 1.5


# --------------------------------------------------------------------------- contexte as-of
def test_asof_align_strict():
    dates = pd.DatetimeIndex(["2020-01-05", "2020-01-06", "2020-01-07"])
    obs = pd.to_datetime(["2020-01-04", "2020-01-05"])
    avail = pd.to_datetime(["2020-01-05", "2020-01-06"])   # 2e obs dispo le 06
    vals, stal = F4.asof_align(dates, obs, avail, [1.0, 2.0])
    # le 05 : obs du 04 dispo le 05 → available_at == t → INTERDIT (strict) → NaN
    assert np.isnan(vals[0])
    # le 06 : obs du 04 (dispo 05 < 06) → 1.0 ; obs du 05 dispo le 06 == t → exclue
    assert vals[1] == 1.0 and stal[1] == 1.0
    # le 07 : obs du 05 dispo le 06 < 07 → 2.0
    assert vals[2] == 2.0 and stal[2] == 1.0


def test_context_available_at_signal_masque(tmp_path):
    """Décaler la dispo d'une série au-delà de t doit la masquer à t."""
    daily = pd.read_parquet(F4.MACRO_DIR / "macro_daily.parquet")
    avail = pd.read_parquet(F4.MACRO_DIR / "macro_available_at.parquet")
    dates = pd.DatetimeIndex(sorted(daily.index))[-5:]
    # décaler toutes les disponibilités au-delà des dates testées
    av2 = avail.copy()
    for c in av2.columns:
        av2[c] = av2[c] + pd.Timedelta(days=30)
    d1 = tmp_path / "d1"; d1.mkdir()
    daily.to_parquet(d1 / "macro_daily.parquet")
    avail.to_parquet(d1 / "macro_available_at.parquet")
    daily.to_parquet(d1 / "cftc_weekly.parquet") if False else None
    cf = pd.read_parquet(F4.MACRO_DIR / "cftc_weekly.parquet")
    cf.to_parquet(d1 / "cftc_weekly.parquet")
    d2 = tmp_path / "d2"; d2.mkdir()
    daily.to_parquet(d2 / "macro_daily.parquet")
    av2.to_parquet(d2 / "macro_available_at.parquet")
    cf.to_parquet(d2 / "cftc_weekly.parquet")
    ctx1, _ = F4.build_context(dates, macro_dir=d1)
    ctx2, _ = F4.build_context(dates, macro_dir=d2)
    assert ctx1["ctx_vix"].notna().any()
    # décaler la dispo de 30 j -> à t on ne voit plus que des obs ~30 j plus anciennes
    assert (ctx1["ctx_vix"].to_numpy() != ctx2["ctx_vix"].to_numpy()).any()
    # disponibilité absente (NaT) -> la série est totalement masquée (NaN, jamais 0)
    d3 = tmp_path / "d3"; d3.mkdir()
    av3 = avail.copy(); av3[["VIXCLS", "VIXCLS_CBOE"]] = pd.NaT
    daily.to_parquet(d3 / "macro_daily.parquet")
    av3.to_parquet(d3 / "macro_available_at.parquet")
    cf.to_parquet(d3 / "cftc_weekly.parquet")
    ctx3, _ = F4.build_context(dates, macro_dir=d3)
    assert ctx3["ctx_vix"].isna().all()


def test_context_future_perturbation_zero(tmp_path):
    dates = pd.date_range("2020-01-02", periods=60, freq="B")
    daily = pd.read_parquet(F4.MACRO_DIR / "macro_daily.parquet")
    avail = pd.read_parquet(F4.MACRO_DIR / "macro_available_at.parquet")
    cf = pd.read_parquet(F4.MACRO_DIR / "cftc_weekly.parquet")
    d1 = tmp_path / "d1"; d1.mkdir(); d2 = tmp_path / "d2"; d2.mkdir()
    for d, dd, aa, cc in ((d1, daily, avail, cf), (d2, daily, avail, cf)):
        dd.to_parquet(d / "macro_daily.parquet"); aa.to_parquet(d / "macro_available_at.parquet")
        cc.to_parquet(d / "cftc_weekly.parquet")
    cut = dates[35]
    d2daily = daily.copy()
    m = d2daily.index > cut + pd.Timedelta(days=30)
    d2daily.loc[m, "VIXCLS"] = d2daily.loc[m, "VIXCLS"] * 5.0
    d2daily.to_parquet(d2 / "macro_daily.parquet")
    c1, _ = F4.build_context(dates, macro_dir=d1)
    c2, _ = F4.build_context(dates, macro_dir=d2)
    a = c1.loc[c1.index <= cut].to_numpy(float); b = c2.loc[c2.index <= cut].to_numpy(float)
    assert np.nanmax(np.abs(a - b)) == 0.0


def test_calendar_not_ranked():
    dates = pd.date_range("2020-01-01", periods=30, freq="B")
    ctx, meta = F4.build_context(dates)
    assert "ctx_dow_0" in ctx.columns and "ctx_month_sin" in ctx.columns
    assert ctx["ctx_dow_0"].nunique() == 2 and set(np.unique(ctx["ctx_dow_0"])) <= {0.0, 1.0}


# --------------------------------------------------------------------------- labels
def test_rolling_ols_synthetic():
    rng = np.random.default_rng(0)
    x = rng.normal(size=400)
    y = 2.0 + 3.0 * x
    b = L4.rolling_ols(y, x[:, None], window=100, min_obs=50)
    assert np.allclose(b[150:], [2.0, 3.0], atol=1e-6)
    assert np.isnan(b[:99]).all()


def test_labels_entry_t1_and_values(panel_small):
    lab, meta = L4.build_labels_v4(panel_small, horizons=(5, 20))
    assert meta["entry"] == "t+1 (close[t+1])"
    cw = L4.close_wide(panel_small).sort_index()
    code = "EUR-USD"
    s = cw[code].to_numpy()
    i = 300
    h = 5
    expect = (s[i + 1 + h] / s[i + 1] - 1.0) * 1e4
    row = lab[(lab["code"] == code) & (lab["ts"] == cw.index[i])]
    assert abs(float(row["r_raw_bps_5"].iloc[0]) - expect) < 1e-6
    # si l'entrée était t (et non t+1), la valeur serait différente
    alt = (s[i + h] / s[i] - 1.0) * 1e4
    assert abs(expect - alt) > 1e-9


def test_labels_no_lookahead(panel_small):
    lab0, _ = L4.build_labels_v4(panel_small, horizons=(5,))
    cut_idx = 350
    cut = sorted(panel_small["ts"].unique())[cut_idx]
    pert = panel_small.copy()
    after = pert["ts"] > cut
    pert.loc[after, "close"] = pert.loc[after, "close"] * 1.5
    lab1, _ = L4.build_labels_v4(pert, horizons=(5,))
    # pour t tel que t+1+h <= cut (i.e. t <= cut_idx−6), la cible ne change pas
    safe = lab0["ts"] <= sorted(panel_small["ts"].unique())[cut_idx - 6]
    a = lab0.loc[safe].sort_values(["code", "ts"])["r_raw_bps_5"].to_numpy()
    b = lab1.loc[safe].sort_values(["code", "ts"])["r_raw_bps_5"].to_numpy()
    assert np.nanmax(np.abs(a - b)) == 0.0


def test_walk_forward_purge_embargo():
    dates = pd.date_range("2003-01-01", periods=1000, freq="B")
    sp = L4.walk_forward_splits(dates, n_folds=5, purge=60, embargo=312)
    assert len(sp) == 5
    for f in sp:
        assert f["train_end"] <= f["test_start"] - 60 - 1 + 1
        assert f["embargo_end"] - f["embargo_start"] >= 0
        assert f["embargo_start"] == min(999, f["test_end"] + 1)
        assert f["embargo_end"] <= 999


# --------------------------------------------------------------------------- univers
def test_universe_v4_blocks_and_holdout():
    u = json.loads((ROOT / "config" / "universe_v4.json").read_text(encoding="utf-8"))
    inst = u["book_a"]["instruments"]
    assert len(inst) == 31
    bl = {}
    for c, m in inst.items():
        bl.setdefault(m["block"], []).append(c)
    assert sorted(bl["energie"]) == ["BRENT.CMD-USD", "GAS.CMD-USD", "LIGHT.CMD-USD"]
    assert bl["metal_industriel"] == ["COPPER.CMD-USD"]
    assert len(bl["fx_crosses"]) == 6
    b = u["book_b"]
    assert set(b["frozen_holdout_assets"]) <= set(b["symbols"])
    assert b["data_status"] == "NON_MESURE"
    assert {"ZT", "ZF", "ZN", "ZB", "ZC", "ZS", "ZW", "KC", "SB"} <= set(b["symbols"])


# --------------------------------------------------------------------------- breadth
def test_breadth_definition():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(500, 1))
    same = pd.DataFrame(np.repeat(x, 4, axis=1), columns=list("abcd"))
    b = BR.effective_breadth(same)
    assert abs(b["breadth"] - 1.0) < 1e-6           # colonnes identiques → 1
    ind = pd.DataFrame(rng.normal(size=(2000, 8)), columns=list("abcdefgh"))
    b2 = BR.effective_breadth(ind)
    assert b2["breadth"] > 6.0                       # indépendantes → proche de n
    assert b2["ratio_to_n"] > 0.75


# --------------------------------------------------------------------------- Q0 artefacts
def test_artifacts_no_duplicates_and_manifest():
    f = ROOT / "data" / "v4" / "features_v4.parquet"
    l = ROOT / "data" / "v4" / "labels_v4.parquet"
    m = ROOT / "data" / "v4" / "manifest.json"
    if not f.exists():
        pytest.skip("features_v4.parquet pas encore construit")
    feat = pd.read_parquet(f)
    lab = pd.read_parquet(l)
    assert not feat.duplicated(["ts", "code"]).any()
    assert not lab.duplicated(["ts", "code"]).any()
    # flux disjoints (préfixes)
    cols = [c for c in feat.columns if c.startswith(("ts_", "cs_", "csb_", "ctx_"))]
    assert len(cols) == len(set(cols))
    assert not any(c.startswith("cs_cs_") for c in feat.columns)   # zéro rang de rang
    assert all(c.startswith(("ts_", "cs_", "csb_", "ctx_")) for c in cols)
    # manifeste + sha256
    man = json.loads(m.read_text(encoding="utf-8"))
    assert man["schema_version"] == "v4.0.0"
    for name, info in man["artifacts"].items():
        p = ROOT / "data" / "v4" / name
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        assert h == info["sha256"], name
    # cibles 4 horizons présentes
    for h in (5, 10, 20, 60):
        assert f"r_raw_bps_{h}" in lab.columns and f"eps_neut_bps_{h}" in lab.columns and f"log_rv_{h}" in lab.columns


def test_ohlc_coherence_bars():
    bd = ROOT / "data" / "bars" / "1d" / "EUR-USD" / "bid.parquet"
    if not bd.exists():
        pytest.skip("pas de barres")
    b = pd.read_parquet(bd)
    assert (b["high"] >= b[["open", "close"]].max(axis=1)).all()
    assert (b["low"] <= b[["open", "close"]].min(axis=1)).all()
    assert (b["high"] >= b["low"]).all()
    assert (b[["open", "high", "low", "close"]] > 0).all().all()
    assert not b.index.duplicated().any()
