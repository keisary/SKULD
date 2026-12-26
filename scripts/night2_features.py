"""NIGHT 2 — Exp B : features étendues pour le Transformer panel.

- 54 features v3, après élagage des doublons exacts / quasi-exacts (audit_vif.json) ;
- 49 features cross-asset D1 (build_cross_asset_features de exp_v3_diag_d1) ;
- exogènes OROCHI (D:/OROCHI/data/exog/raw) à alignement causal strict :
  FRED (VIXCLS, DGS2, DGS10, DTWEXBGS) : date d'observation + 1 jour ouvré ;
  OCDE 10Y mensuel (IRLTLT01*) : 1er du mois + 45 jours ;
  CFTC COT (cot_currencies.parquet) : colonne `available_at` (date de publication).

Expose build_panel_X(panel) -> (panel_augmenté, X, feature_names).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "src"), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import exp_v3_diag_d1 as D1  # noqa: E402
import exp_v3_panel_mlp as E  # noqa: E402
from skuld.features_v3 import FEATURES_V3  # noqa: E402

EXOG_RAW = Path("D:/OROCHI/data/exog/raw")

# élagage des doublons exacts (ret_20 = cs_ret20_rel + cs_mkt_ret_20 ; body_frac+upper+lower=1)
# et des quasi-doublons |r|>0.95 : parkinson_20 ↔ garman_klass_20 (0.997),
# cs_parkinson_20 ↔ cs_atr_14_pct (0.984), cs_rv_60 ↔ cs_atr_14_pct (0.964)
PRUNE = ["ret_20", "body_frac", "upper_wick", "lower_wick", "parkinson_20", "cs_parkinson_20", "cs_rv_60"]
BASE_KEEP = [c for c in FEATURES_V3 if c not in PRUNE]
MKT = ["cs_mkt_ret_1", "cs_mkt_ret_20", "cs_mkt_vol_20", "cs_disp_20", "cs_breadth_20"]

EXOG_COLS = ["x_vix_log", "x_vix_chg5", "x_vix_z", "x_us2y", "x_us10", "x_us_slope",
             "x_us10_chg5", "x_slope_chg5", "x_dxy_log", "x_dxy_chg5", "x_dxy_chg20",
             "x_oecd10y", "x_oecd10y_chg20", "x_cot_usd", "x_cot_usd_chg4",
             "x_cot_global", "x_cot_global_chg4"]


def _fred(fn: str) -> pd.Series:
    d = pd.read_csv(EXOG_RAW / fn)
    d.columns = ["date", "val"]
    d["date"] = pd.to_datetime(d["date"], errors="coerce")
    d["val"] = pd.to_numeric(d["val"], errors="coerce")
    d = d.dropna().drop_duplicates("date", keep="last").set_index("date")["val"].sort_index()
    return d


def _asof(dates: np.ndarray, s: pd.Series, lag: pd.Timedelta) -> np.ndarray:
    """Value of s available at `dates` using release time = obs date + lag (asof backward)."""
    rel = pd.DataFrame({"rel": s.index + lag, "v": s.to_numpy("float64")}).sort_values("rel")
    left = pd.DataFrame({"ts": pd.to_datetime(dates)})
    out = pd.merge_asof(left, rel, left_on="ts", right_on="rel", direction="backward")
    return out["v"].to_numpy("float64")


def build_exog(dates_utc: pd.DatetimeIndex) -> pd.DataFrame:
    """Date-level exog frame indexed by dates_utc (causal alignment)."""
    dts = dates_utc.tz_convert(None)
    out = pd.DataFrame(index=dates_utc)
    d1 = pd.Timedelta(days=1)
    # FRED
    vix = _fred("fred_VIXCLS.csv"); us2 = _fred("fred_DGS2.csv")
    us10 = _fred("fred_DGS10.csv"); dxy = _fred("fred_DTWEXBGS.csv")
    vixv = _asof(dts.to_numpy(), vix, d1)
    out["x_vix_log"] = np.log(np.where(vixv > 0, vixv, np.nan))
    out["x_vix_chg5"] = out["x_vix_log"].diff(5).to_numpy()
    out["x_vix_z"] = ((out["x_vix_log"] - out["x_vix_log"].rolling(252, min_periods=60).mean())
                      / out["x_vix_log"].rolling(252, min_periods=60).std()).to_numpy()
    u2 = _asof(dts.to_numpy(), us2, d1); u10 = _asof(dts.to_numpy(), us10, d1)
    out["x_us2y"] = u2; out["x_us10"] = u10
    out["x_us_slope"] = u10 - u2
    out["x_us10_chg5"] = pd.Series(u10).diff(5).to_numpy()
    out["x_slope_chg5"] = pd.Series(u10 - u2).diff(5).to_numpy()
    dxyv = _asof(dts.to_numpy(), dxy, d1)
    out["x_dxy_log"] = np.log(np.where(dxyv > 0, dxyv, np.nan))
    out["x_dxy_chg5"] = out["x_dxy_log"].diff(5).to_numpy()
    out["x_dxy_chg20"] = out["x_dxy_log"].diff(20).to_numpy()
    # OCDE 10Y mensuel : release = 1er du mois + 45 jours ; moyenne DE/JP/GB/US
    oc = []
    for cc in ("DE", "JP", "GB", "EZ"):
        s = _fred(f"fred_IRLTLT01{cc}M156N.csv")
        oc.append(_asof(dts.to_numpy(), s, pd.Timedelta(days=45)))
    o10 = np.nanmean(np.column_stack(oc), axis=1)
    out["x_oecd10y"] = o10
    out["x_oecd10y_chg20"] = pd.Series(o10).diff(20).to_numpy()
    # COT : available_at (date de publication)
    cot = pd.read_parquet(EXOG_RAW / "cot_currencies.parquet")
    cot["available_at"] = pd.to_datetime(cot["available_at"])
    out["x_cot_usd"] = np.nan; out["x_cot_global"] = np.nan
    s_usd = cot[cot["key"] == "USD_INDEX"].set_index("available_at")["noncomm_net_oi"].astype(float).sort_index()
    usd = _asof(dts.to_numpy(), s_usd, pd.Timedelta(days=0))
    gl = (cot[cot["key"].isin(["AUD", "CAD", "CHF", "EUR", "GBP", "JPY", "NZD"])]
          .groupby("available_at")["noncomm_net_oi"].mean().astype(float).sort_index())
    out["x_cot_usd"] = usd
    out["x_cot_global"] = _asof(dts.to_numpy(), gl, pd.Timedelta(days=0))
    out["x_cot_usd_chg4"] = pd.Series(out["x_cot_usd"]).diff(4).to_numpy()
    out["x_cot_global_chg4"] = pd.Series(out["x_cot_global"]).diff(4).to_numpy()
    return out


def build_panel_X(panel: pd.DataFrame):
    """Augmente le panel (D1 + exog) et construit X = [base 47 (rank/brut) | D1 49 | exog 17]."""
    panel = panel.copy()
    panel_d1, new_cols, _diag = D1.build_cross_asset_features(panel, include_bonds=True)
    dts = pd.DatetimeIndex(sorted(panel["ts"].unique()))
    ex = build_exog(dts)
    ex = ex.reset_index().rename(columns={"index": "ts"})
    panel_d1 = panel_d1.merge(ex, on="ts", how="left")
    missing = [c for c in EXOG_COLS if c not in panel_d1.columns]
    if missing:
        raise KeyError(f"exog cols missing: {missing}")

    n = len(panel_d1)
    parts = []
    # base (rank percentile par date pour les features actif ; brut pour les cs_mkt_*)
    for c in BASE_KEEP:
        if c in MKT:
            v = panel_d1[c].to_numpy("float64")
        else:
            v = (panel_d1[c].groupby(panel_d1["ts"], observed=True).rank(pct=True) - 0.5).to_numpy("float64")
        parts.append(np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0).astype("float32"))
    for c in list(new_cols):
        v = panel_d1[c].to_numpy("float64")
        parts.append(np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0).astype("float32"))
    for c in EXOG_COLS:
        v = panel_d1[c].to_numpy("float64")
        parts.append(np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0).astype("float32"))
    X = np.column_stack(parts).astype("float32")
    names = BASE_KEEP + list(new_cols) + EXOG_COLS
    return panel_d1, X, names

def regime_matrix(panel: pd.DataFrame) -> np.ndarray:
    """(n_rows, 3) regime FiLM matrix aligned with panel rows: [log VIX, US10Y-US2Y, cs_mkt_vol_20]."""
    dates = pd.DatetimeIndex(sorted(panel["ts"].unique()))
    ex = build_exog(dates)
    reg = pd.DataFrame({"ts": dates,
                        "z0": ex["x_vix_log"].to_numpy("float64"),
                        "z1": ex["x_us_slope"].to_numpy("float64")})
    mv = (panel.groupby("ts", observed=True)["cs_mkt_vol_20"].first()
          .reindex(dates).to_numpy("float64"))
    reg["z2"] = mv
    reg = reg.fillna(0.0)
    out = panel[["ts"]].merge(reg, on="ts", how="left")[["z0", "z1", "z2"]].to_numpy("float32")
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype("float32")
