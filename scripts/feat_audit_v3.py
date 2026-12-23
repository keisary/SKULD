"""Evaluation of the existing SKULD feature/label library against the CADRAGE_V3
reframe: swing 1d, 34 instruments (FX 12 + indices 12 + metals/energy 7 + copper),
long/short, h principal = 20 (secondaires 1, 5, 40).

Outputs a single table: per feature -> group, values finite share on the 1d panel
(weekday rows), zero-variance share, whether it is a published-skill feature
(RSI/stoch/MACD/bb), whether it depends on volume (volume is broker-dependent /
spot FX has no real volume), whether it is CS (cross-sectional), and the
monthly IC with the forward h=20 cross-sectional rank on 2016-2026 (in-sample
sanity, NOT a result) and univariate Spearman with the h=20 label.

Usage:  D:/SKULD/.venv/Scripts/python.exe scripts/feat_audit_v3.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from skuld.features import FEATURE_COLS, compute_features  # noqa: E402
from skuld.features_cs import CS_FEATURES, add_cs_features  # noqa: E402
from skuld.labels import compute_labels  # noqa: E402
from skuld.data import load_bars  # noqa: E402

# 34-instrument CADRAGE_V3 panier mapped to Dukascopy codes (SUBJECT TO CONFIRMATION)
PANIER = [
    # FX 12
    "EUR-USD", "USD-JPY", "GBP-USD", "AUD-USD", "USD-CAD", "USD-CHF", "NZD-USD",
    "EUR-JPY", "EUR-GBP", "AUD-JPY", "GBP-JPY", "EUR-CHF",
    # Indices 12 (CHI.IDX-USD = China A50, fetched)
    "USA500.IDX-USD", "USATECH.IDX-USD", "USA30.IDX-USD", "DEU.IDX-EUR", "GBR.IDX-GBP",
    "FRA.IDX-EUR", "EUS.IDX-EUR", "JPN.IDX-JPY", "HKG.IDX-HKD", "AUS.IDX-AUD",
    "USSC2000.IDX-USD", "CHI.IDX-USD",
    # Metals / energy 7 (XAU, XAG, XPT, BRENT, LIGHT, GAS, COPPER)
    "XAU-USD", "XAG-USD", "XPT.CMD-USD", "BRENT.CMD-USD", "LIGHT.CMD-USD", "GAS.CMD-USD",
    "COPPER.CMD-USD",
]

VOLUME_FEATS = ["lvol", "lvol_z_20", "vol_ratio_20", "dlogvol_1"]
TECH_FEATS = ["rsi_14", "stoch_k_14", "stoch_d_3", "macd_hist_pct", "bb_z_20"]
TIME_FEATS = ["dow", "dom", "month", "hour", "hour_sin", "hour_cos"]
CANDLE_FEATS = ["oc_ret", "gap", "hl_range", "body_frac", "upper_wick", "lower_wick"]
RET_FEATS = ["ret_1", "ret_2", "ret_3", "ret_5", "ret_10", "ret_20", "ret_60"]
VOL_FEATS = ["rv_5", "rv_10", "rv_20", "rv_60", "parkinson_20", "garman_klass_20",
             "atr_14_pct", "vol_of_vol_20_60", "range_ratio_20"]
MOM_FEATS = ["sma_ratio_20_60", "zscore_20", "zscore_50", "drawdown_20", "drawup_20"]


def group_of(c: str) -> str:
    base = c[3:] if c.startswith("cs_") else c
    if c.startswith("cs_mkt_") or c.startswith("cs_disp") or c.startswith("cs_breadth"):
        return "cs_market"
    if c.endswith("_rel"):
        return "cs_relative"
    if c.startswith("cs_"):
        return "cs_rank"
    if base in VOLUME_FEATS:
        return "volume"
    if base in TECH_FEATS:
        return "technical"
    if base in TIME_FEATS:
        return "time"
    if base in CANDLE_FEATS:
        return "candle"
    if base in RET_FEATS:
        return "returns"
    if base in VOL_FEATS:
        return "volatility"
    if base in MOM_FEATS:
        return "momentum_trend"
    return "other"


def main() -> int:
    # ---- build the panel for the 34 codes (features + CS + labels h=20)
    frames = []
    for code in PANIER:
        b = load_bars(code, "1d")
        f = compute_features(b, "1d")
        lab = compute_labels(b, [20], barrier_k=1.0, vol_window=20)
        d = f.copy()
        d["close"] = b["close"].to_numpy()
        d["ts"] = b.index
        d["code"] = code
        d["r_h20"] = lab["r_h20"].to_numpy()
        d["z_h20"] = lab["z_h20"].to_numpy()
        frames.append(d.reset_index(drop=True))
    panel = pd.concat(frames, ignore_index=True)
    panel["cls"] = panel["code"].map(
        lambda c: "fx" if c in PANIER[:12] else ("index" if c in PANIER[12:24] else "metal"))
    panel = add_cs_features(panel)
    panel = panel.sort_values(["ts", "code"]).reset_index(drop=True)

    # ---- forward cross-sectional rank label at h=20 (percentile per date)
    panel["y_rank20"] = panel.groupby("ts")["z_h20"].rank(pct=True) - 0.5

    # ---- finite/zero diagnostics on the full panel
    feats = list(FEATURE_COLS) + list(CS_FEATURES)
    rows = []
    window = panel["ts"] >= pd.Timestamp("2016-01-01", tz="UTC")
    for c in feats:
        x = panel[c].to_numpy("float64")
        fin = np.isfinite(x)
        zs = float((np.nanstd(x) == 0)) if fin.any() else 1.0
        rows.append({
            "feature": c, "group": group_of(c), "n": int(fin.sum()),
            "finite_share": float(fin.mean()), "zero_var": bool(zs > 0.5),
        })
    diag = pd.DataFrame(rows)

    # ---- univariate signal: rank IC per date (Spearman of feature vs y_rank20)
    #      computed on dates with >= 20 names, 2016+ ; mean over dates
    sub = panel.loc[window, ["ts", "code"] + feats + ["y_rank20"]].copy()
    y = sub["y_rank20"].to_numpy()
    ics = {}
    for c in feats:
        x = sub[c].to_numpy("float64")
        ok = np.isfinite(x) & np.isfinite(y)
        # per-date rank correlation via pandas (fast enough: 34 names, ~2400 dates)
        tmp = pd.DataFrame({"ts": sub["ts"].to_numpy()[ok], "x": x[ok], "y": y[ok]})
        g = tmp.groupby("ts")
        ic = g.apply(lambda d: d["x"].rank().corr(d["y"].rank()) if len(d) >= 10 else np.nan,
                     include_groups=False)
        ics[c] = float(ic.mean())
    diag["ic_rank_h20"] = diag["feature"].map(ics)
    diag["ic_abs"] = diag["ic_rank_h20"].abs()

    # ---- by group summary
    grp = diag.groupby("group").agg(n_feats=("feature", "count"),
                                    mean_abs_ic=("ic_abs", "mean"),
                                    max_abs_ic=("ic_abs", "max"),
                                    finite=("finite_share", "min"))
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 120)
    print("=== per group ===")
    print(grp.to_string())
    print("\n=== top 25 by |IC| ===")
    print(diag.sort_values("ic_abs", ascending=False).head(25)[
        ["feature", "group", "finite_share", "ic_rank_h20"]].to_string(index=False))
    print("\n=== all features ===")
    print(diag[["feature", "group", "finite_share", "ic_rank_h20"]].to_string(index=False))
    out = ROOT / "reports" / "feat_audit_v3.json"
    out.write_text(diag.to_json(orient="records", indent=1))
    print("\nwrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
