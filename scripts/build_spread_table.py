"""Measure bid/ask spread per instrument from 1d BID & ASK closes (last 3 years) -> data/spreads.csv."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from skuld.data import load_bars  # noqa: E402
from skuld.universe import UNIVERSE  # noqa: E402

rows = []
for ins in UNIVERSE:
    b = load_bars(ins.code, "1d", "bid")
    a = load_bars(ins.code, "1d", "ask")
    j = b[["close"]].rename(columns={"close": "cb"}).join(a[["close"]].rename(columns={"close": "ca"}), how="inner")
    j = j[j.index >= (j.index.max() - pd.Timedelta(days=3 * 365))]
    s_bps = (j["ca"] - j["cb"]) / j["cb"] * 1e4
    rows.append({
        "code": ins.code, "cls": ins.asset_class, "n": int(len(j)),
        "spread_bps_med": float(s_bps.median()), "spread_bps_p75": float(s_bps.quantile(0.75)),
        "spread_bps_p90": float(s_bps.quantile(0.90)),
    })
df = pd.DataFrame(rows)
out = ROOT / "data" / "spreads.csv"
df.to_csv(out, index=False)
print(df.groupby("cls").agg(n=("code", "size"), med=("spread_bps_med", "median")).round(2))
print("wrote", out, len(df), "rows")
