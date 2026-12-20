"""Audit-check: are 'every 5th date' rebalances disjoint in bar terms per instrument? (phase 2 audit)"""
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, "D:/SKULD/src")
sys.path.insert(0, "D:/SKULD/scripts")

from final_strategy import load_seed, build_scores  # noqa: E402

spreads = pd.read_csv("D:/SKULD/data/spreads.csv")[["code", "spread_bps_med"]]
df = load_seed(0).merge(spreads, on="code", how="left")
d = build_scores(df)
x = d[d["spread_bps_med"] <= 15]
x = x[x["cls"].isin(["fx", "fx_cross", "index", "crypto"])]
x = x[np.isfinite(x["r_h"]) & np.isfinite(x["score_s"])].copy()
dates = np.sort(x["ts"].unique())
print("total dates:", len(dates), " weekend share:", np.mean(pd.Series(dates).dt.dayofweek >= 5))
sel = set(dates[::5])
x = x[x["ts"].isin(sel)].copy()
x = x.sort_values(["code", "ts"])
x["dix"] = x.groupby("code")["ix"].diff()
print("\nper-code bar-step between consecutive rebalance dates:")
print(x.groupby("cls")["dix"].describe()[["count", "mean", "50%", "min", "max"]])

# count how many rebalanced rows have step != h=5 (i.e. periods overlap / under-cover)
for cls, g in x.groupby("cls"):
    s = g["dix"].dropna()
    if len(s):
        print(f"{cls:10s} share dix==5: {(s == 5).mean():.2f}  dix<5: {(s < 5).mean():.2f}  dix>5: {(s > 5).mean():.2f}  median {s.median():.0f}")
