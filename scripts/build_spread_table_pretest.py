"""Pre-test spread table (no look-ahead): BID/ASK spread medians computed on 1d closes up to --end.

Writes data/spreads_pre2016.csv with the same columns as data/spreads.csv so the corrected
evaluation harness can filter the universe using information available before the test period
(first test fold starts 2016-01-01).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from skuld.data import load_bars  # noqa: E402
from skuld.universe import UNIVERSE  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--end", default="2015-12-31")
    ap.add_argument("--out", default=str(ROOT / "data" / "spreads_pre2016.csv"))
    args = ap.parse_args()
    end = pd.Timestamp(args.end, tz="UTC")

    rows = []
    for ins in UNIVERSE:
        b = load_bars(ins.code, "1d", "bid")
        a = load_bars(ins.code, "1d", "ask")
        j = b[["close"]].rename(columns={"close": "cb"}).join(
            a[["close"]].rename(columns={"close": "ca"}), how="inner")
        j = j[j.index <= end]
        if len(j) == 0:
            rows.append({"code": ins.code, "cls": ins.asset_class, "n": 0,
                         "spread_bps_med": float("nan"), "spread_bps_p75": float("nan"),
                         "spread_bps_p90": float("nan")})
            continue
        s_bps = (j["ca"] - j["cb"]) / j["cb"] * 1e4
        rows.append({
            "code": ins.code, "cls": ins.asset_class, "n": int(len(j)),
            "spread_bps_med": float(s_bps.median()),
            "spread_bps_p75": float(s_bps.quantile(0.75)),
            "spread_bps_p90": float(s_bps.quantile(0.90)),
        })
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(df.groupby("cls").agg(n=("code", "size"), med=("spread_bps_med", "median")).round(2))
    print("spread<=15:", int((df["spread_bps_med"] <= 15).sum()), "of", len(df), "| n==0:", int((df["n"] == 0).sum()))
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
