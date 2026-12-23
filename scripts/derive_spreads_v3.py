"""SKULD v3 pre-test spread table (no look-ahead): Dukascopy bid/ask medians on closes
up to 2016-12-31 (v3 folds start 2017-01-01).

Output: data/spreads_v3.csv  columns: code, cls, n, spread_bps_med, spread_bps_p75,
spread_bps_p90, commission_bps, financing_bps_day, source.
commission_bps = 0 (Exness Standard: spread-only) ; financing_bps_day = 0 placeholder
(to be filled with Exness swap figures at the executable-costs step).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from skuld.data import load_bars  # noqa: E402
from skuld.universe_v3 import UNIVERSE_V3  # noqa: E402

END = pd.Timestamp("2016-12-31", tz="UTC")


def main() -> int:
    rows = []
    for ins in UNIVERSE_V3:
        b = load_bars(ins.code, "1d", "bid")
        a = load_bars(ins.code, "1d", "ask")
        j = b[["close"]].rename(columns={"close": "cb"}).join(
            a[["close"]].rename(columns={"close": "ca"}), how="inner")
        j = j[(j.index.day_of_week <= 4) & (j.index <= END)]
        src = "dukascopy bid/ask pre-2017 (proxy)"
        if len(j) == 0:
            # instrument starts after 2017 (CHI 2017-07, US2000 2018, XPT 2021): use its first
            # 252 available weekday days as the spread proxy.
            j = b[["close"]].rename(columns={"close": "cb"}).join(
                a[["close"]].rename(columns={"close": "ca"}), how="inner")
            j = j[j.index.day_of_week <= 4].head(252)
            src = "dukascopy bid/ask first-252 proxy (post-2017 start)"
        s = (j["ca"] - j["cb"]) / j["cb"] * 1e4
        s = s[s > 0]
        rows.append({
            "code": ins.code, "cls": ins.cls, "n": int(len(s)),
            "spread_bps_med": float(s.median()), "spread_bps_p75": float(s.quantile(.75)),
            "spread_bps_p90": float(s.quantile(.90)),
            "source": src,
        })
        print(f"{ins.code:18s} n={len(s):5d} med={s.median():.2f} p75={s.quantile(.75):.2f} "
              f"p90={s.quantile(.90):.2f}", flush=True)
    df = pd.DataFrame(rows)
    df["commission_bps"] = 0.0
    df["financing_bps_day"] = 0.0
    out = ROOT / "data" / "spreads_v3.csv"
    df.to_csv(out, index=False)
    print("wrote", out, len(df))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
