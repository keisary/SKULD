"""SKULD v3 — panel-level feature audit on the built v3 panel.

Reads data/panel_v3/1d/*.parquet, computes for each FEATURES_V3 column:
finite share, zero-variance, and the per-date rank IC vs the h=20 cross-sectional rank
label (z_h20 percentile per date, 2017+).  Writes reports/panel_v3_features.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from skuld.features_v3 import FEATURES_V3, WARMUP_V3  # noqa: E402

PD = ROOT / "data" / "panel_v3" / "1d"


def main() -> int:
    frames = [pd.read_parquet(p) for p in sorted(PD.glob("*.parquet")) if not p.name.startswith("_")]
    df = pd.concat(frames, ignore_index=True)
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    df = df.sort_values(["ts", "code"]).reset_index(drop=True)
    # cross-sectional rank label at h=20
    df["y_rank20"] = df.groupby("ts", observed=True)["z_h20"].rank(pct=True) - 0.5
    ok_ts = df["ts"] >= pd.Timestamp("2017-01-01", tz="UTC")

    out = {}
    for c in FEATURES_V3:
        x = pd.to_numeric(df[c], errors="coerce")
        fin = float(x.notna().mean())
        zero_var = bool(x.nunique(dropna=True) <= 1)
        sub = pd.DataFrame({"ts": df["ts"], "x": x, "y": df["y_rank20"]})[ok_ts & x.notna()]
        g = sub.groupby("ts", observed=True)
        ic = g.apply(lambda d: d["x"].rank().corr(d["y"].rank()) if len(d) >= 10 else np.nan,
                     include_groups=False).mean()
        out[c] = {"finite_share": round(fin, 4), "zero_var": zero_var,
                  "ic_rank_h20": None if pd.isna(ic) else round(float(ic), 5)}
    res = {"n_rows": int(len(df)), "n_codes": int(df["code"].nunique()),
           "warmup_v3": WARMUP_V3, "features": out}
    p = ROOT / "reports" / "panel_v3_features.json"
    p.write_text(json.dumps(res, indent=1), encoding="utf-8")
    ic_sorted = sorted(((k, v["ic_rank_h20"]) for k, v in out.items() if v["ic_rank_h20"] is not None),
                       key=lambda kv: -abs(kv[1]))
    print("top 20 |IC| h20:", [(k, v) for k, v in ic_sorted[:20]])
    print("zero_var:", [k for k, v in out.items() if v["zero_var"]])
    print("min finite share:", min(v["finite_share"] for v in out.values()))
    print("wrote", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
