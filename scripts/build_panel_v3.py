"""Build the SKULD v3 daily panel: 31 instruments, weekday filter (dow <= 4),
per-instrument features v3 + labels (h = 1, 5, 20, 40) + cross-sectional layer.

Outputs
-------
data/panel_v3/1d/<CODE>.parquet + _manifest.json
reports/panel_v3_audit.json

Usage: D:/SKULD/.venv/Scripts/python.exe scripts/build_panel_v3.py
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from skuld.data import load_bars  # noqa: E402
from skuld.features_v3 import (  # noqa: E402
    FEATURES_V3, WARMUP_V3, add_cs_features_v3, compute_features_v3,
)
from skuld.labels import compute_labels  # noqa: E402
from skuld.universe_v3 import UNIVERSE_V3  # noqa: E402

HORIZONS = [1, 5, 20, 40]
OUT_DIR = ROOT / "data" / "panel_v3" / "1d"
AUDIT = ROOT / "reports" / "panel_v3_audit.json"


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    audit = {"built_at": datetime.now(timezone.utc).isoformat(),
             "universe": [i.code for i in UNIVERSE_V3], "n_universe": len(UNIVERSE_V3),
             "horizons": HORIZONS, "warmup_v3": WARMUP_V3, "codes": {}}

    for ins in UNIVERSE_V3:
        b = load_bars(ins.code, "1d")
        b = b[b.index.dayofweek <= 4].copy()          # drop Dukascopy Sunday/Saturday bars
        f = compute_features_v3(b)
        lab = compute_labels(b, HORIZONS, barrier_k=1.0, vol_window=20)
        d = pd.DataFrame({"ts": b.index, "code": ins.code, "cls": ins.cls,
                          "close": b["close"].to_numpy("float64")})
        d = pd.concat([d, f.reset_index(drop=True), lab.reset_index(drop=True)], axis=1)
        rows.append(d)

        n = len(b)
        first, last = b.index.min(), b.index.max()
        n_weekdays = int(np.busday_count(first.date(), (last + pd.Timedelta(days=1)).date()))
        feat_fin = float(np.isfinite(f.to_numpy("float64")[WARMUP_V3:]).mean()) if n > WARMUP_V3 else float("nan")
        n_label20 = int(np.isfinite(pd.to_numeric(lab["z_h20"], errors="coerce")).sum())
        audit["codes"][ins.code] = {
            "cls": ins.cls, "n": int(n), "first": str(first)[:10], "last": str(last)[:10],
            "n_weekdays": n_weekdays, "coverage": round(n / max(n_weekdays, 1), 4),
            "dupes": int(d["ts"].duplicated().sum()),
            "dow_max": int(b.index.dayofweek.max()),
            "nan_ohlc": int(b[["open", "high", "low", "close"]].isna().sum().sum()),
            "feat_finite_after_warmup": round(feat_fin, 4),
            "label_z_h20_finite": n_label20,
            "label_share_h20": round(n_label20 / max(n, 1), 4),
        }
        print(f"{ins.code:18s} n={n:5d} {str(first)[:10]} -> {str(last)[:10]} cov={n / max(n_weekdays, 1):.3f} "
              f"feat_fin={feat_fin:.4f} lbl20={n_label20 / max(n, 1):.3f}", flush=True)

    panel = pd.concat(rows, ignore_index=True)
    panel = add_cs_features_v3(panel)
    panel["ts"] = pd.to_datetime(panel["ts"], utc=True)

    # write per-code parquet
    for code, g in panel.groupby("code", sort=True):
        g = g.sort_values("ts").reset_index(drop=True)
        g.to_parquet(OUT_DIR / f"{code}.parquet", engine="pyarrow", compression="zstd")

    # global checks
    dcols = ["ts", "code"]
    audit["global"] = {
        "n_rows": int(len(panel)), "n_codes": int(panel["code"].nunique()),
        "n_features": len(FEATURES_V3),
        "dupe_rows": int(panel.duplicated(dcols).sum()),
        "dow_ge5_rows": int((panel["dow"] >= 5).sum()),
        "missing_codes": [c for c in [i.code for i in UNIVERSE_V3] if c not in set(panel["code"])],
        "feat_cols": list(FEATURES_V3),
        "cs_null_share": {c: round(float(panel[c].isna().mean()), 4) for c in FEATURES_V3
                          if c.startswith("cs_") or c in ("beta_60", "corr_60_cls")},
    }
    (OUT_DIR / "_manifest.json").write_text(json.dumps(
        {"n_codes": len(UNIVERSE_V3), "horizons": HORIZONS, "warmup_v3": WARMUP_V3,
         "n_features": len(FEATURES_V3), "features": FEATURES_V3}, indent=1), encoding="utf-8")
    AUDIT.write_text(json.dumps(audit, indent=1), encoding="utf-8")
    print("\nGLOBAL:", json.dumps(audit["global"], indent=1)[:900])
    print("wrote", OUT_DIR, "and", AUDIT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
