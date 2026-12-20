"""Build the supervised panel: bars -> features + labels, one partition per (tf, code).

Panel layout: data/panel/{tf}/{code}.parquet with columns
  ts (datetime64[ns, UTC]), code (category), cls (category), ix (int32 — bar index within code),
  open, high, low, close, volume, <features>, <labels for every horizon of the tf>.
Non-crypto daily/hourly bars keep only Monday-Friday (Dukascopy daily bars include tiny
Saturday/Sunday fragments of the 24/5 session; crypto trades 7 days and is left untouched).
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from .data import DATA_DIR, load_bars
from .universe import NAME_OF, UNIVERSE

ROOT = Path(__file__).resolve().parents[2]
PANEL_DIR = ROOT / "data" / "panel"

HORIZONS: dict[str, list[int]] = {
    "1d": [1, 3, 5, 10, 20],
    "1h": [1, 4, 12, 24, 48],
}

CLASS_OF = {i.code: i.asset_class for i in UNIVERSE}


def slice_trading_days(df: pd.DataFrame, asset_class: str) -> pd.DataFrame:
    """Drop weekend fragments for 24/5 instruments (everything except crypto)."""
    if asset_class == "crypto":
        return df
    keep = df.index.dayofweek < 5
    return df[keep]


def build_instrument_panel(code: str, tf: str, asset_class: str | None = None, horizons: list[int] | None = None) -> pd.DataFrame:
    from .features import FEATURE_COLS, compute_features
    from .labels import compute_labels

    cls = asset_class or CLASS_OF[code]
    bars = load_bars(code, tf, "bid")
    bars = slice_trading_days(bars, cls)
    bars = bars[bars["volume"].notna()]

    feats = compute_features(bars, tf)
    assert list(feats.columns) == list(FEATURE_COLS), "feature columns mismatch"
    hs = horizons or HORIZONS[tf]
    labs = compute_labels(bars, hs)

    out = pd.DataFrame(index=bars.index)
    out["ts"] = out.index
    out["code"] = code
    out["cls"] = cls
    out["ix"] = np.arange(len(bars), dtype=np.int32)
    for c in ("open", "high", "low", "close", "volume"):
        out[c] = bars[c].to_numpy(dtype="float64")
    for c in FEATURE_COLS:
        out[c] = feats[c].to_numpy(dtype="float32")
    for c in labs.columns:
        if c.startswith(("r_", "z_", "M_", "m_")):
            out[c] = labs[c].to_numpy(dtype="float32")
        else:
            # nullable Int8 → int8 with -3 as the "undefined" sentinel (filtered before use)
            out[c] = labs[c].to_numpy(dtype="int8", na_value=-3)
    out["code"] = out["code"].astype("category")
    out["cls"] = out["cls"].astype("category")
    return out.reset_index(drop=True)


def panel_path(tf: str, code: str) -> Path:
    return PANEL_DIR / tf / f"{code}.parquet"


def build_one(args: tuple) -> dict:
    code, tf, force = args
    p = panel_path(tf, code)
    if p.exists() and not force:
        return {"code": code, "tf": tf, "status": "cached", "rows": int(pd.read_parquet(p, columns=["ix"]).shape[0])}
    t0 = time.time()
    try:
        panel = build_instrument_panel(code, tf)
    except Exception as e:  # keep the pool alive, report precisely
        return {"code": code, "tf": tf, "status": "failed", "error": f"{type(e).__name__}: {e}"}
    p.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(p, engine="pyarrow", compression="zstd", index=False)
    return {
        "code": code,
        "tf": tf,
        "status": "ok",
        "rows": int(len(panel)),
        "cols": int(panel.shape[1]),
        "first": str(panel["ts"].min()),
        "last": str(panel["ts"].max()),
        "elapsed_s": round(time.time() - t0, 2),
    }


def build_panel(tf: str, codes: list[str] | None = None, workers: int = 4, force: bool = False) -> list[dict]:
    codes = codes or [i.code for i in UNIVERSE]
    jobs = [(c, tf, force) for c in codes]
    results = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(build_one, j): j for j in jobs}
        for fut in as_completed(futs):
            r = fut.result()
            results.append(r)
            print(f"[{r['status']}] {tf} {r['code']} rows={r.get('rows', '-')} {r.get('elapsed_s', '')}", flush=True)
    PANEL_DIR.joinpath(tf).mkdir(parents=True, exist_ok=True)
    (PANEL_DIR / tf / "_manifest.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    return results


def load_panel(tf: str, codes: list[str] | None = None, columns: list[str] | None = None) -> pd.DataFrame:
    """Load per-code partitions into one frame (optionally only some columns/codes)."""
    codes = codes or [i.code for i in UNIVERSE]
    parts = []
    for c in codes:
        p = panel_path(tf, c)
        if p.exists():
            parts.append(pd.read_parquet(p, columns=columns))
    if not parts:
        raise FileNotFoundError(f"no panel partitions for tf={tf} in {PANEL_DIR / tf}")
    df = pd.concat(parts, ignore_index=True)
    return df
