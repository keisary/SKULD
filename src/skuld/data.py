"""Dataset construction for SKULD: Dukascopy downloads, validation, partition manifests.

One partition = (timeframe, instrument, side) -> Parquet + JSON manifest.
Data is never overwritten silently: an existing valid partition is reused unless force=True.
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "bars"

UTC = timezone.utc

# timeframe -> (interval, TimeUnit, default history start)
TFS: dict[str, tuple[int, object, datetime]] = {}


def _tfs():
    from dukascopy_python import TimeUnit

    return {
        "1d": (1, TimeUnit.DAY, datetime(2003, 1, 1, tzinfo=UTC)),
        "4h": (4, TimeUnit.HOUR, datetime(2015, 1, 1, tzinfo=UTC)),
        "1h": (1, TimeUnit.HOUR, datetime(2015, 1, 1, tzinfo=UTC)),
        "15m": (15, TimeUnit.MINUTE, datetime(2019, 1, 1, tzinfo=UTC)),
        "5m": (5, TimeUnit.MINUTE, datetime(2021, 1, 1, tzinfo=UTC)),
    }


TF_NAMES = ("1d", "4h", "1h", "15m", "5m")


def _quiet_logger() -> logging.Logger:
    logger = logging.getLogger("dukascopy")
    logger.setLevel(logging.WARNING)
    return logger


def fetch_raw(code: str, tf: str, side: str, start: datetime, end: datetime) -> pd.DataFrame:
    """Fetch candles through dukascopy_python (API v1 — v2 returns HTTP 403 in this environment)."""
    from dukascopy_python import OfferSide, create_logger, fetch_candles, to_dataframe

    interval, unit, _ = _tfs()[tf]
    offer_side = OfferSide.ASK if side == "ask" else OfferSide.BID
    candles = fetch_candles(
        code, interval, unit, offer_side, start, end, version=1, logger=create_logger(level=logging.ERROR)
    )
    df = to_dataframe(candles)
    return df


def validate_bars(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Validate and clean a raw OHLCV frame indexed by UTC timestamp.

    Returns (clean_df, report). Invalid rows are dropped and counted, never repaired.
    """
    rep: dict = {"rows_raw": int(len(df))}
    if len(df) == 0:
        rep.update(rows=0, dupes=0, invalid=0, examples=[])
        return df.iloc[0:0], rep

    out = df.copy()
    out = out[~out.index.duplicated(keep="last")].sort_index()
    rep["dupes"] = int(rep["rows_raw"] - len(out))

    cols = ["open", "high", "low", "close", "volume"]
    for c in cols:
        if c not in out.columns:
            raise KeyError(f"missing column {c}")
    out = out[cols].astype("float64")

    tol = 1e-12
    bad_hl = out["high"] < out["low"] - tol
    bad_hi = out["high"] < out[["open", "close"]].max(axis=1) - tol
    bad_lo = out["low"] > out[["open", "close"]].min(axis=1) + tol
    bad_pos = (out[["open", "high", "low", "close"]] <= 0).any(axis=1)
    bad_vol = out["volume"] < 0
    nan_rows = out.isna().any(axis=1)
    bad = bad_hl | bad_hi | bad_lo | bad_pos | bad_vol | nan_rows

    examples = []
    for ts, row in out[bad].head(5).iterrows():
        examples.append(f"{ts.isoformat()} o={row['open']} h={row['high']} l={row['low']} c={row['close']}")
    rep["invalid"] = int(bad.sum())
    rep["examples"] = examples
    rep["bad_hl"] = int(bad_hl.sum())
    rep["bad_hilo_vs_oc"] = int((bad_hi | bad_lo).sum())
    rep["bad_pos"] = int(bad_pos.sum())
    rep["bad_vol"] = int(bad_vol.sum())
    rep["nan"] = int(nan_rows.sum())

    clean = out[~bad]
    rep["rows"] = int(len(clean))

    # zero-range bars (flat candles) — signal quality indicator, kept
    flat = (clean["high"] == clean["low"]).sum() if len(clean) else 0
    rep["zero_range"] = int(flat)

    if len(clean):
        rep["first"] = clean.index.min().isoformat()
        rep["last"] = clean.index.max().isoformat()
        span_days = (clean.index.max() - clean.index.min()).total_seconds() / 86400
        rep["span_days"] = round(span_days, 1)
        # calendar coverage estimate on weekdays (holidays expected to be missing)
        wd = pd.bdate_range(clean.index.min().normalize(), clean.index.max().normalize())
        if len(wd):
            rep["missing_weekday_frac"] = round(1.0 - len(clean) / len(wd), 4)
    else:
        rep["first"] = rep["last"] = None
        rep["missing_weekday_frac"] = None
    return clean, rep


def partition_dir(tf: str, code: str) -> Path:
    return DATA_DIR / tf / code


def partition_paths(tf: str, code: str, side: str = "bid") -> tuple[Path, Path]:
    d = partition_dir(tf, code)
    return d / f"{side}.parquet", d / f"{side}.manifest.json"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_partition(
    code: str,
    tf: str,
    side: str = "bid",
    start: datetime | None = None,
    end: datetime | None = None,
    force: bool = False,
    retries: int = 3,
) -> dict:
    """Download + validate + persist one partition. Idempotent unless force=True."""
    _quiet_logger()
    parquet, manifest = partition_paths(tf, code, side)
    if parquet.exists() and manifest.exists() and not force:
        m = json.loads(manifest.read_text(encoding="utf-8"))
        m["status"] = "cached"
        return m

    _, _, default_start = _tfs()[tf]
    start = start or default_start
    end = end or datetime.now(timezone.utc)

    t0 = time.time()
    last_err = None
    raw = None
    for attempt in range(retries):
        try:
            raw = fetch_raw(code, tf, side, start, end)
            break
        except Exception as e:  # network hiccup, rate limit...
            last_err = f"{type(e).__name__}: {e}"
            time.sleep(2 * (attempt + 1))
    if raw is None:
        m = {
            "code": code,
            "tf": tf,
            "side": side,
            "status": "failed",
            "error": last_err,
            "fetched_at": datetime.now(timezone.utc).isoformat(),
            "elapsed_s": round(time.time() - t0, 2),
        }
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(json.dumps(m, indent=1), encoding="utf-8")
        return m

    clean, rep = validate_bars(raw)
    d = partition_dir(tf, code)
    d.mkdir(parents=True, exist_ok=True)
    clean.to_parquet(parquet, engine="pyarrow", compression="zstd")
    m = {
        "code": code,
        "tf": tf,
        "side": side,
        "status": "ok",
        "source": "dukascopy_python==7.0.0 (api v1, freeserv.dukascopy.com)",
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "requested_start": start.isoformat(),
        "requested_end": end.isoformat(),
        "elapsed_s": round(time.time() - t0, 2),
        "sha256": _sha256(parquet),
        "validation": rep,
    }
    manifest.write_text(json.dumps(m, indent=1), encoding="utf-8")
    return m


def load_bars(code: str, tf: str, side: str = "bid") -> pd.DataFrame:
    """Load a validated partition; raises FileNotFoundError when absent."""
    parquet, _ = partition_paths(tf, code, side)
    if not parquet.exists():
        raise FileNotFoundError(parquet)
    df = pd.read_parquet(parquet)
    df.index = pd.to_datetime(df.index, utc=True)
    return df


def _worker(args: tuple) -> dict:
    code, tf, side, start, end, force = args
    try:
        return build_partition(code, tf, side, start, end, force)
    except Exception as e:  # never kill the pool
        return {"code": code, "tf": tf, "side": side, "status": "failed", "error": f"{type(e).__name__}: {e}"}


def download_all(
    codes: list[str],
    tfs: tuple[str, ...] | list[str],
    side: str = "bid",
    workers: int = 5,
    force: bool = False,
    start: datetime | None = None,
    end: datetime | None = None,
) -> list[dict]:
    """Download a list of (code, tf) partitions in parallel processes."""
    jobs = [(c, tf, side, start, end, force) for tf in tfs for c in codes]
    results: list[dict] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_worker, j): j for j in jobs}
        for fut in as_completed(futs):
            r = fut.result()
            results.append(r)
            st = r.get("status")
            rows = (r.get("validation") or {}).get("rows", "-")
            print(f"[{st}] {r.get('tf')} {r.get('code')} side={r.get('side')} rows={rows} "
                  f"({r.get('elapsed_s', '?')}s)", flush=True)
    return results
