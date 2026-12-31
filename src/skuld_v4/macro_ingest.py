"""Ingestion macro point-in-time (FRED, Cboe VIX, CFTC) — SKULD v4 Phase B.

Chaque série porte `available_at_utc` (date où la valeur devient publiable) ; règle absolue :
`available_at_utc < t` pour être utilisée à la date t. Aucune valeur révisée rétroactivement.
  - FRED daily (H.15, VIX...) : observation du jour J → disponible J+1 00:00 UTC (conservateur).
  - FRED monthly (IR3TIB01*) : voir funding_pit.availability_shift_monthly (mois M → 1er de M+1).
  - Cboe VIX / VIX3M : close J → disponible J+1 00:00 UTC.
  - CFTC COT : mesuré mardi, publié vendredi → available_at = report_date + 3 jours (vendredi 20:30 UTC).
"""
from __future__ import annotations

import io
import json
import urllib.parse
import urllib.request
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
MACRO = ROOT / "data" / "v4" / "macro"
RAW = MACRO / "raw"

FRED_SERIES = ["DGS2", "DGS5", "DGS10", "DGS30", "DFII10", "DTWEXBGS", "BAMLH0A0HYM2", "VIXCLS"]
CBOE_URLS = {"VIXCLS_CBOE": "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv",
             "VIX3M": "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX3M_History.csv"}
CFTC_URL = "https://publicreporting.cftc.gov/resource/6dca-aqww.json"
CFTC_MARKETS = ["USD INDEX", "EURO FX", "JAPANESE YEN", "BRITISH POUND", "GOLD", "SILVER",
                "CRUDE OIL, LIGHT SWEET", "E-MINI S&P 500"]


def _get(url: str, timeout: int = 40) -> bytes:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read()


def fetch_fred_daily(series_id: str, raw_dir: Path | None = None) -> pd.DataFrame:
    """Retourne DataFrame [ts, value, available_at_utc, series_id, source] (FRED daily)."""
    d = Path(raw_dir or RAW)
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{series_id}.csv"
    if not f.exists():
        f.write_bytes(_get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"))
    df = pd.read_csv(f)
    ts = pd.to_datetime(df.iloc[:, 0], errors="coerce")
    val = pd.to_numeric(df.iloc[:, 1], errors="coerce")
    out = pd.DataFrame({"ts": ts, "value": val}).dropna()
    out["available_at_utc"] = out["ts"] + pd.Timedelta(days=1)
    out["series_id"] = series_id
    out["source"] = "FRED"
    return out.sort_values("ts").reset_index(drop=True)


def fetch_cboe(name: str, url: str, raw_dir: Path | None = None) -> pd.DataFrame:
    d = Path(raw_dir or RAW)
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{name}.csv"
    if not f.exists():
        f.write_bytes(_get(url))
    df = pd.read_csv(f)
    df.columns = [c.strip().upper() for c in df.columns]
    ts = pd.to_datetime(df["DATE"], format="%m/%d/%Y", errors="coerce")
    close = pd.to_numeric(df["CLOSE"], errors="coerce")
    out = pd.DataFrame({"ts": ts, "value": close}).dropna()
    out["available_at_utc"] = out["ts"] + pd.Timedelta(days=1)
    out["series_id"] = name
    out["source"] = "Cboe"
    return out.sort_values("ts").reset_index(drop=True)


def fetch_cftc(markets: list[str] | None = None, raw_dir: Path | None = None) -> pd.DataFrame:
    """COT hebdomadaire via l'API Socrata publique (CFTC). available_at = report_date + 3 jours."""
    markets = markets or CFTC_MARKETS
    d = Path(raw_dir or RAW)
    d.mkdir(parents=True, exist_ok=True)
    frames = []
    for mkt in markets:
        where = f"market_and_exchange_names like '%{mkt}%' and report_date_as_yyyy_mm_dd >= '2016-01-01T00:00:00.000'"
        q = urllib.parse.urlencode({"$where": where, "$limit": 50000,
                                    "$order": "report_date_as_yyyy_mm_dd ASC",
                                    "$select": "market_and_exchange_names,report_date_as_yyyy_mm_dd,"
                                               "open_interest_all,noncomm_positions_long_all,"
                                               "noncomm_positions_short_all,cftc_contract_market_code"})
        f = d / f"cftc_{mkt.replace(' ', '_').replace(',', '').replace('.', '')}.json"
        if not f.exists():
            f.write_bytes(_get(f"{CFTC_URL}?{q}"))
        try:
            rows = json.loads(f.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            rows = []
        if not rows:
            continue
        df = pd.DataFrame(rows)
        df["report_date"] = pd.to_datetime(df["report_date_as_yyyy_mm_dd"], errors="coerce")
        for c in ("open_interest_all", "noncomm_positions_long_all", "noncomm_positions_short_all"):
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")
        df["noncomm_net"] = df.get("noncomm_positions_long_all") - df.get("noncomm_positions_short_all")
        df["market"] = mkt
        df["available_at_utc"] = df["report_date"] + timedelta(days=3)   # mardi -> vendredi
        frames.append(df[["market", "report_date", "available_at_utc", "noncomm_net", "open_interest_all"]])
    if not frames:
        return pd.DataFrame(columns=["market", "report_date", "available_at_utc", "noncomm_net", "open_interest_all"])
    return pd.concat(frames, ignore_index=True).sort_values(["market", "report_date"]).reset_index(drop=True)


def build_macro_daily(raw_dir: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Panel quotidien macro (valeur + available_at) ; colonnes = séries FRED + Cboe."""
    status = {"fred": {}, "cboe": {}, "cftc": None}
    cols = {}
    avail = {}
    for sid in FRED_SERIES:
        try:
            df = fetch_fred_daily(sid, raw_dir)
            cols[sid] = df.set_index("ts")["value"]
            avail[sid] = df.set_index("ts")["available_at_utc"]
            status["fred"][sid] = {"n": int(len(df)), "last_ts": str(df["ts"].max().date()),
                                   "last_value": float(df["value"].iloc[-1])}
        except Exception as ex:  # noqa: BLE001
            status["fred"][sid] = {"error": str(ex)[:200]}
    for name, url in CBOE_URLS.items():
        try:
            df = fetch_cboe(name, url, raw_dir)
            cols[name] = df.set_index("ts")["value"]
            avail[name] = df.set_index("ts")["available_at_utc"]
            status["cboe"][name] = {"n": int(len(df)), "last_ts": str(df["ts"].max().date()),
                                    "last_value": float(df["value"].iloc[-1])}
        except Exception as ex:  # noqa: BLE001
            status["cboe"][name] = {"error": str(ex)[:200]}
    daily = pd.DataFrame(cols).sort_index()
    if "DGS10" in daily.columns and "DGS2" in daily.columns:
        daily["slope_10y_2y"] = daily["DGS10"] - daily["DGS2"]
    vix = daily.get("VIXCLS", daily.get("VIXCLS_CBOE"))
    vix3m = daily.get("VIX3M")
    if vix is not None and vix3m is not None:
        daily["vix_term_structure"] = vix3m / vix
    daily.index.name = "ts"
    av = pd.DataFrame(avail).sort_index()
    av.index.name = "ts"
    return daily, av, status


def build_cftc(raw_dir: Path | None = None) -> tuple[pd.DataFrame, dict]:
    try:
        df = fetch_cftc(raw_dir=raw_dir)
        return df, {"n": int(len(df)), "markets": sorted(df["market"].unique().tolist()),
                    "last_report_date": str(df["report_date"].max().date()) if len(df) else None}
    except Exception as ex:  # noqa: BLE001
        return pd.DataFrame(), {"error": str(ex)[:200]}


def run(raw_dir: Path | None = None) -> dict:
    MACRO.mkdir(parents=True, exist_ok=True)
    daily, avail, st = build_macro_daily(raw_dir)
    tmp = MACRO / "macro_daily.parquet.tmp"
    daily.to_parquet(tmp)
    tmp.replace(MACRO / "macro_daily.parquet")
    tmpa = MACRO / "macro_available_at.parquet.tmp"
    avail.to_parquet(tmpa)
    tmpa.replace(MACRO / "macro_available_at.parquet")
    cftc, st_c = build_cftc(raw_dir)
    if len(cftc):
        tmp2 = MACRO / "cftc_weekly.parquet.tmp"
        cftc.to_parquet(tmp2)
        tmp2.replace(MACRO / "cftc_weekly.parquet")
    status = {"schema_version": "v4.0.0", "daily_rows": int(len(daily)), "daily_start": str(daily.index.min().date()),
              "daily_end": str(daily.index.max().date()), "columns": list(daily.columns),
              "fred": st["fred"], "cboe": st["cboe"], "cftc": st_c}
    (MACRO / "macro_status.json").write_text(json.dumps(status, indent=1, default=str), encoding="utf-8")
    return status


if __name__ == "__main__":
    print(json.dumps(run(), indent=1, default=str))
