"""Collecteur MT5 (`symbol_info`) — coûts réels Exness (swap long/short, point, contract size, 3-day rollover).

Si le terminal MT5 n'est pas connecté, `collect()` retourne un bloc `status` + toutes les jambes
`NON_MESURE` (jamais 0) et la commande exacte à relancer une fois le terminal ouvert.

Conversion swap → bps/jour :
  - swap_mode == 1 (POINTS) : bps_j = |swap| × point / price × 1e4  (signe: <0 = le trader paie)
  - swap_mode == 5 (PERCENT, % annuel) : bps_j = swap_annual_pct / 365 × 100
  - autres modes → NON_MESURE (à convertir manuellement selon la doc du broker)
Test d'invariance : indices cotés dans la même devise → |taux annualisé| du même ordre (ratio max/min < 3).
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "v4" / "mt5_symbols.json"

# code v3 → noms candidats chez Exness (le premier trouvé dans mt5.symbols_get() est retenu)
SYMBOL_CANDIDATES: dict[str, list[str]] = {
    "EUR-USD": ["EURUSD", "EURUSDm"], "USD-JPY": ["USDJPY", "USDJPYm"], "GBP-USD": ["GBPUSD", "GBPUSDm"],
    "AUD-USD": ["AUDUSD", "AUDUSDm"], "USD-CAD": ["USDCAD", "USDCADm"], "USD-CHF": ["USDCHF", "USDCHFm"],
    "NZD-JPY": ["NZDJPY", "NZDJPYm"], "EUR-JPY": ["EURJPY", "EURJPYm"], "EUR-GBP": ["EURGBP", "EURGBPm"],
    "AUD-JPY": ["AUDJPY", "AUDJPYm"], "CAD-JPY": ["CADJPY", "CADJPYm"], "EUR-CHF": ["EURCHF", "EURCHFm"],
    "USA500.IDX-USD": ["US500", "US500m", "USA500"], "USATECH.IDX-USD": ["USTEC", "USTECm", "NAS100"],
    "USA30.IDX-USD": ["US30", "US30m", "USA30"], "DEU.IDX-EUR": ["DE30", "DE40", "GER40"],
    "GBR.IDX-GBP": ["UK100", "FTSE100"], "FRA.IDX-EUR": ["FR40", "FRA40"],
    "EUS.IDX-EUR": ["STOXX50", "STX50", "EU50"], "JPN.IDX-JPY": ["JP225", "JPN225"],
    "ESP.IDX-EUR": ["ES35", "SPAIN35"], "AUS.IDX-AUD": ["AUS200"], "USSC2000.IDX-USD": ["US2000", "RUT2000"],
    "CHI.IDX-USD": ["CHINA50", "CN50"], "XAU-USD": ["XAUUSD", "XAUUSDm"], "XAG-USD": ["XAGUSD", "XAGUSDm"],
    "XPT.CMD-USD": ["XPTUSD"], "BRENT.CMD-USD": ["XBRUSD", "UKOUSD", "BRENT"],
    "LIGHT.CMD-USD": ["XTIUSD", "USOUSD", "WTI"], "GAS.CMD-USD": ["NGAS", "XNGUSD"],
    "COPPER.CMD-USD": ["XCUUSD", "COPPER"],
}

FIELDS = ["point", "digits", "trade_contract_size", "swap_long", "swap_short", "swap_mode",
          "swap_rollover3days", "bid", "ask", "currency_profit", "currency_base", "spread"]


def swap_bps_day(swap_value, swap_mode, point, price) -> float | None:
    """Convertit un swap MT5 en bps/jour signé (négatif = le trader paie). None = NON_MESURE."""
    try:
        sv = float(swap_value)
        sm = int(swap_mode)
        pt = float(point)
        px = float(price)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(sv) or not np.isfinite(pt) or not np.isfinite(px) or px <= 0:
        return None
    if sm == 0:
        return 0.0
    if sm == 1:  # POINTS
        return float(sv * pt / px * 1e4)
    if sm == 5:  # annual %
        return float(sv / 365.0 * 100.0)
    return None


def rows_from_symbol_infos(infos: dict[str, dict]) -> dict[str, dict]:
    """infos: code_v3 -> dict des champs MT5. Retourne les lignes normalisées (bps/jour)."""
    rows = {}
    for code, info in infos.items():
        price = info.get("bid") or info.get("ask") or info.get("price")
        pt = info.get("point")
        nm = info.get("swap_mode")
        rows[code] = {
            "mt5_symbol": info.get("mt5_symbol"),
            "point": pt, "digits": info.get("digits"), "contract_size": info.get("trade_contract_size"),
            "swap_long_raw": info.get("swap_long"), "swap_short_raw": info.get("swap_short"),
            "swap_mode": nm, "triple_swap_day": info.get("swap_rollover3days"),
            "bid": info.get("bid"), "ask": info.get("ask"), "spread": info.get("spread"),
            "currency_profit": info.get("currency_profit"), "currency_base": info.get("currency_base"),
            "swap_long_bps_day": swap_bps_day(info.get("swap_long"), nm, pt, price),
            "swap_short_bps_day": swap_bps_day(info.get("swap_short"), nm, pt, price),
            "dividend_adj": None,
            "source": "MT5 symbol_info" if info.get("mt5_symbol") else "NON_MESURE",
        }
    return rows


def invariance_check(rows: dict[str, dict], codes=None, max_ratio: float = 3.0) -> dict:
    """Indices US (USD) : |swap long annualisé| doit être du même ordre (ratio max/min < max_ratio)."""
    codes = codes or ["USA500.IDX-USD", "USA30.IDX-USD", "USATECH.IDX-USD"]
    vals = []
    for c in codes:
        r = rows.get(c, {})
        v = r.get("swap_long_bps_day")
        vals.append(None if v is None else float(v) * 365.0 / 100.0)
    arr = np.array([v for v in vals if v is not None], dtype=float)
    ratio = float(np.max(np.abs(arr)) / np.min(np.abs(arr))) if arr.size and np.min(np.abs(arr)) > 0 else None
    return {"values_annual_pct": dict(zip(codes, vals)), "ratio_max_min": ratio,
            "pass": bool(ratio is not None and ratio < max_ratio)}


def collect() -> dict:
    """Tente MT5 (MetaTrader5.symbol_info) ; sinon retourne un bloc NON_MESURE documenté."""
    res = {"ts_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "status": "NON_MESURE",
           "error": None, "account": None, "n_symbols_terminal": None, "rows": {}, "invariance": None,
           "next_command": "python scripts/v4_mt5_collect.py  (terminal MetaTrader 5 EXNESS ouvert et connecte)"}
    try:
        import MetaTrader5 as mt5  # type: ignore
    except Exception as ex:  # noqa: BLE001
        res["error"] = f"MetaTrader5 import: {ex}"
        return res
    try:
        ok = mt5.initialize()
        if not ok:
            res["error"] = f"mt5.initialize() => {mt5.last_error()}"
            return res
        ai = mt5.account_info()
        res["account"] = None if ai is None else {"login": ai.login, "server": ai.server,
                                                   "currency": ai.currency, "balance": ai.balance}
        res["n_symbols_terminal"] = int(mt5.symbols_total() or 0)
        names = {s.name for s in (mt5.symbols_get() or [])}
        infos = {}
        for code, cands in SYMBOL_CANDIDATES.items():
            sym = next((c for c in cands if c in names), None)
            if sym is None:
                continue
            si = mt5.symbol_info(sym)
            if si is None:
                continue
            d = {f: getattr(si, f, None) for f in FIELDS}
            d["mt5_symbol"] = sym
            infos[code] = d
        res["rows"] = rows_from_symbol_infos(infos)
        res["invariance"] = invariance_check(res["rows"])
        res["status"] = "MESURE" if len(infos) >= 8 else "PARTIEL"
        mt5.shutdown()
    except Exception as ex:  # noqa: BLE001
        res["error"] = f"{type(ex).__name__}: {ex}"
    return res


def collect_or_fallback() -> dict:
    """Enveloppe : écrit le JSON (NON_MESURE par défaut pour les 31 codes si MT5 indisponible)."""
    res = collect()
    if not res.get("rows"):
        res["rows"] = {code: {"mt5_symbol": None, "swap_long_bps_day": None, "swap_short_bps_day": None,
                              "swap_mode": None, "triple_swap_day": None, "dividend_adj": None,
                              "source": "NON_MESURE"} for code in SYMBOL_CANDIDATES}
    return res


def main() -> int:
    res = collect_or_fallback()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("status", "error", "n_symbols_terminal", "invariance")}, indent=1))
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
