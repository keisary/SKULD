"""SKULD v3 universe: 31 instruments (12 FX + 12 indices + 7 metals/energy).

Reference for the data side. Broker (Exness) symbols are only used for execution; the
Dukascopy codes are the storage keys in ``data/bars/1d/<code>/``.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class InstrumentV3:
    code: str
    cls: str  # "fx" | "index" | "metal"
    label: str = ""


UNIVERSE_V3: list[InstrumentV3] = [
    # ---- FX (12)
    InstrumentV3("EUR-USD", "fx", "EUR/USD"),
    InstrumentV3("USD-JPY", "fx", "USD/JPY"),
    InstrumentV3("GBP-USD", "fx", "GBP/USD"),
    InstrumentV3("AUD-USD", "fx", "AUD/USD"),
    InstrumentV3("USD-CAD", "fx", "USD/CAD"),
    InstrumentV3("USD-CHF", "fx", "USD/CHF"),
    InstrumentV3("NZD-JPY", "fx", "NZD/JPY"),
    InstrumentV3("EUR-JPY", "fx", "EUR/JPY"),
    InstrumentV3("EUR-GBP", "fx", "EUR/GBP"),
    InstrumentV3("AUD-JPY", "fx", "AUD/JPY"),
    InstrumentV3("CAD-JPY", "fx", "CAD/JPY"),
    InstrumentV3("EUR-CHF", "fx", "EUR/CHF"),
    # ---- Indices (12)
    InstrumentV3("USA500.IDX-USD", "index", "US 500"),
    InstrumentV3("USATECH.IDX-USD", "index", "US Tech 100"),
    InstrumentV3("USA30.IDX-USD", "index", "US 30"),
    InstrumentV3("DEU.IDX-EUR", "index", "Germany 40"),
    InstrumentV3("GBR.IDX-GBP", "index", "FTSE 100"),
    InstrumentV3("FRA.IDX-EUR", "index", "France 40"),
    InstrumentV3("EUS.IDX-EUR", "index", "EU Stocks 50"),
    InstrumentV3("JPN.IDX-JPY", "index", "Japan 225"),
    InstrumentV3("ESP.IDX-EUR", "index", "Spain 35"),
    InstrumentV3("AUS.IDX-AUD", "index", "Australia 200"),
    InstrumentV3("USSC2000.IDX-USD", "index", "US Small Cap 2000"),
    InstrumentV3("CHI.IDX-USD", "index", "China A50"),
    # ---- Metals / energy (7)
    InstrumentV3("XAU-USD", "metal", "Gold/USD"),
    InstrumentV3("XAG-USD", "metal", "Silver/USD"),
    InstrumentV3("XPT.CMD-USD", "metal", "Platinum"),
    InstrumentV3("BRENT.CMD-USD", "metal", "Brent"),
    InstrumentV3("LIGHT.CMD-USD", "metal", "WTI Light"),
    InstrumentV3("GAS.CMD-USD", "metal", "Natural Gas"),
    InstrumentV3("COPPER.CMD-USD", "metal", "Copper"),
]

CODES_V3: list[str] = [i.code for i in UNIVERSE_V3]
CLASS_OF_V3: dict[str, str] = {i.code: i.cls for i in UNIVERSE_V3}
NAME_OF_V3: dict[str, str] = {i.code: i.label for i in UNIVERSE_V3}
CLASSES_V3: list[str] = ["fx", "index", "metal"]
