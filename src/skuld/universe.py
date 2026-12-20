"""Universe definition for SKULD.

Each entry: code (dukascopy INSTRUMENT_CODE_TO_DATA key), asset class, display name.
The list is fixed and explicit; expanding it is a deliberate edit, not a side effect.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Instrument:
    code: str
    asset_class: str
    label: str = ""

    @property
    def name(self) -> str:
        return self.label or self.code


UNIVERSE: list[Instrument] = [
    # ---- FX majors (7)
    Instrument("EUR-USD", "fx", "EUR/USD"),
    Instrument("GBP-USD", "fx", "GBP/USD"),
    Instrument("USD-JPY", "fx", "USD/JPY"),
    Instrument("USD-CHF", "fx", "USD/CHF"),
    Instrument("USD-CAD", "fx", "USD/CAD"),
    Instrument("AUD-USD", "fx", "AUD/USD"),
    Instrument("NZD-USD", "fx", "NZD/USD"),
    # ---- FX crosses (10)
    Instrument("EUR-GBP", "fx_cross", "EUR/GBP"),
    Instrument("EUR-JPY", "fx_cross", "EUR/JPY"),
    Instrument("EUR-CHF", "fx_cross", "EUR/CHF"),
    Instrument("EUR-AUD", "fx_cross", "EUR/AUD"),
    Instrument("EUR-CAD", "fx_cross", "EUR/CAD"),
    Instrument("GBP-JPY", "fx_cross", "GBP/JPY"),
    Instrument("GBP-AUD", "fx_cross", "GBP/AUD"),
    Instrument("AUD-JPY", "fx_cross", "AUD/JPY"),
    Instrument("AUD-NZD", "fx_cross", "AUD/NZD"),
    Instrument("CAD-JPY", "fx_cross", "CAD/JPY"),
    # ---- Metals (4)
    Instrument("XAU-USD", "metal", "Gold/USD"),
    Instrument("XAG-USD", "metal", "Silver/USD"),
    Instrument("XAU-EUR", "metal", "Gold/EUR"),
    Instrument("XAU-XAG", "metal", "Gold/Silver"),
    # ---- Indices (15)
    Instrument("USA500.IDX-USD", "index", "US 500"),
    Instrument("USA30.IDX-USD", "index", "US 30"),
    Instrument("USATECH.IDX-USD", "index", "US 100 Tech"),
    Instrument("USSC2000.IDX-USD", "index", "US Small Cap 2000"),
    Instrument("DEU.IDX-EUR", "index", "Germany 40"),
    Instrument("FRA.IDX-EUR", "index", "France 40"),
    Instrument("GBR.IDX-GBP", "index", "FTSE 100"),
    Instrument("EUS.IDX-EUR", "index", "EU Stocks 50"),
    Instrument("JPN.IDX-JPY", "index", "Japan 200+"),
    Instrument("AUS.IDX-AUD", "index", "Australia 200"),
    Instrument("HKG.IDX-HKD", "index", "Hong Kong"),
    Instrument("CHE.IDX-CHF", "index", "Switzerland 20"),
    Instrument("ESP.IDX-EUR", "index", "Spain 35"),
    Instrument("ITA.IDX-EUR", "index", "Italy 40"),
    Instrument("VOL.IDX-USD", "index", "Volatility Index"),
    # ---- Commodities (10)
    Instrument("BRENT.CMD-USD", "commodity", "Brent"),
    Instrument("LIGHT.CMD-USD", "commodity", "WTI Light"),
    Instrument("GAS.CMD-USD", "commodity", "Natural Gas"),
    Instrument("COPPER.CMD-USD", "commodity", "Copper"),
    Instrument("XPT.CMD-USD", "commodity", "Platinum"),
    Instrument("XPD.CMD-USD", "commodity", "Palladium"),
    Instrument("COCOA.CMD-USD", "commodity", "Cocoa"),
    Instrument("COFFEE.CMD-USX", "commodity", "Coffee"),
    Instrument("SUGAR.CMD-USD", "commodity", "Sugar"),
    Instrument("SOYBEAN.CMD-USX", "commodity", "Soybean"),
    # ---- Crypto (8)
    Instrument("BTC-USD", "crypto", "BTC/USD"),
    Instrument("ETH-USD", "crypto", "ETH/USD"),
    Instrument("LTC-USD", "crypto", "LTC/USD"),
    Instrument("BCH-USD", "crypto", "BCH/USD"),
    Instrument("XLM-USD", "crypto", "XLM/USD"),
    Instrument("ADA-USD", "crypto", "ADA/USD"),
    Instrument("TRX-USD", "crypto", "TRX/USD"),
    Instrument("LNK-USD", "crypto", "LINK/USD"),
    # ---- Bonds (3)
    Instrument("USTBOND.TR-USD", "bond", "US T-Bond"),
    Instrument("BUND.TR-EUR", "bond", "Euro Bund"),
    Instrument("UKGILT.TR-GBP", "bond", "UK Long Gilt"),
]


# ---- Extended cross-section (v1.1, added 2026-12-20): more FX crosses and cross-metals
EXTRA_UNIVERSE: list[Instrument] = [
    Instrument("EUR-SEK", "fx_cross", "EUR/SEK"),
    Instrument("EUR-NOK", "fx_cross", "EUR/NOK"),
    Instrument("EUR-DKK", "fx_cross", "EUR/DKK"),
    Instrument("EUR-PLN", "fx_cross", "EUR/PLN"),
    Instrument("EUR-HUF", "fx_cross", "EUR/HUF"),
    Instrument("EUR-CZK", "fx_cross", "EUR/CZK"),
    Instrument("EUR-MXN", "fx_cross", "EUR/MXN"),
    Instrument("EUR-ZAR", "fx_cross", "EUR/ZAR"),
    Instrument("EUR-TRY", "fx_cross", "EUR/TRY"),
    Instrument("EUR-SGD", "fx_cross", "EUR/SGD"),
    Instrument("EUR-NZD", "fx_cross", "EUR/NZD"),
    Instrument("USD-SEK", "fx_cross", "USD/SEK"),
    Instrument("USD-NOK", "fx_cross", "USD/NOK"),
    Instrument("USD-DKK", "fx_cross", "USD/DKK"),
    Instrument("USD-PLN", "fx_cross", "USD/PLN"),
    Instrument("USD-HUF", "fx_cross", "USD/HUF"),
    Instrument("USD-MXN", "fx_cross", "USD/MXN"),
    Instrument("USD-ZAR", "fx_cross", "USD/ZAR"),
    Instrument("USD-TRY", "fx_cross", "USD/TRY"),
    Instrument("USD-SGD", "fx_cross", "USD/SGD"),
    Instrument("USD-HKD", "fx_cross", "USD/HKD"),
    Instrument("USD-CNH", "fx_cross", "USD/CNH"),
    Instrument("GBP-CHF", "fx_cross", "GBP/CHF"),
    Instrument("GBP-CAD", "fx_cross", "GBP/CAD"),
    Instrument("GBP-NZD", "fx_cross", "GBP/NZD"),
    Instrument("AUD-CHF", "fx_cross", "AUD/CHF"),
    Instrument("AUD-CAD", "fx_cross", "AUD/CAD"),
    Instrument("NZD-CHF", "fx_cross", "NZD/CHF"),
    Instrument("NZD-JPY", "fx_cross", "NZD/JPY"),
    Instrument("CHF-JPY", "fx_cross", "CHF/JPY"),
    Instrument("XAU-AUD", "metal", "Gold/AUD"),
    Instrument("XAU-CAD", "metal", "Gold/CAD"),
    Instrument("XAU-CHF", "metal", "Gold/CHF"),
    Instrument("XAG-EUR", "metal", "Silver/EUR"),
    Instrument("XAG-GBP", "metal", "Silver/GBP"),
    Instrument("XAG-AUD", "metal", "Silver/AUD"),
]

UNIVERSE = UNIVERSE + EXTRA_UNIVERSE

CODES = [i.code for i in UNIVERSE]
CLASS_OF = {i.code: i.asset_class for i in UNIVERSE}
NAME_OF = {i.code: i.label for i in UNIVERSE}
CLASSES = sorted({i.asset_class for i in UNIVERSE})
