"""Tests du collecteur MT5 v4 (fixtures unitaires, aucun terminal requis)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from skuld_v4 import mt5_collector as M  # noqa: E402


def _info(sym, swap_long, swap_short, point=0.1, bid=7305.865, mode=1, rollover=4, cs=1.0):
    return {"mt5_symbol": sym, "swap_long": swap_long, "swap_short": swap_short, "swap_mode": mode,
            "point": point, "bid": bid, "ask": bid + 0.5, "digits": 1, "trade_contract_size": cs,
            "swap_rollover3days": rollover, "spread": 5, "currency_profit": "USD", "currency_base": "USD"}


def test_swap_points_conversion():
    # 15.91 points (pas pips) sur 7305.865 => 2.1777 bps/jour
    v = M.swap_bps_day(-15.91, 1, 0.1, 7305.865)
    assert abs(v - (-15.91 * 0.1 / 7305.865 * 1e4)) < 1e-9


def test_swap_percent_mode():
    v = M.swap_bps_day(-7.95, 5, 0.1, 7305.865)
    assert abs(v - (-7.95 / 365.0 * 100.0)) < 1e-9


def test_swap_unknown_mode_is_non_mesure():
    assert M.swap_bps_day(-3.0, 3, 0.1, 100.0) is None
    assert M.swap_bps_day(None, 1, 0.1, 100.0) is None


def test_us_indices_invariance_ok():
    infos = {
        "USA500.IDX-USD": _info("US500", -15.91, 0.0, point=0.1, bid=7305.865),
        "USA30.IDX-USD": _info("US30", -10.5, 0.0, point=1.0, bid=49609.199),
        "USATECH.IDX-USD": _info("USTEC", -63.87, 0.0, point=0.1, bid=27838.808),
    }
    rows = M.rows_from_symbol_infos(infos)
    inv = M.invariance_check(rows)
    assert inv["pass"] is True
    assert inv["ratio_max_min"] is not None and inv["ratio_max_min"] < 1.2


def test_us_indices_invariance_catches_x10_bug():
    # bug historique : pip=0.1 pour US30 => taux 10x plus faible que les autres
    infos = {
        "USA500.IDX-USD": _info("US500", -15.91, 0.0, point=0.1, bid=7305.865),
        "USA30.IDX-USD": _info("US30", -10.5, 0.0, point=0.1, bid=49609.199),  # bug volontaire
        "USATECH.IDX-USD": _info("USTEC", -63.87, 0.0, point=0.1, bid=27838.808),
    }
    inv = M.invariance_check(M.rows_from_symbol_infos(infos))
    assert inv["pass"] is False
    assert inv["ratio_max_min"] > 5.0


def test_collect_fallback_sets_non_mesure_rows():
    res = M.collect_or_fallback()
    assert "status" in res and "rows" in res
    assert len(res["rows"]) == 31
    for v in res["rows"].values():
        assert "swap_long_bps_day" in v and "source" in v
