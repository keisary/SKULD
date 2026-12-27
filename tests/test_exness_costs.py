"""Tests unitaires — Chantier 3 : coûts Exness (spread + commission + swaps signés + triple swap)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import eval_with_exness_costs as EC  # noqa: E402


def _mock(tmp_path):
    costs = pd.DataFrame({
        "code": ["A", "B", "C"], "cls": ["fx", "index", "metal"], "priority": [1, 0, 0],
        "spread_bps_standard": [10.0, 20.0, 40.0], "spread_bps_raw": [5.0, 10.0, 20.0],
        "commission_bps_rt": [2.0, 4.0, 6.0],
        "swap_long_bps_day": [1.0, 2.0, 3.0], "swap_short_bps_day": [-1.0, -2.0, -3.0],
        "triple_swap_day": [2, 2, 2], "source_date": ["2026-12-26"] * 3})
    f = tmp_path / "costs.csv"
    costs.to_csv(f, index=False)
    return EC.load_exness_costs(f)


def test_load_exness_costs(tmp_path):
    c = _mock(tmp_path)
    assert np.isclose(c.loc["A", "spread_bps_standard"], 10.0)
    assert np.isclose(c.loc["C", "commission_bps_rt"], 6.0)
    assert c.loc["B", "swap_short_bps_day"] == -2.0
    # NON_MESURE -> NaN
    df = pd.DataFrame({"code": ["X"], "cls": ["fx"], "spread_bps_standard": ["NON_MESURE"],
                       "spread_bps_raw": ["NON_MESURE"], "commission_bps_rt": ["NON_MESURE"],
                       "swap_long_bps_day": ["NON_MESURE"], "swap_short_bps_day": ["NON_MESURE"],
                       "triple_swap_day": ["NON_MESURE"]})
    f = tmp_path / "empty.csv"
    df.to_csv(f, index=False)
    c2 = EC.load_exness_costs(f)
    assert c2["spread_bps_standard"].isna().all()


def test_swap_days_triple_wednesday():
    ts = pd.Timestamp("2024-01-03", tz="UTC")   # mercredi
    nt = pd.Timestamp("2024-01-10", tz="UTC")   # mercredi suivant
    # jours calendaires dans (03, 10] : 4,5,6,7,8,9,10 -> 7 jours ; le 10 (mercredi) compte triple -> 9
    assert EC.swap_days(ts, nt, 2) == 9.0
    assert EC.swap_days(ts, nt, None) == 7.0
    # sans mercredi : (2024-01-04 -> 2024-01-07) : 5,6,7 -> 3 jours, aucun mercredi
    assert EC.swap_days(pd.Timestamp("2024-01-04", tz="UTC"), pd.Timestamp("2024-01-07", tz="UTC"), 2) == 3.0


def test_apply_exness_costs_standard_and_raw(tmp_path):
    c = _mock(tmp_path)
    ts = pd.Timestamp("2024-01-03", tz="UTC")
    nt = pd.Timestamp("2024-01-10", tz="UTC")
    detail = pd.DataFrame({"ts": [ts] * 3, "code": ["A", "B", "C"], "w": [0.5, -0.3, 0.2],
                           "turn": [0.5, 0.3, 0.2], "gross": [0.01, -0.02, 0.005]})
    pret = pd.DataFrame({"ts": [ts] * 3, "code": ["A", "B", "C"], "next_ts": [nt] * 3})

    e = EC.apply_exness_costs(detail, pret, c, mode="standard")
    # A : spread 0.5*0.5*10 bps ; convention : négatif = le trader paie.
    # swap_long = +1 (reçoit) -> coût = -|w|*1*9*1e-4
    assert np.isclose(e.loc[0, "cost_spread"], 0.5 * 0.5 * 10 * 1e-4)
    assert np.isclose(e.loc[0, "cost_swap"], -(0.5 * 1.0 * 9 * 1e-4))
    # B : short, swap_short = -2 (paie) -> coût = +|w|*2*9*1e-4
    assert np.isclose(e.loc[1, "cost_swap"], +(0.3 * 2.0 * 9 * 1e-4))
    # C : long 3 bp/j (reçoit) -> coût négatif
    assert np.isclose(e.loc[2, "cost_swap"], -(0.2 * 3.0 * 9 * 1e-4))
    # net = gross - cost_spread - cost_swap
    assert np.isclose(e.loc[0, "net"], 0.01 - 2.5e-4 + 4.5e-4)

    e2 = EC.apply_exness_costs(detail, pret, c, mode="raw")
    # raw : 0.5*spread_raw + 0.5*commission_rt = 2.5 + 1.0 = 3.5 bps pour A
    assert np.isclose(e2.loc[0, "cost_spread"], 0.5 * 3.5 * 1e-4)


def test_template_all_non_mesure():
    p = ROOT / "data" / "exness_costs_template.csv"
    c = EC.load_exness_costs(p)
    assert len(c) == 31
    assert c[EC.NUM_COLS].isna().all().all()
    assert int(c["priority"].sum()) == 8
