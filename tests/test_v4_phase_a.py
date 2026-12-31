"""Tests Phase A v4 : registre (hash chain), coûts D1, financement point-in-time, audits."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT / "src"),):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from skuld_v4 import costs_v4 as CV  # noqa: E402
from skuld_v4 import funding_pit as FP  # noqa: E402
from skuld_v4 import registry as RG  # noqa: E402


# --------------------------------------------------------------------------- registry
def test_registry_hash_chain_roundtrip(tmp_path):
    p = tmp_path / "reg.jsonl"
    e1 = RG.append({"type": "meta", "n_cumule": 72, "n_era": 0, "n_forward": 0}, path=p)
    e2 = RG.append({"type": "note", "text": "x"}, path=p)
    assert e1["seq"] == 1 and e2["seq"] == 2
    assert e2["prev_hash"] == e1["hash"]
    v = RG.verify(p)
    assert v["ok"] and v["n"] == 2
    # altération -> la chaîne ne vérifie plus
    txt = p.read_text(encoding="utf-8").replace('"n_cumule":72', '"n_cumule":71')
    p.write_text(txt, encoding="utf-8")
    assert not RG.verify(p)["ok"]
    # valeurs inconnues = null, jamais 0
    e3 = RG.append({"type": "note", "valeur_inconnue": None}, path=p.with_name("r2.jsonl"))
    assert e3["valeur_inconnue"] is None


def test_registry_repo_state():
    v = RG.verify()
    assert v["ok"], v["errors"]
    c = RG.counters()
    assert c["n_cumule"] == 72 and c["n_era"] == 0 and c["n_forward"] == 0
    assert c["n_eff_conservative"] == 73
    txt = RG.REGISTRY_PATH.read_text(encoding="utf-8")
    assert "T71b" in txt and "legacy_exploratory_unregistered" in txt


# --------------------------------------------------------------------------- coûts D1
def test_costs_v4_usa30_pip_fix():
    c = CV.load_costs_v4()
    assert abs(float(c.at["USA30.IDX-USD", "swap_long_bps_day"]) - (-2.1165)) < 1e-3
    assert abs(float(c.at["USA30.IDX-USD", "swap_long_annual_pct"]) - (-7.725)) < 0.05
    assert float(c.at["USA30.IDX-USD", "pip_size"]) == 1.0
    assert float(c.at["USA500.IDX-USD", "pip_size"]) == 0.1
    assert "CONTRADICTION" in str(c.at["USA500.IDX-USD", "notes"])
    chk = CV.invariance_check(c)
    assert chk["pass"] and chk["ratio_max_min"] < 2.0
    # v3 non écrasé
    v3 = pd.read_csv(ROOT / "data" / "exness_costs_dec2026.csv")
    assert abs(float(v3.loc[v3["code"] == "USA30.IDX-USD", "swap_long_bps_day"].iloc[0]) - (-0.2117)) < 1e-3


# --------------------------------------------------------------------------- financement PIT
def test_funding_currencies_and_shift():
    assert FP.currencies_of("EUR-USD") == ("USD", "EUR")
    assert FP.currencies_of("USA500.IDX-USD") == ("USD", None)
    assert FP.currencies_of("XAU-USD") == ("USD", None)
    s = pd.Series([1.0, 2.0], index=pd.to_datetime(["2020-01-15", "2020-02-10"]))
    sh = FP.availability_shift_monthly(s)
    assert list(sh.index) == list(pd.to_datetime(["2020-02-01", "2020-03-01"]))
    assert list(sh.to_numpy()) == [1.0, 2.0]


def test_funding_rates_are_point_in_time():
    dates = pd.date_range("2016-12-01", "2018-03-01", freq="B")
    r = FP.build_rates_daily(dates)
    assert set(["USD", "EUR", "JPY"]).issubset(r.columns)
    # taux 2017 != taux 2026 (pas d'application du 2026 au passé)
    a = r.loc["2017-01-03", "USD"]
    b = r.loc["2018-02-01", "USD"]
    assert np.isfinite(a) and np.isfinite(b)
    # chaque valeur de janvier 2017 vient du mois précédent (retard 1 mois)
    raw = FP.fetch_fred("IR3TIB01USM156N")
    prev = float(raw[raw.index <= pd.Timestamp("2016-12-31")].iloc[-1])
    assert abs(float(a) - prev) < 1e-9


def test_daily_swap_sign_convention():
    c = CV.load_costs_v4()
    dates = pd.date_range("2026-01-02", periods=10, freq="B")
    r = FP.build_rates_daily(dates)
    m = FP.estimate_margins(c, r)
    assert m["USA30.IDX-USD"]["m_L_pct"] is not None
    lg, sh = FP.daily_swap_bps(c, r, m)
    v = float(lg.loc[dates[-1], "USA30.IDX-USD"])
    assert v < 0  # négatif = le trader paie (swap long négatif mesuré)
    # coût quotidien positif pour un poids long
    W = pd.DataFrame(0.0, index=dates, columns=lg.columns)
    W["USA30.IDX-USD"] = 0.5
    cost = FP.swap_cost_daily(W, lg, sh, c)
    assert cost.iloc[-1] > 0


# --------------------------------------------------------------------------- audits D3/D5/D6/D7
def test_phase_a_audits_numbers():
    d = json.loads((ROOT / "reports" / "v4_phase_a_audits.json").read_text(encoding="utf-8"))
    assert d["meta"] == {"h": 20, "q": 0.15, "n_cumule": 72, "n_eff": 73}
    # D5 : ratio tranché / moyenne des 20 phases
    for k, target in (("A1", 1.076), ("D70", 0.932), ("D70_beta_neutral", 1.555)):
        got = d["d5"][k]["ratio_sr_tranched_over_phase_mean"]
        assert abs(got - target) < 0.01, (k, got)
    # D6 : lags présents
    for k in ("A1", "D70", "D70_beta_neutral"):
        assert set(d["d6"][k].keys()) >= {"lag0", "lag1", "lag2"}
    # D7 : après rang, les cs_* sont identiques aux features (pr_equal == 1.0)
    assert d["d7"]["summary"]["ranked_pr_equal_min"] == 1.0
    assert d["d7"]["summary"]["ranked_max_abs_diff_max"] == 0.0
    # D3 : DSR recalculés aux deux bornes
    for k in ("A1", "D70", "D70_beta_neutral"):
        o = d["d3"][k]["official_proxy"]
        assert o["dsr_n72"] is not None and o["dsr_n73"] is not None
        assert o["dsr_n73"] <= o["dsr_n72"]
