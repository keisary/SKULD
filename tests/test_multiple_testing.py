"""Unit tests for skuld.multiple_testing (White Reality Check + Hansen SPA).

Prudence sur la taille des tests : B=200-300 tirages ici pour rester rapide ; en production
B=2000. Une p-value de bootstrap est une estimation Monte-Carlo : un resultat proche du seuil
peut basculer avec un autre seed ou un autre B -- ne pas sur-interpreter.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from skuld import multiple_testing as mt  # noqa: E402


def test_null_family_vs_zero_not_significant():
    """K strategies sans skill (moyenne nulle) vs benchmark nul -> p eleve."""
    rng = np.random.default_rng(11)
    perf = rng.normal(0.0, 0.01, size=(300, 8))
    rc = mt.reality_check(perf, benchmark=None, block=10, B=300, seed=1)
    spa = mt.spa_test(perf, benchmark=None, block=10, B=300, seed=1)
    assert rc["p"] > 0.10
    assert spa["p_consistent"] > 0.10
    assert spa["p_upper"] >= spa["p_consistent"] - 1e-12
    assert spa["p_lower"] <= spa["p_consistent"] + 1e-12
    assert rc["B"] == 300 and rc["block"] == 10 and rc["k"] == 8 and rc["n_obs"] == 300
    assert spa["B"] == 300 and spa["block"] == 10 and spa["k"] == 8 and spa["n_obs"] == 300
    assert 0.0 <= rc["p"] <= 1.0 and 0.0 <= spa["p_consistent"] <= 1.0
    assert 0.0 <= spa["p_upper"] <= 1.0


def test_single_strong_strategy_detected_and_indexed():
    """1 strategie avec forte moyenne vs 5 nulles -> p petit et k_best correct."""
    rng = np.random.default_rng(12)
    perf = rng.normal(0.0, 0.01, size=(300, 6))
    perf[:, 2] += 0.003  # t ~ 5.2
    rc = mt.reality_check(perf, block=10, B=300, seed=2)
    spa = mt.spa_test(perf, block=10, B=300, seed=2)
    assert rc["p"] < 0.05
    assert spa["p_consistent"] < 0.05
    assert spa["p_upper"] < 0.05
    assert rc["k_best"] == 2
    assert spa["k_best"] == 2
    assert rc["stat"] > 0.0 and spa["stat"] > 0.0
    assert spa["stat"] >= mt.math.sqrt(300) * 0.002  # studentised best is large


def test_benchmark_subtraction_equivalent_to_zero_benchmark():
    """d_k = perf_k - benchmark ; benchmark nul = pas de benchmark ; 1-D = K=1."""
    rng = np.random.default_rng(14)
    bench = rng.normal(0.0, 0.008, size=200)
    perf = rng.normal(0.0, 0.01, size=(200, 5))
    a = mt.reality_check(perf, benchmark=bench, block=8, B=200, seed=5)
    b = mt.reality_check(perf - bench[:, None], benchmark=None, block=8, B=200, seed=5)
    assert a["stat"] == pytest.approx(b["stat"], rel=1e-12)
    assert a["p"] == pytest.approx(b["p"], rel=1e-12)
    assert a["k_best"] == b["k_best"]
    s1 = mt.spa_test(perf, benchmark=bench, block=8, B=200, seed=5)
    s2 = mt.spa_test(perf - bench[:, None], benchmark=None, block=8, B=200, seed=5)
    assert s1["stat"] == pytest.approx(s2["stat"], rel=1e-12)
    assert s1["p_consistent"] == pytest.approx(s2["p_consistent"], rel=1e-12)
    assert s1["p_upper"] == pytest.approx(s2["p_upper"], rel=1e-12)
    # 1-D input accepted as K=1 and identical to the explicit (T x 1) matrix
    one = mt.reality_check(perf[:, 0], block=8, B=100, seed=5)
    one2 = mt.reality_check(perf[:, [0]], block=8, B=100, seed=5)
    assert one["stat"] == pytest.approx(one2["stat"], rel=1e-12)
    assert one["p"] == pytest.approx(one2["p"], rel=1e-12)
    # determinism: same seed -> identical output
    again = mt.reality_check(perf, benchmark=bench, block=8, B=200, seed=5)
    assert again == a


def test_multiplicity_caution_naive_min_p_vs_controls():
    """K=40 strategies nulles : le min des p-values naives rejette a 1 % par hasard, alors que
    RC/SPA (controle de la multiplicite) donne une p-value elevee.

    Mise en garde : avec B=200-300, p est bruite ; ce test illustre le controle de taille,
    il ne remplace pas une calibration de taille sur plusieurs replications.
    """
    rng = np.random.default_rng(13)
    t_len, k = 250, 40
    perf = rng.normal(0.0, 0.01, size=(t_len, k))
    tstat = perf.mean(axis=0) / (perf.std(axis=0, ddof=1) / np.sqrt(t_len))
    p_naive = 2.0 * norm.sf(np.abs(tstat))
    assert p_naive.min() < 0.01  # une strategie semble significative par chance
    rc = mt.reality_check(perf, block=10, B=200, seed=3)
    spa = mt.spa_test(perf, block=10, B=200, seed=3)
    assert rc["p"] > 0.10
    assert spa["p_consistent"] > 0.10
    assert spa["p_upper"] >= spa["p_consistent"] - 1e-12
    assert spa["p_lower"] <= spa["p_consistent"] + 1e-12


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        mt.reality_check(np.zeros((1, 3)), B=10)
    with pytest.raises(ValueError):
        mt.spa_test(np.zeros((10, 2)), benchmark=np.zeros(9), B=10)
    with pytest.raises(ValueError):
        mt.reality_check(np.array([[0.0, 0.0], [np.nan, 0.0]]), B=10)
    with pytest.raises(ValueError):
        mt.reality_check(np.zeros((10, 2)), block=0, B=10)
    with pytest.raises(ValueError):
        mt.spa_test(np.zeros((10, 2)), B=0)
