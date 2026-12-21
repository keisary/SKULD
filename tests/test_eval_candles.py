"""Tests for skuld.eval_candles."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats as sps

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from skuld.eval_candles import (
    conformal_scaled_shift,
    conformal_tail_factor,
    coupling_uniforms,
    crps_rows,
    energy_score,
    envelope_metrics,
    joint_coverage,
    kline_coherence,
    pit_correlation,
    pit_marginal,
    quantile_samples,
)
from skuld.metrics import crps_from_samples

LEVELS = [0.05, 0.25, 0.5, 0.75, 0.95]


# ---------------------------------------------------------------------------
# coupling_uniforms / quantile_samples
# ---------------------------------------------------------------------------


def test_coupling_uniforms_marginal_and_countermonotone():
    u = coupling_uniforms(4, "marginal")
    assert np.allclose(u, [0.125, 0.375, 0.625, 0.875])
    assert u[0] > 0.0 and u[-1] < 1.0
    # comonotone is the plain grid (paired with itself)
    assert np.allclose(coupling_uniforms(4, "comonotone"), u)
    # counter-monotone reverses the grid
    assert np.allclose(coupling_uniforms(4, "countermonotone"), 1.0 - u)


def test_coupling_uniforms_independent_is_a_deterministic_permutation():
    u = coupling_uniforms(32, "marginal")
    v = coupling_uniforms(32, "independent")
    assert v.shape == (32,)
    assert np.allclose(np.sort(v), u)  # a permutation of the strata
    assert not np.allclose(v, u)
    assert not np.allclose(v, 1.0 - u)
    assert np.allclose(v, coupling_uniforms(32, "independent"))  # deterministic, no RNG
    assert np.all((v > 0.0) & (v < 1.0))


def test_coupling_uniforms_validation():
    with pytest.raises(ValueError):
        coupling_uniforms(1, "marginal")
    with pytest.raises(ValueError):
        coupling_uniforms(8, "bogus")


def test_quantile_samples_recovers_grid_and_interpolates():
    q = np.array([[1.0, 2.0, 3.0, 4.0, 5.0]])
    out = quantile_samples(q, LEVELS, np.array(LEVELS))
    assert out.shape == (1, 5)
    assert np.allclose(out[0], [1.0, 2.0, 3.0, 4.0, 5.0])

    # Midpoint of the first segment: 0.15 -> 1.5.
    assert quantile_samples(q, LEVELS, np.array([0.15]))[0, 0] == pytest.approx(1.5)
    # 1-D q is accepted as a single row.
    one = quantile_samples(q[0], LEVELS, np.array([0.5]))
    assert one.shape == (1, 1)
    assert one[0, 0] == pytest.approx(3.0)


def test_quantile_samples_linear_tail_extrapolation_and_clip():
    q = np.array([[1.0, 2.0, 3.0, 4.0, 5.0]])
    # Left tail slope (2 - 1) / 0.2 = 5; right tail slope (5 - 4) / 0.2 = 5.
    assert quantile_samples(q, LEVELS, np.array([0.025]))[0, 0] == pytest.approx(1.0 + 5.0 * (0.025 - 0.05))
    assert quantile_samples(q, LEVELS, np.array([0.985]))[0, 0] == pytest.approx(5.0 + 5.0 * (0.985 - 0.95))
    # clip_min cuts the extrapolated negatives (excursions are non-negative).
    q0 = np.array([[0.0, 1.0, 2.0, 3.0, 4.0]])
    raw = quantile_samples(q0, LEVELS, np.array([0.01]))
    assert raw[0, 0] < 0.0
    assert quantile_samples(q0, LEVELS, np.array([0.01]), clip_min=0.0)[0, 0] == 0.0


def test_quantile_samples_removes_crossings():
    q = np.array([[3.0, 1.0, 2.0, 4.0, 5.0]])
    # Cumulative maximum -> [3, 3, 3, 4, 5].
    out = quantile_samples(q, LEVELS, np.array([0.05, 0.25, 0.5]))
    assert np.allclose(out[0], [3.0, 3.0, 3.0])


def test_quantile_samples_validation():
    q = np.array([[1.0, 2.0, 3.0, 4.0, 5.0]])
    with pytest.raises(ValueError):
        quantile_samples(q, LEVELS, np.array([0.0]))
    with pytest.raises(ValueError):
        quantile_samples(q, LEVELS, np.array([1.0]))
    with pytest.raises(ValueError):
        quantile_samples(q, LEVELS, np.array([]))
    with pytest.raises(ValueError):
        quantile_samples(q[:, :4], LEVELS, np.array([0.5]))
    with pytest.raises(ValueError):
        quantile_samples(q, [0.05, 0.05, 0.5, 0.75, 0.95], np.array([0.5]))


# ---------------------------------------------------------------------------
# energy_score / crps_rows
# ---------------------------------------------------------------------------


def _bruteforce_energy(y1, y2, s1, s2):
    out = np.empty(s1.shape[0])
    S = s1.shape[1]
    for i in range(s1.shape[0]):
        d1 = np.sqrt((s1[i] - y1[i]) ** 2 + (s2[i] - y2[i]) ** 2).mean()
        tot = 0.0
        for a in range(S):
            for b in range(S):
                if a != b:
                    tot += float(np.hypot(s1[i, a] - s1[i, b], s2[i, a] - s2[i, b]))
        out[i] = d1 - 0.5 * tot / (S * (S - 1))
    return out


def test_energy_score_matches_bruteforce_definition():
    rng = np.random.default_rng(0)
    n, s = 4, 6
    y1, y2 = rng.normal(size=n), rng.normal(size=n)
    s1 = rng.normal(size=(n, s))
    s2 = rng.normal(size=(n, s))
    got = energy_score(y1, y2, s1, s2, chunk=2)
    assert np.allclose(got, _bruteforce_energy(y1, y2, s1, s2))


def test_energy_score_perfect_and_point_mass_forecasts():
    y1 = np.array([1.0, 2.0])
    y2 = np.array([3.0, 4.0])
    # Every draw equals the outcome -> zero score.
    perfect = energy_score(y1, y2, np.repeat(y1[:, None], 5, axis=1), np.repeat(y2[:, None], 5, axis=1))
    assert np.allclose(perfect, 0.0)
    # Degenerate sample at distance sqrt(4^2 + 4^2) from the outcome -> that distance.
    s1 = np.full((2, 5), 7.0)
    s2 = np.full((2, 5), 0.0)
    got = energy_score(np.array([3.0, 3.0]), np.array([4.0, 4.0]), s1, s2)
    assert np.allclose(got, np.sqrt(32.0))


def test_energy_score_sign_flip_invariance_and_validation():
    rng = np.random.default_rng(1)
    n, s = 5, 4
    y1, y2 = rng.normal(size=n), rng.normal(size=n)
    s1, s2 = rng.normal(size=(n, s)), rng.normal(size=(n, s))
    assert np.allclose(energy_score(y1, y2, s1, s2), energy_score(y1, -y2, s1, -s2))  # (M, A) ~ (M, -A)
    with pytest.raises(ValueError):
        energy_score(y1, y2, s1[:, :1], s2[:, :1])  # S < 2
    with pytest.raises(ValueError):
        energy_score(y1, y2, s1, s2[:, :3])  # shape mismatch
    with pytest.raises(ValueError):
        energy_score(y1[:3], y2, s1, s2)


def test_crps_rows_agrees_with_repo_metric():
    rng = np.random.default_rng(2)
    n, k = 20, 32
    y = rng.normal(size=n)
    samples = rng.normal(size=(n, k))
    rows = crps_rows(y, samples)
    assert rows.shape == (n,)
    assert float(rows.mean()) == pytest.approx(crps_from_samples(y, samples))


def test_crps_rows_deterministic_and_bruteforce():
    y = np.array([2.0, -1.0])
    assert np.allclose(crps_rows(y, np.repeat(y[:, None], 7, axis=1)), 0.0)
    x = np.array([[0.0, 1.0, 3.0]])
    # E|X - y| = (2 + 1 + 1)/3 = 4/3; 0.5 E|X - X'| = 0.5 * (1 + 3 + 2 + 1 + 2 + 1... )/9
    pair = (abs(0 - 1) + abs(0 - 3) + abs(1 - 0) + abs(1 - 3) + abs(3 - 0) + abs(3 - 1)) / 9.0
    assert crps_rows(np.array([2.0]), x)[0] == pytest.approx(4.0 / 3.0 - 0.5 * pair)
    with pytest.raises(ValueError):
        crps_rows(y, np.zeros((2, 1)))
    with pytest.raises(ValueError):
        crps_rows(y, np.zeros((3, 4)))


# ---------------------------------------------------------------------------
# joint_coverage
# ---------------------------------------------------------------------------


def _tiny_joint_case():
    q = np.tile([0.0, 1.0, 2.0, 3.0, 4.0], (4, 1))
    M = np.array([1.0, 4.0, 5.0, 0.0])
    A = np.array([4.0, 5.0, 0.0, 1.0])
    return M, A, q, q


def test_joint_coverage_hand_example():
    M, A, qM, qA = _tiny_joint_case()
    j = joint_coverage(M, A, qM, qA, LEVELS)

    assert j["marg_M_95"] == pytest.approx(0.75)
    assert j["marg_A_95"] == pytest.approx(0.75)
    assert j["joint_95_95"] == pytest.approx(0.5)
    assert j["prod_marg_95"] == pytest.approx(0.75 * 0.75)
    assert j["nominal_95_95"] == pytest.approx(0.95**2)
    assert j["upper_comonotone_95"] == pytest.approx(0.75)
    # Both margins exceed their 95 % bound in no row; independence would give 0.25 * 0.25.
    assert j["exceed_both_95"] == pytest.approx(0.0)
    assert j["exceed_indep_95"] == pytest.approx(0.25 * 0.25)

    assert j["marg_M_90"] == pytest.approx(0.75)
    assert j["joint_90_90"] == pytest.approx(0.5)
    assert j["prod_marg_90"] == pytest.approx(0.75 * 0.75)
    assert j["nominal_90_90"] == pytest.approx(0.9**2)

    # Interquartile band [1, 3]: one row per margin, never both.
    assert j["joint_50_50"] == pytest.approx(0.0)
    assert j["prod_marg_50"] == pytest.approx(0.25 * 0.25)
    assert j["nominal_50_50"] == pytest.approx(0.5**2)


def test_joint_coverage_independent_margins_match_product():
    rng = np.random.default_rng(3)
    n = 20000
    q = np.tile([0.0, 0.5, 1.0, 1.5, 2.0], (n, 1))
    M = rng.uniform(0.0, 2.0 / 0.95 * 0.5, size=n)  # ~ uniform, 95 % below 2 with slack
    A = rng.uniform(0.0, 2.0 / 0.95 * 0.5, size=n)
    j = joint_coverage(M, A, q, q, LEVELS)
    assert j["joint_95_95"] == pytest.approx(j["prod_marg_95"], abs=0.01)
    assert j["joint_90_90"] == pytest.approx(j["prod_marg_90"], abs=0.01)


def test_joint_coverage_validation():
    M, A, qM, _ = _tiny_joint_case()
    with pytest.raises(ValueError):
        joint_coverage(M, A[:3], qM, qM, LEVELS)
    with pytest.raises(ValueError):
        joint_coverage(M, A, qM[:, :4], qM, LEVELS)


# ---------------------------------------------------------------------------
# kline_coherence
# ---------------------------------------------------------------------------


def test_kline_coherence_hand_example():
    n = 3
    qM = np.tile([0.0, 1.0, 2.0, 3.0, 4.0], (n, 1))
    qA = np.tile([0.0, 1.0, 2.0, 3.0, 4.0], (n, 1))
    qz = np.array([
        [-2.0, -1.0, 0.0, 1.0, 2.0],  # coherent
        [-1.0, 0.0, 1.0, 2.0, 5.0],  # close q95 out of the envelope
        [-6.0, -1.0, 0.0, 1.0, 2.0],  # close q05 below -qA_hi
    ])
    c = kline_coherence(qM, qA, qz, np.ones(n), LEVELS)
    assert c["viol_close_hi"] == pytest.approx(1.0 / 3.0)
    assert c["viol_close_lo"] == pytest.approx(1.0 / 3.0)
    assert c["viol_median_outside"] == pytest.approx(0.0)
    assert c["any_violation"] == pytest.approx(2.0 / 3.0)
    assert c["crossing_any"] == pytest.approx(0.0)


def test_kline_coherence_median_outside_and_boundaries():
    qM = np.array([[0.0, 1.0, 2.0, 3.0, 4.0]])
    qA = np.array([[0.0, 1.0, 2.0, 3.0, 4.0]])
    # Median close quantile above the high bound: three violations in one row.
    c = kline_coherence(qM, qA, np.array([[-5.0, 0.0, 6.0, 6.0, 6.0]]), np.array([1.0]), LEVELS)
    assert c["viol_median_outside"] == pytest.approx(1.0)
    assert c["viol_close_hi"] == pytest.approx(1.0)
    assert c["viol_close_lo"] == pytest.approx(1.0)
    assert c["any_violation"] == pytest.approx(1.0)
    # Boundary: qz * scale == qM_hi exactly is allowed.
    ok = np.array([[-4.0, -1.0, 0.0, 1.0, 4.0]])
    c = kline_coherence(qM, qA, ok, np.array([1.0]), LEVELS)
    assert c["any_violation"] == pytest.approx(0.0)
    # scale multiplies qz: the same row with scale 2 breaks both bounds.
    c = kline_coherence(qM, qA, ok, np.array([2.0]), LEVELS)
    assert c["viol_close_hi"] == pytest.approx(1.0)
    assert c["viol_close_lo"] == pytest.approx(1.0)


def test_kline_coherence_detects_crossings():
    qM = np.array([[0.0, 3.0, 2.0, 4.0, 5.0], [0.0, 1.0, 2.0, 3.0, 4.0]])
    qA = np.array([[0.0, 1.0, 2.0, 3.0, 4.0], [0.0, 1.0, 2.0, 3.0, 4.0]])
    qz = np.zeros((2, 5))
    c = kline_coherence(qM, qA, qz, np.ones(2), LEVELS)
    assert c["crossing_M"] == pytest.approx(0.5)
    assert c["crossing_A"] == pytest.approx(0.0)
    assert c["crossing_qz"] == pytest.approx(0.0)
    assert c["crossing_any"] == pytest.approx(0.5)
    qz_bad = np.array([[0.0, 2.0, 1.0, 3.0, 4.0], [0.0, 1.0, 2.0, 3.0, 4.0]])
    assert kline_coherence(qM, qA, qz_bad, np.ones(2), LEVELS)["crossing_qz"] == pytest.approx(0.5)


def test_kline_coherence_validation():
    q = np.zeros((2, 5))
    with pytest.raises(ValueError):
        kline_coherence(q, q, q, np.array([1.0, 0.0]), LEVELS)
    with pytest.raises(ValueError):
        kline_coherence(q, q, q[:1], np.ones(2), LEVELS)


# ---------------------------------------------------------------------------
# pit_marginal / pit_correlation
# ---------------------------------------------------------------------------


def test_pit_marginal_exact_hand_example():
    q = np.tile([1.0, 2.0, 3.0, 4.0, 5.0], (5, 1))
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])  # PIT == levels -> uniform over 5 bins
    s = pit_marginal(y, q, LEVELS, n_bins=5)
    assert s["n"] == 5
    assert s["hist"] == pytest.approx([0.2, 0.2, 0.2, 0.2, 0.2])
    assert s["tv"] == pytest.approx(0.0)
    ks = sps.kstest(np.array(LEVELS), "uniform")
    assert s["ks_stat"] == pytest.approx(float(ks.statistic))
    assert s["ks_p"] == pytest.approx(float(ks.pvalue))
    assert s["share_above_hi"] == pytest.approx(0.0)
    assert s["share_below_lo"] == pytest.approx(0.0)


def test_pit_marginal_detects_too_narrow_forecast():
    q = np.tile([1.0, 2.0, 3.0, 4.0, 5.0], (6, 1))
    y = np.array([0.0, 0.0, 0.0, 6.0, 6.0, 6.0])
    s = pit_marginal(y, q, LEVELS, n_bins=10)
    assert s["share_above_hi"] == pytest.approx(0.5)
    assert s["share_below_lo"] == pytest.approx(0.5)
    # PIT == 0 for half the rows and 1 for the other half: KS D = 0.5, TV = 0.8.
    assert s["ks_stat"] == pytest.approx(0.5)
    assert s["ks_p"] < 0.1
    assert s["tv"] == pytest.approx(0.8)
    assert s["hist"][0] == pytest.approx(0.5)
    assert s["hist"][-1] == pytest.approx(0.5)
    assert sum(s["hist"]) == pytest.approx(1.0)


def test_pit_correlation_comonotone_countermonotone_independent():
    rng = np.random.default_rng(4)
    u = rng.random(4000)
    assert pit_correlation(u, u)["pearson"] == pytest.approx(1.0)
    assert pit_correlation(u, 1.0 - u)["pearson"] == pytest.approx(-1.0)
    assert pit_correlation(u, 1.0 - u)["spearman"] == pytest.approx(-1.0)
    c = pit_correlation(rng.random(4000), rng.random(4000))
    assert abs(c["pearson"]) < 0.06
    assert abs(c["spearman"]) < 0.06
    with pytest.raises(ValueError):
        pit_correlation(u, u[:10])


# ---------------------------------------------------------------------------
# conformal tail corrections
# ---------------------------------------------------------------------------


def test_conformal_tail_factor_exact_order_statistic():
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    q = np.ones(5)
    # Scores [0, 1, 2, 3, 4]; alpha=0.2 -> k = ceil(6 * 0.8) = 5 -> s_(5) = 4 -> f = 5.
    assert conformal_tail_factor(y, q, alpha=0.2) == pytest.approx(5.0)
    # alpha=0.05 -> k = ceil(6 * 0.95) = 6 -> clipped to n, same order statistic.
    assert conformal_tail_factor(y, q, alpha=0.05) == pytest.approx(5.0)
    # A factor < 1 when the bounds are too wide.
    assert conformal_tail_factor(np.full(10, 0.5), np.ones(10), alpha=0.1) == pytest.approx(0.5)


def test_conformal_tail_factor_reaches_target_on_heldout():
    rng = np.random.default_rng(5)
    q_cal = np.full(4000, 0.8)
    ratio_cal = rng.uniform(0.0, 2.0, size=4000)
    f = conformal_tail_factor(q_cal * ratio_cal, q_cal, alpha=0.05)
    assert f == pytest.approx(1.9, abs=0.08)  # Q_0.95 of U(0, 2) is 1.9
    ratio_new = rng.uniform(0.0, 2.0, size=20000)
    cov = float(np.mean(ratio_new * 0.8 <= f * 0.8))
    assert abs(cov - 0.95) <= 0.015


def test_conformal_tail_factor_validation():
    y = np.array([1.0, 2.0])
    with pytest.raises(ValueError):
        conformal_tail_factor(y, np.array([1.0, 0.0]))  # q_hi must be > 0
    with pytest.raises(ValueError):
        conformal_tail_factor(y, np.array([1.0]))
    with pytest.raises(ValueError):
        conformal_tail_factor(np.array([]), np.array([]))
    with pytest.raises(ValueError):
        conformal_tail_factor(y, np.ones(2), alpha=0.0)
    with pytest.raises(ValueError):
        conformal_tail_factor(np.array([1.0, np.nan]), np.ones(2))


def test_conformal_scaled_shift_normal_and_exact():
    rng = np.random.default_rng(6)
    n = 5000
    q = np.full(n, 0.5)
    scale = np.full(n, 0.1)
    y = q + scale * rng.standard_normal(n)
    c = conformal_scaled_shift(y, q, scale, alpha=0.05)
    # The score is dimensionless: c ~ Q_0.95(N(0, 1)); the bound moves by c * scale.
    assert c == pytest.approx(1.6449, abs=0.15)
    cov = float(np.mean(rng.standard_normal(20000) <= c))
    assert abs(cov - 0.95) <= 0.015

    # Exact order statistic: scores (y - q)/scale = [0, 1, 2, 3, 4].
    y_small = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    assert conformal_scaled_shift(y_small, np.zeros(5), np.ones(5), alpha=0.2) == pytest.approx(4.0)
    # Negative shift when the bounds are too wide.
    assert conformal_scaled_shift(np.full(20, -1.0), np.zeros(20), np.ones(20), alpha=0.1) == pytest.approx(-1.0)


def test_conformal_scaled_shift_validation():
    y = np.ones(3)
    with pytest.raises(ValueError):
        conformal_scaled_shift(y, y, np.zeros(3))
    with pytest.raises(ValueError):
        conformal_scaled_shift(y, y[:2], y)
    with pytest.raises(ValueError):
        conformal_scaled_shift(y, y, y, alpha=1.0)


# ---------------------------------------------------------------------------
# envelope_metrics
# ---------------------------------------------------------------------------


def _perfect_envelope():
    M = np.array([0.5, 1.0, 0.2, 0.8])
    A = np.array([0.3, 0.4, 0.9, 0.1])
    r = np.array([0.2, -0.1, -0.7, 0.7])
    qM = np.tile(M[:, None], (1, 5))
    qA = np.tile(A[:, None], (1, 5))
    qz = np.zeros((4, 5))
    return M, A, r, qM, qA, qz


def test_envelope_metrics_perfect_forecast():
    M, A, r, qM, qA, qz = _perfect_envelope()
    out = envelope_metrics(M, A, r, qM, qA, qz, np.ones(4), LEVELS)
    assert out["n"] == 4
    assert set(out["energy"]) == {"independent", "countermonotone", "comonotone"}
    assert out["energy"]["independent"] == pytest.approx(0.0, abs=1e-12)
    assert out["energy"]["countermonotone"] == pytest.approx(0.0, abs=1e-12)
    assert out["energy"]["comonotone"] == pytest.approx(0.0, abs=1e-12)
    assert out["crps_range"]["independent"] == pytest.approx(0.0, abs=1e-12)
    assert out["crps_range"]["countermonotone"] == pytest.approx(0.0, abs=1e-12)
    assert out["joint"]["joint_95_95"] == pytest.approx(1.0)
    assert out["joint"]["exceed_both_95"] == pytest.approx(0.0)
    assert out["joint_base"] is None
    assert out["coherence"]["any_violation"] == pytest.approx(0.0)
    assert out["coherence"]["crossing_any"] == pytest.approx(0.0)
    assert set(out["pit"]) == {"M", "A", "corr"}


def test_envelope_metrics_matches_manual_samples_and_baseline_gains():
    rng = np.random.default_rng(7)
    n = 60
    M = rng.gamma(2.0, 0.5, size=n)
    A = rng.gamma(2.0, 0.5, size=n)
    r = rng.normal(scale=0.3, size=n)
    qM = np.sort(rng.gamma(2.0, 0.5, size=(n, 5)), axis=1) * 0.6
    qA = np.sort(rng.gamma(2.0, 0.5, size=(n, 5)), axis=1) * 0.7
    qz = np.tile(np.array([-1.6, -0.7, 0.0, 0.7, 1.6]), (n, 1))
    scale = rng.uniform(0.5, 1.5, size=n)
    base_qM = np.tile(np.array([0.0, 0.5, 1.0, 1.6, 2.6]), (n, 1))
    base_qA = np.tile(np.array([0.0, 0.5, 1.0, 1.6, 2.6]), (n, 1))

    out = envelope_metrics(M, A, r, qM, qA, qz, scale, LEVELS, base_qM=base_qM, base_qA=base_qA)

    sm = quantile_samples(qM, LEVELS, coupling_uniforms(32, "marginal"), clip_min=0.0)
    sa = quantile_samples(qA, LEVELS, coupling_uniforms(32, "independent"), clip_min=0.0)
    assert out["energy"]["independent"] == pytest.approx(float(energy_score(M, A, sm, sa).mean()))
    assert out["crps_range"]["independent"] == pytest.approx(float(crps_rows(M + A, sm + sa).mean()))
    assert out["joint_base"] is not None
    assert out["energy"]["base"] > 0.0
    assert out["energy"]["independent"] == pytest.approx(out["energy"]["base"] * (1.0 - out["energy"]["gain_vs_base"]))
    assert out["crps_range"]["base"] > 0.0
    assert out["crps_range"]["countermonotone"] == pytest.approx(
        out["crps_range"]["base"] * (1.0 - out["crps_range"]["gain_counter_vs_base"])
    )
    assert out["joint"]["joint_95_95"] <= out["joint"]["upper_comonotone_95"] + 1e-12
    assert -1.0 <= out["pit"]["corr"]["pearson"] <= 1.0


def test_envelope_metrics_validation():
    M, A, r, qM, qA, qz = _perfect_envelope()
    with pytest.raises(ValueError):
        envelope_metrics(M, A[:3], r, qM, qA, qz, np.ones(4), LEVELS)
    with pytest.raises(ValueError):
        envelope_metrics(M, A, r, qM[:, :4], qA, qz, np.ones(4), LEVELS)
    with pytest.raises(ValueError):
        envelope_metrics(M, A, r, qM, qA, qz, np.array([1.0, 1.0, 0.0, 1.0]), LEVELS)
    with pytest.raises(ValueError):
        envelope_metrics(M, A, r, qM, qA, qz, np.ones(4), LEVELS, base_qM=qM[:2], base_qA=qA)
