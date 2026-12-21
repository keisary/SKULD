"""Tests for skuld.metrics."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats as sps

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from skuld.metrics import (  # noqa: E402
    block_bootstrap_ci,
    brier,
    coverage,
    crps_from_quantiles,
    crps_from_samples,
    crps_rows_from_quantiles,
    deflated_sharpe_ratio,
    dm_test,
    ece,
    log_loss_metric,
    pinball,
    pit_values,
    psr,
    roc_auc,
)

# ---------------------------------------------------------------------------
# pinball
# ---------------------------------------------------------------------------


def test_pinball_median_equals_half_mae():
    rng = np.random.default_rng(0)
    y = rng.normal(size=250)
    q = rng.normal(size=250)
    assert pinball(y, q, 0.5) == pytest.approx(0.5 * np.mean(np.abs(y - q)))


def test_pinball_formula_and_limits():
    rng = np.random.default_rng(1)
    y = rng.normal(size=100)
    q = rng.normal(size=100)
    alpha = 0.3
    diff = y - q
    expected = np.mean(np.maximum(alpha * diff, (alpha - 1.0) * diff))
    assert pinball(y, q, alpha) == pytest.approx(expected)
    assert pinball(np.array([1.0]), np.array([1.0]), 0.7) == 0.0
    assert pinball(y, q, alpha) >= 0.0


def test_pinball_optimal_constant_is_empirical_quantile():
    rng = np.random.default_rng(2)
    y = rng.exponential(scale=2.0, size=1000)
    alpha = 0.9
    q90 = float(np.quantile(y, alpha))
    q50 = float(np.quantile(y, 0.5))
    loss_at_q90 = pinball(y, q90, alpha)
    assert loss_at_q90 < pinball(y, q50, alpha)
    assert loss_at_q90 < pinball(y, q50 + 1.0, alpha)
    assert loss_at_q90 < pinball(y, q50 - 1.0, alpha)
    assert loss_at_q90 < pinball(y, q90 + 0.5, alpha)
    assert loss_at_q90 < pinball(y, q90 - 0.5, alpha)


# ---------------------------------------------------------------------------
# CRPS
# ---------------------------------------------------------------------------


def test_crps_point_mass_equals_mae():
    rng = np.random.default_rng(3)
    y = rng.normal(size=60)
    f = rng.normal(size=60)
    mae = float(np.mean(np.abs(y - f)))
    assert crps_from_samples(y, f) == pytest.approx(mae)
    assert crps_from_samples(y, f.reshape(1, -1)) == pytest.approx(mae)
    assert crps_from_samples(y, f.reshape(-1, 1)) == pytest.approx(mae)
    assert crps_from_samples(y[0], np.full(5, f[0])) == pytest.approx(abs(y[0] - f[0]))
    assert crps_from_samples(y, y) == pytest.approx(0.0, abs=1e-14)


def test_crps_known_symmetric_small_case():
    # y = 0, samples {-1, 0, 1}: E|X-y| = 2/3, E|X-X'| = 8/9 -> CRPS = 2/9.
    got = crps_from_samples(np.array([0.0]), np.array([-1.0, 0.0, 1.0]))
    assert got == pytest.approx(2.0 / 9.0, rel=1e-12)


def test_crps_brute_force_and_both_orientations():
    rng = np.random.default_rng(4)
    n_obs, k = 5, 6
    y = rng.normal(size=n_obs)
    samples = rng.normal(size=(n_obs, k))  # (N, K), brief convention
    expected = 0.0
    for i in range(n_obs):
        xi = samples[i]
        e_xy = np.mean(np.abs(xi - y[i]))
        e_xx = np.mean(np.abs(xi[:, None] - xi[None, :]))
        expected += e_xy - 0.5 * e_xx
    expected /= n_obs
    assert crps_from_samples(y, samples) == pytest.approx(expected, rel=1e-12)
    assert crps_from_samples(y, samples.T) == pytest.approx(expected, rel=1e-12)  # (K, N)
    perm = rng.permutation(k)
    assert crps_from_samples(y, samples[:, perm]) == pytest.approx(expected, rel=1e-12)


# ---------------------------------------------------------------------------
# exact CRPS from a quantile grid
# ---------------------------------------------------------------------------

LEVELS5 = [0.05, 0.25, 0.5, 0.75, 0.95]


def test_crps_from_quantiles_uniform_toy_five_levels():
    # q(tau) = tau is the exact U(0,1) quantile function and the 5-knot grid is exact.
    # CRPS(U(0,1), y) = (y^3 + (1-y)^3) / 3 for y in [0, 1].
    q = np.array(LEVELS5)
    for y in (0.0, 0.2, 0.5, 0.9, 1.0):
        expected = (y**3 + (1.0 - y) ** 3) / 3.0
        assert crps_from_quantiles([y], q, LEVELS5) == pytest.approx(expected, rel=1e-12)
    assert crps_from_quantiles([0.5], q, LEVELS5) == pytest.approx(1.0 / 12.0, rel=1e-12)


def test_crps_from_quantiles_point_mass_equals_mae():
    q = np.full(5, 1.0)
    assert crps_from_quantiles([2.5], q, LEVELS5) == pytest.approx(1.5, rel=1e-12)
    assert crps_from_quantiles([-1.0], q, LEVELS5) == pytest.approx(2.0, rel=1e-12)
    assert crps_from_quantiles([1.0], q, LEVELS5) == pytest.approx(0.0, abs=1e-15)


def test_crps_from_quantiles_matches_analytic_gaussian():
    rng = np.random.default_rng(0)
    y = rng.normal(size=300)
    lv = np.linspace(0.001, 0.999, 999)
    Q = np.tile(sps.norm.ppf(lv), (len(y), 1))
    got = crps_from_quantiles(y, Q, lv)
    # CRPS(N(0,1), y) = 2*phi(y) + y*(2*Phi(y)-1) - 1/sqrt(pi).
    expected = float(np.mean(2.0 * sps.norm.pdf(y) + y * (2.0 * sps.norm.cdf(y) - 1.0) - 1.0 / np.sqrt(np.pi)))
    assert got == pytest.approx(expected, rel=1e-5)


def test_crps_from_quantiles_matches_samples_on_fine_grid():
    rng = np.random.default_rng(1)
    big = rng.standard_t(5, size=20000)
    y = rng.standard_t(5, size=200)
    lv = np.linspace(0.005, 0.995, 199)
    Q = np.tile(np.quantile(big, lv), (len(y), 1))
    from_q = crps_from_quantiles(y, Q, lv)
    from_s = crps_from_samples(y, big[:, None] * np.ones((1, len(y))))
    assert from_q == pytest.approx(from_s, rel=1e-4)


def test_crps_rows_from_quantiles_shapes_and_monotonicity():
    rng = np.random.default_rng(2)
    Q = np.sort(rng.normal(size=(40, 5)), axis=1)
    y = rng.normal(size=40)
    rows = crps_rows_from_quantiles(y, Q, LEVELS5)
    assert rows.shape == (40,)
    assert np.all(rows >= 0.0)
    assert float(rows.mean()) == pytest.approx(crps_from_quantiles(y, Q, LEVELS5), rel=1e-12)
    # A 1-D q is a single forecast row; a single y gives the same per-row value.
    one = crps_rows_from_quantiles(np.array([y[0]]), Q[0], LEVELS5)
    assert one.shape == (1,)
    assert one[0] == pytest.approx(rows[0], rel=1e-12)
    # Quantile crossings are removed by a cumulative maximum.
    bad = Q.copy()
    bad[:, 2] = bad[:, 0] - 1.0
    fixed = np.maximum.accumulate(bad, axis=1)
    assert np.allclose(crps_rows_from_quantiles(y, bad, LEVELS5), crps_rows_from_quantiles(y, fixed, LEVELS5))
    # Widening a too-narrow well-calibrated forecast lowers CRPS on its own draws.
    z = sps.norm.ppf(LEVELS5)
    yy = rng.normal(size=5000)
    narrow = np.tile(0.5 * z, (len(yy), 1))
    wide = np.tile(1.0 * z, (len(yy), 1))
    assert crps_from_quantiles(yy, wide, LEVELS5) < crps_from_quantiles(yy, narrow, LEVELS5)


def test_crps_from_quantiles_tail_options_and_validation():
    q = np.array([[1.0, 2.0, 3.0, 4.0, 5.0]])
    lin = crps_from_quantiles([-10.0], q, LEVELS5, tail="linear")
    flat = crps_from_quantiles([-10.0], q, LEVELS5, tail="flat")
    assert lin > 0.0 and flat > 0.0
    assert lin < flat  # linear tails pull the lower end closer to y than a flat q05
    with pytest.raises(ValueError):
        crps_from_quantiles([0.0], q, [0.05, 0.05, 0.5, 0.75, 0.95])
    with pytest.raises(ValueError):
        crps_from_quantiles([0.0], q, [0.0, 0.25, 0.5, 0.75, 0.95])
    with pytest.raises(ValueError):
        crps_from_quantiles([0.0], q[:, :4], LEVELS5)
    with pytest.raises(ValueError):
        crps_from_quantiles([0.0, 1.0], q, LEVELS5)
    with pytest.raises(ValueError):
        crps_from_quantiles([0.0], q, LEVELS5, tail="cubic")
    bad = q.copy()
    bad[0, 2] = np.nan
    with pytest.raises(ValueError):
        crps_from_quantiles([0.0], bad, LEVELS5)


# ---------------------------------------------------------------------------
# coverage and PIT
# ---------------------------------------------------------------------------


def test_coverage_basic_and_inclusive_endpoints():
    y = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    assert coverage(y, 1.0, 3.0) == pytest.approx(3.0 / 5.0)
    assert coverage(y, 0.5, 0.5) == 0.0
    assert coverage(y, 10.0, 20.0) == 0.0
    assert coverage(y, 0.0, 4.0) == 1.0
    assert coverage(np.array([1.0, 2.0]), 1.0, 2.0) == 1.0
    assert isinstance(coverage(y, 1.0, 3.0), float)


def test_pit_values_brute_and_strict_inequality():
    y = np.array([1.0, 2.0, 3.0])
    samples = np.array([[0.5, 1.5, 2.5], [1.5, 2.5, 3.5]])  # (K, N)
    got = pit_values(y, samples)
    assert got.shape == (3,)
    assert np.allclose(got, np.array([0.5, 0.5, 0.5]))
    assert np.allclose(pit_values(y, samples.T), got)  # (N, K)
    # A sample exactly equal to y does not count (strictly below).
    assert pit_values(np.array([1.0]), np.array([[1.0], [0.0]]))[0] == pytest.approx(0.5)
    assert np.all((got >= 0.0) & (got <= 1.0))


def test_pit_uniform_ish_for_well_specified_gaussian():
    rng = np.random.default_rng(123)
    n_obs, k = 1500, 100
    y = rng.normal(size=n_obs)
    samples = rng.normal(size=(k, n_obs))
    pit = pit_values(y, samples)
    assert pit.shape == (n_obs,)
    assert 0.4 <= pit.mean() <= 0.6
    assert 0.15 <= pit.std() <= 0.4


# ---------------------------------------------------------------------------
# brier / log loss / ECE
# ---------------------------------------------------------------------------


def test_binary_metrics_perfect_prediction():
    y = np.array([0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0])
    assert brier(y, y) == 0.0
    assert log_loss_metric(y, y) == pytest.approx(0.0, abs=1e-9)
    assert ece(y, y) == pytest.approx(0.0, abs=1e-12)


def test_binary_metrics_known_values():
    y = np.array([1.0, 0.0])
    p = np.array([0.8, 0.3])
    assert brier(y, p) == pytest.approx(0.065)
    assert log_loss_metric(y, p) == pytest.approx(-(math.log(0.8) + math.log(0.7)) / 2.0)
    assert ece(y, p, n_bins=10) == pytest.approx(0.25)


def test_binary_metrics_symmetry_and_clipping():
    rng = np.random.default_rng(5)
    y = rng.integers(0, 2, size=300).astype(float)
    p = rng.uniform(0.01, 0.99, size=300)
    assert brier(y, p) == pytest.approx(brier(1.0 - y, 1.0 - p))
    assert log_loss_metric(y, p) == pytest.approx(log_loss_metric(1.0 - y, 1.0 - p))
    assert ece(y, p) == pytest.approx(ece(1.0 - y, 1.0 - p))
    # Clipping keeps wrong confident predictions finite.
    ll = log_loss_metric(np.array([1.0, 0.0]), np.array([0.0, 1.0]))
    assert np.isfinite(ll)
    assert ll == pytest.approx(-math.log(1e-12))
    # Bin endpoints are assigned to the first / last bin.
    assert ece(np.array([1.0]), np.array([1.0])) == pytest.approx(0.0)
    assert ece(np.array([0.0]), np.array([0.0])) == pytest.approx(0.0)
    assert 0.0 <= ece(y, p) <= 1.0


# ---------------------------------------------------------------------------
# Diebold-Mariano
# ---------------------------------------------------------------------------


def test_dm_identical_losses():
    rng = np.random.default_rng(6)
    a = rng.normal(size=100)
    stat, p_value = dm_test(a, a.copy())
    assert stat == 0.0
    assert p_value == 1.0


def test_dm_shifted_losses_sign_and_significance():
    rng = np.random.default_rng(7)
    n = 500
    loss_b = rng.uniform(0.1, 1.0, size=n)
    loss_a = loss_b + 0.05  # loss_a is worse -> positive statistic
    stat, p_value = dm_test(loss_a, loss_b)
    assert stat > 0.0
    assert p_value < 0.05
    # Mirrored: loss_b worse -> negative statistic, same p-value.
    stat_neg, p_neg = dm_test(loss_b, loss_a)
    assert stat_neg < 0.0
    assert p_neg < 0.05
    assert stat == pytest.approx(-stat_neg)
    assert p_value == pytest.approx(p_neg)
    # Noisy shift also yields a large positive statistic.
    noisy_a = loss_b + 0.05 + rng.normal(0.0, 0.01, size=n)
    stat_noisy, p_noisy = dm_test(noisy_a, loss_b)
    assert stat_noisy > 0.0
    assert p_noisy < 0.05


def test_dm_symmetry_random_losses():
    rng = np.random.default_rng(8)
    a = rng.normal(0.0, 1.0, size=200) ** 2
    b = rng.normal(0.0, 1.0, size=200) ** 2
    s_ab, p_ab = dm_test(a, b)
    s_ba, p_ba = dm_test(b, a)
    assert s_ab == pytest.approx(-s_ba)
    assert p_ab == pytest.approx(p_ba)
    assert 0.0 <= p_ab <= 1.0


def test_dm_newey_west_variance_matches_manual_formula():
    rng = np.random.default_rng(9)
    n = 150
    a = rng.normal(size=n) ** 2
    b = rng.normal(size=n) ** 2 + 0.05
    h = 5
    lag = h - 1
    stat, p_value = dm_test(a, b, h=h)
    d = a - b
    dc = d - d.mean()
    var = np.mean(dc * dc)
    for k in range(1, lag + 1):
        var += 2.0 * (1.0 - k / (lag + 1.0)) * np.sum(dc[k:] * dc[:-k]) / n
    expected_stat = d.mean() / math.sqrt(var / n)
    expected_p = 2.0 * sps.norm.sf(abs(expected_stat))
    assert stat == pytest.approx(expected_stat, rel=1e-12)
    assert p_value == pytest.approx(expected_p, rel=1e-12)


# ---------------------------------------------------------------------------
# PSR / DSR
# ---------------------------------------------------------------------------


def test_psr_positive_sharpe_is_high():
    rng = np.random.default_rng(10)
    r = rng.normal(0.01, 0.01, size=250)
    value = psr(r)
    assert 0.9 <= value <= 1.0
    assert psr(r, sr_bench=0.5) < value
    assert psr(r, sr_bench=2.0) < psr(r, sr_bench=0.5)


def test_psr_degenerate_cases():
    assert psr(np.ones(50)) == 0.0
    assert psr(np.full(50, 0.1)) == 0.0
    assert psr(np.array([0.01, 0.02])) == 0.0  # n < 3
    assert psr(np.zeros(2)) == 0.0


def test_psr_matches_manual_formula():
    rng = np.random.default_rng(11)
    r = rng.normal(0.005, 0.01, size=100)
    sr = r.mean() / r.std(ddof=1)
    g3 = sps.skew(r)
    g4 = sps.kurtosis(r, fisher=False)
    bench = 0.2
    expected = sps.norm.cdf((sr - bench) * math.sqrt(99.0) / math.sqrt(1.0 - g3 * sr + (g4 - 1.0) / 4.0 * sr**2))
    assert psr(r, sr_bench=bench) == pytest.approx(expected)


def test_deflated_sharpe_decreases_with_n_trials():
    rng = np.random.default_rng(12)
    r = rng.normal(0.005, 0.01, size=60)
    trials = [1, 2, 5, 10, 25, 100, 1000]
    values = [deflated_sharpe_ratio(r, n) for n in trials]
    assert values[0] == pytest.approx(psr(r))
    for previous, current in zip(values, values[1:]):
        assert current < previous
    assert all(0.0 <= v <= 1.0 for v in values)
    assert deflated_sharpe_ratio(r, 10) <= psr(r)


def test_deflated_sharpe_matches_definition():
    rng = np.random.default_rng(13)
    r = rng.normal(0.005, 0.01, size=100)
    n_trials = 20
    gamma = 0.5772
    expected_max = math.sqrt(1.0 / 99.0) * (
        (1.0 - gamma) * sps.norm.ppf(1.0 - 1.0 / n_trials)
        + gamma * sps.norm.ppf(1.0 - 1.0 / (n_trials * math.e))
    )
    assert deflated_sharpe_ratio(r, n_trials) == pytest.approx(psr(r, sr_bench=expected_max))
    assert deflated_sharpe_ratio(r, 1) == pytest.approx(psr(r))
    assert deflated_sharpe_ratio(np.array([0.01, 0.02]), 10) == 0.0


def test_deflated_sharpe_with_empirical_sr_sd():
    rng = np.random.default_rng(16)
    r = rng.normal(0.005, 0.01, size=600)
    n_trials = 175
    sr_sd = 0.0454  # > iid null sqrt(1/599) = 0.0409
    gamma = 0.5772
    expected_max = sr_sd * (
        (1.0 - gamma) * sps.norm.ppf(1.0 - 1.0 / n_trials)
        + gamma * sps.norm.ppf(1.0 - 1.0 / (n_trials * math.e))
    )
    got = deflated_sharpe_ratio(r, n_trials, sr_sd=sr_sd)
    assert got == pytest.approx(psr(r, sr_bench=expected_max))
    # empirical sd > iid null sd here -> stricter benchmark -> lower DSR
    assert got < deflated_sharpe_ratio(r, n_trials)
    assert deflated_sharpe_ratio(r, 1, sr_sd=sr_sd) == pytest.approx(psr(r))


# ---------------------------------------------------------------------------
# block bootstrap CI
# ---------------------------------------------------------------------------


def test_block_bootstrap_ci_seeded_determinism_and_mean():
    rng = np.random.default_rng(14)
    x = rng.normal(10.0, 2.0, size=300)
    ci1 = block_bootstrap_ci(x, block=20, n=2000, seed=0)
    ci2 = block_bootstrap_ci(x, block=20, n=2000, seed=0)
    assert ci1 == ci2
    lo, hi = ci1
    assert lo < hi
    assert lo <= np.mean(x) <= hi
    ci3 = block_bootstrap_ci(x, block=20, n=2000, seed=1)
    assert ci3 != ci1


def test_block_bootstrap_ci_custom_stat_and_ordering():
    rng = np.random.default_rng(15)
    x = rng.normal(0.0, 1.0, size=200)
    lo, hi = block_bootstrap_ci(x, stat=np.median, block=10, n=500, seed=0)
    assert lo < hi
    assert lo <= np.median(x) <= hi


def test_roc_auc_rank_based_with_ties():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.4, 0.35, 0.8])
    assert roc_auc(y, p) == pytest.approx(0.75)
    assert roc_auc(y, np.full(4, 0.5)) == pytest.approx(0.5)
    assert roc_auc(y, 1.0 - p) == pytest.approx(0.25)
    assert math.isnan(roc_auc(np.ones(4), p))
