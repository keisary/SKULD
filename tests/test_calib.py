"""Tests for skuld.calib."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats as sps

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from skuld.calib import (
    apply_pit_map,
    apply_scale,
    conformal_interval,
    pit_from_quantiles,
    pit_map_calibrator,
    pit_summary,
    scale_calibrator,
)
from skuld.metrics import crps_from_quantiles, pinball

LEVELS = [0.05, 0.25, 0.5, 0.75, 0.95]
Q_GRID = np.array([[1.0, 2.0, 3.0, 4.0, 5.0]])


# ---------------------------------------------------------------------------
# pit_from_quantiles / pit_summary
# ---------------------------------------------------------------------------


def test_pit_exact_on_forecast_quantiles():
    q = np.tile([1.0, 2.0, 3.0, 4.0, 5.0], (5, 1))
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    pit = pit_from_quantiles(y, q, LEVELS)
    assert np.allclose(pit, LEVELS)


def test_pit_tail_extrapolation_and_clipping():
    levels = [0.05, 0.25, 0.5, 0.75, 0.95]
    q = np.array([[0.0, 2.0, 4.0, 6.0, 8.0]])
    # Linear extrapolation with the end-segment slope (0.2 level per 2 units = 0.1/unit).
    pit = pit_from_quantiles(np.array([-0.1]), q, levels)
    assert pit[0] == pytest.approx(0.04)
    pit = pit_from_quantiles(np.array([8.1]), q, levels)
    assert pit[0] == pytest.approx(0.96)
    # Far outside the outermost quantiles the PIT saturates at 0 and 1.
    pit = pit_from_quantiles(np.array([-100.0, 100.0]), np.repeat(q, 2, axis=0), levels)
    assert np.allclose(pit, [0.0, 1.0])


def test_pit_summary_exact_hand_example():
    q = np.tile([1.0, 2.0, 3.0, 4.0, 5.0], (5, 1))
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    s = pit_summary(y, q, LEVELS, n_bins=5)

    assert s["n"] == 5
    assert s["levels"] == LEVELS
    # PIT equals [.05, .25, .5, .75, .95] -> uniform over the 5 bins.
    assert s["pit_hist"] == pytest.approx([0.2, 0.2, 0.2, 0.2, 0.2])
    assert s["pit_deviation"] == pytest.approx(0.0, abs=1e-12)
    assert s["pit_max_bin_deviation"] == pytest.approx(0.0, abs=1e-12)

    # Coverage of every symmetric interval.
    c90 = s["coverage"]["0.05-0.95"]
    assert c90["nominal"] == pytest.approx(0.90)
    assert c90["empirical"] == pytest.approx(1.0)
    assert c90["gap"] == pytest.approx(0.1)
    # [q25, q75] = [2, 4] contains y = 2, 3, 4 -> 3/5.
    c50 = s["coverage"]["0.25-0.75"]
    assert c50["nominal"] == pytest.approx(0.5)
    assert c50["empirical"] == pytest.approx(0.6)
    assert c50["gap"] == pytest.approx(0.1)

    # Pinball per level against the direct definition.
    for k, lv in enumerate(LEVELS):
        label = f"q{round(lv * 100):02d}"
        direct = float(np.mean([pinball(y, q[:, k], lv)]))
        assert s["pinball"][label] == pytest.approx(direct)
    assert s["mean_pinball"] == pytest.approx(np.mean(list(s["pinball"].values())))

    # KS equals scipy's test of the PIT values against Uniform(0, 1).
    ks = sps.kstest(np.array(LEVELS), "uniform")
    assert s["ks_stat"] == pytest.approx(float(ks.statistic))
    assert s["ks_p"] == pytest.approx(float(ks.pvalue))


def test_pit_summary_concentrated_pit_histogram():
    q = np.tile([1.0, 2.0, 3.0, 4.0, 5.0], (4, 1))
    y = np.full(4, 3.0)  # PIT == 0.5 everywhere
    s = pit_summary(y, q, LEVELS, n_bins=10)
    assert s["pit_hist"][5] == pytest.approx(1.0)
    assert sum(s["pit_hist"]) == pytest.approx(1.0)
    # 0.5 * (|1 - 0.1| + 9 * |0 - 0.1|) = 0.9
    assert s["pit_deviation"] == pytest.approx(0.9)
    assert s["pit_max_bin_deviation"] == pytest.approx(0.9)
    assert s["coverage"]["0.05-0.95"]["empirical"] == pytest.approx(1.0)
    assert s["coverage"]["0.25-0.75"]["empirical"] == pytest.approx(1.0)
    assert s["ks_stat"] == pytest.approx(0.5)
    assert s["ks_p"] == pytest.approx(float(sps.kstest(np.full(4, 0.5), "uniform").pvalue))


def test_pit_summary_single_row_input():
    s = pit_summary(np.array([3.0]), Q_GRID, LEVELS, n_bins=5)
    assert s["n"] == 1
    assert s["pit_hist"][2] == pytest.approx(1.0)
    assert s["coverage"]["0.05-0.95"]["empirical"] == pytest.approx(1.0)


def test_pit_summary_interpolates_median_when_absent():
    levels = [0.1, 0.25, 0.75, 0.9]  # no 0.5 level
    q = np.tile([1.0, 2.0, 4.0, 5.0], (4, 1))
    y = np.array([1.0, 2.0, 4.0, 5.0])
    s = pit_summary(y, q, levels, n_bins=4)
    assert "0.10-0.90" in s["coverage"]
    assert "0.25-0.75" in s["coverage"]
    assert s["coverage"]["0.25-0.75"]["empirical"] == pytest.approx(0.5)
    assert np.allclose(pit_from_quantiles(y, q, levels), levels)

    # scale_calibrator uses the linearly interpolated median (3.0 here) when 0.5 is absent.
    q1 = np.array([[0.0, 2.0, 4.0, 6.0]])
    out = apply_scale(q1, levels, 2.0)
    assert np.allclose(out, [[-3.0, 1.0, 5.0, 9.0]])  # 3 + 2 * (q - 3)


# ---------------------------------------------------------------------------
# scale_calibrator / apply_scale
# ---------------------------------------------------------------------------


def _synthetic_misscaled(seed: int = 0, n: int = 5000, true_scale: float = 2.0):
    rng = np.random.default_rng(seed)
    z = sps.norm.ppf(LEVELS)
    y = 5.0 + true_scale * rng.standard_normal(n)
    q = 5.0 + z[None, :] * np.ones((n, 1))  # forecast too narrow by factor true_scale
    return y, q


def test_scale_calibrator_recovers_true_scale_and_reduces_pinball():
    y, q = _synthetic_misscaled(seed=0)
    s = scale_calibrator(q, LEVELS, y)
    assert s > 0.0
    assert s == pytest.approx(2.0, abs=0.08)
    # Deterministic.
    assert scale_calibrator(q, LEVELS, y) == s

    def mean_pinball(qq: np.ndarray) -> float:
        return float(np.mean([pinball(y, qq[:, k], lv) for k, lv in enumerate(LEVELS)]))

    before = mean_pinball(q)
    after = mean_pinball(apply_scale(q, LEVELS, s))
    assert after < before
    # No grid scalar beats the fitted one by more than numerical noise.
    for alt in (0.5, 0.75, 1.0, 1.25, 1.5, 2.5, 3.0):
        assert after <= mean_pinball(apply_scale(q, LEVELS, alt)) + 1e-12


def test_scale_calibrator_shrinks_when_forecast_too_wide():
    rng = np.random.default_rng(3)
    z = sps.norm.ppf(LEVELS)
    y = rng.standard_normal(4000)
    q = 3.0 * z[None, :] * np.ones((len(y), 1))  # 3x too wide
    s = scale_calibrator(q, LEVELS, y)
    assert s == pytest.approx(1.0 / 3.0, abs=0.04)
    assert s < 1.0


def test_scale_calibrator_handles_positive_support_quantiles():
    rng = np.random.default_rng(4)
    y = rng.gamma(shape=2.0, scale=1.0, size=4000)
    q = np.column_stack([np.quantile(y, lv) * np.ones(len(y)) for lv in LEVELS])
    s = scale_calibrator(q, LEVELS, y)
    assert s == pytest.approx(1.0, abs=0.1)
    assert np.all(apply_scale(q, LEVELS, s) > 0.0)


def test_scale_calibrator_deterministic_and_bounded():
    y, q = _synthetic_misscaled(seed=5, true_scale=4.0)
    s = scale_calibrator(q, LEVELS, y, s_min=0.5, s_max=2.0)
    assert s == pytest.approx(2.0, abs=0.05)
    assert 0.5 <= s <= 2.0


def test_apply_scale_monotonic_and_median_fixed():
    rng = np.random.default_rng(6)
    base = np.sort(rng.normal(size=(200, len(LEVELS))), axis=1)
    base = base - base[:, [2]] + 1.5  # every row has median 1.5 and stays sorted
    for s in (0.3, 0.7, 1.0, 1.7, 2.7):
        out = apply_scale(base, LEVELS, s)
        assert np.all(np.diff(out, axis=1) >= -1e-15)
        assert np.allclose(out[:, 2], base[:, 2])  # median fixed
        if s > 1.0:
            assert np.all(out[:, 0] <= base[:, 0] + 1e-15)
            assert np.all(out[:, 4] >= base[:, 4] - 1e-15)
    assert np.allclose(apply_scale(base, LEVELS, 1.0), base)
    # 1-D input stays 1-D.
    one = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    out1 = apply_scale(one, LEVELS, 2.0)
    assert out1.shape == (5,)
    assert np.allclose(out1, 3.0 + 2.0 * (one - 3.0))


# ---------------------------------------------------------------------------
# conformal_interval
# ---------------------------------------------------------------------------


def test_conformal_interval_symmetric_reaches_target_on_heldout():
    rng = np.random.default_rng(7)
    y_cal = rng.standard_normal(20000)
    y_test = rng.standard_normal(30000)
    lo_cal, hi_cal = np.full(len(y_cal), -0.5), np.full(len(y_cal), 0.5)
    c_lo, c_hi = conformal_interval(lo_cal, hi_cal, y_cal, target=0.90)
    assert c_lo == c_hi
    # Calibration coverage >= target (finite-sample split-conformal guarantee).
    cal_cov = float(np.mean((y_cal >= lo_cal - c_lo) & (y_cal <= hi_cal + c_hi)))
    assert cal_cov >= 0.90 - 1e-12
    # Held-out coverage should sit near 0.90 (expected c ~ 1.645 - 0.5).
    test_cov = float(np.mean((y_test >= -0.5 - c_lo) & (y_test <= 0.5 + c_hi)))
    assert abs(test_cov - 0.90) <= 0.012
    assert c_lo == pytest.approx(1.145, abs=0.12)


def test_conformal_interval_no_correction_when_already_calibrated():
    rng = np.random.default_rng(8)
    y = rng.standard_normal(5000)
    z = float(sps.norm.ppf(0.95))
    lo, hi = np.full(len(y), -z), np.full(len(y), z)
    c_lo, c_hi = conformal_interval(lo, hi, y, target=0.90)
    assert abs(c_lo) < 0.08
    assert abs(c_hi) < 0.08


def test_conformal_interval_asymmetric_reaches_target_on_heldout():
    rng = np.random.default_rng(9)
    y_cal = rng.exponential(1.0, size=20000)
    y_test = rng.exponential(1.0, size=30000)
    lo_cal = np.full(len(y_cal), -1.0)
    hi_cal = np.full(len(y_cal), 1.5)  # upper bound too tight for an exponential
    c_lo, c_hi = conformal_interval(lo_cal, hi_cal, y_cal, target=0.90, symmetric=False)
    assert c_hi > c_lo  # heavier upper tail needs more room
    cal_cov = float(np.mean((y_cal >= lo_cal - c_lo) & (y_cal <= hi_cal + c_hi)))
    assert cal_cov >= 0.90 - 1e-12
    test_cov = float(np.mean((y_test >= -1.0 - c_lo) & (y_test <= 1.5 + c_hi)))
    assert abs(test_cov - 0.90) <= 0.012


def test_conformal_interval_shrinks_an_overwide_interval():
    rng = np.random.default_rng(10)
    y_cal = rng.standard_normal(4000)
    y_test = rng.standard_normal(20000)
    lo_cal, hi_cal = np.full(len(y_cal), -4.0), np.full(len(y_cal), 4.0)
    c_lo, c_hi = conformal_interval(lo_cal, hi_cal, y_cal, target=0.90)
    # Negative correction: shrink to roughly the 90% interval.
    assert c_lo < 0.0
    assert c_lo == pytest.approx(-2.35, abs=0.12)
    test_cov = float(np.mean((y_test >= -4.0 - c_lo) & (y_test <= 4.0 + c_hi)))
    assert abs(test_cov - 0.90) <= 0.012


def test_conformal_interval_broadcasts_and_validates():
    lo = np.full(100, -1.0)
    hi = np.full(100, 1.0)
    y = np.random.default_rng(11).standard_normal(100)
    c1, c2 = conformal_interval(lo, hi, y, target=0.8)
    assert c1 == c2

    with pytest.raises(ValueError):
        conformal_interval(lo, hi, y, target=1.0)
    with pytest.raises(ValueError):
        conformal_interval(lo, hi, y, target=0.0)
    with pytest.raises(ValueError):
        conformal_interval(np.full(10, 2.0), np.full(10, 1.0), np.zeros(10))
    with pytest.raises(ValueError):
        conformal_interval(lo[:5], hi, y)
    with pytest.raises(ValueError):
        conformal_interval(np.array([]), np.array([]), np.array([]))


def test_conformal_interval_tiny_sample_saturates():
    lo = np.array([-1.0, -1.0, -1.0])
    hi = np.array([1.0, 1.0, 1.0])
    y = np.array([0.0, 0.5, -0.5])
    c_lo, c_hi = conformal_interval(lo, hi, y, target=0.99)
    assert np.isfinite(c_lo) and np.isfinite(c_hi)
    covered = np.mean((y >= lo - c_lo) & (y <= hi + c_hi))
    assert covered >= 0.99


# ---------------------------------------------------------------------------
# pit_map_calibrator / apply_pit_map
# ---------------------------------------------------------------------------


def test_pit_map_identity_when_pit_is_uniform():
    rng = np.random.default_rng(0)
    n = 20000
    z = sps.norm.ppf(LEVELS)
    y = rng.standard_normal(n)
    q = np.tile(z, (n, 1))
    taus = pit_map_calibrator(y, q, LEVELS)
    assert taus.shape == (len(LEVELS),)
    assert np.all(np.diff(taus) >= 0.0)
    assert np.all((taus >= 0.0) & (taus <= 1.0))
    # PIT is ~uniform, so the map stays close to the levels.
    assert np.allclose(taus, LEVELS, atol=0.02)

    q_test = np.tile(z, (50, 1))
    q_new = apply_pit_map(q_test, LEVELS, taus)
    assert q_new.shape == q_test.shape
    assert np.allclose(q_new, q_test, atol=0.05)


def test_pit_map_small_sample_returns_exact_identity():
    rng = np.random.default_rng(1)
    q = np.sort(rng.normal(size=(100, len(LEVELS))), axis=1)
    y = rng.normal(size=100)
    taus = pit_map_calibrator(y, q, LEVELS)  # below min_samples=500
    assert np.array_equal(taus, np.asarray(LEVELS))
    # Passing the original levels through apply_pit_map is the identity on the knots.
    assert np.allclose(apply_pit_map(q, LEVELS, taus), q)
    assert np.allclose(apply_pit_map(q, LEVELS, LEVELS), q)


def test_pit_map_calibrates_misscaled_toy():
    rng = np.random.default_rng(0)
    z = sps.norm.ppf(LEVELS)
    n = 30000
    scale_true = 1.1
    y_cal = scale_true * rng.standard_normal(n)
    q_cal = np.tile(z, (n, 1))  # head N(0,1), truth N(0, 1.1^2)
    taus = pit_map_calibrator(y_cal, q_cal, LEVELS)
    assert np.all(np.diff(taus) >= 0.0)
    assert abs(taus[2] - 0.5) < 0.01
    # Interior knots track G^{-1}(tau) = Phi(scale_true * Phi^{-1}(tau)).
    assert taus[1] == pytest.approx(float(sps.norm.cdf(scale_true * z[1])), abs=0.02)
    assert taus[3] == pytest.approx(float(sps.norm.cdf(scale_true * z[3])), abs=0.02)

    y_test = scale_true * rng.standard_normal(40000)
    q_test = np.tile(z, (len(y_test), 1))
    q_new = apply_pit_map(q_test, LEVELS, taus)
    cov90_before = float(np.mean((y_test >= q_test[:, 0]) & (y_test <= q_test[:, 4])))
    cov90_after = float(np.mean((y_test >= q_new[:, 0]) & (y_test <= q_new[:, 4])))
    cov50_after = float(np.mean((y_test >= q_new[:, 1]) & (y_test <= q_new[:, 3])))
    assert cov90_before < 0.88
    assert cov90_after == pytest.approx(0.90, abs=0.015)
    assert cov90_after > cov90_before + 0.02
    assert cov50_after == pytest.approx(0.50, abs=0.02)
    assert crps_from_quantiles(y_test, q_new, LEVELS) <= crps_from_quantiles(y_test, q_test, LEVELS) + 1e-12


def test_apply_pit_map_monotone_shapes_and_endpoints():
    rng = np.random.default_rng(2)
    q = np.sort(rng.normal(size=(200, len(LEVELS))), axis=1)
    taus = np.array([0.0, 0.2, 0.45, 0.7, 0.98])
    out = apply_pit_map(q, LEVELS, taus)
    assert out.shape == (200, len(taus))
    assert np.all(np.diff(out, axis=1) >= -1e-12)
    # A 1-D q stays 1-D.
    one = apply_pit_map(q[0], LEVELS, taus)
    assert one.shape == (len(taus),)
    assert np.allclose(one, out[0])
    # tau = 0 and tau = 1 hit the linear tail knots.
    ends = apply_pit_map(q[:5], LEVELS, np.array([0.0, 1.0]))
    q_lo = q[:5, 0] - (q[:5, 1] - q[:5, 0]) * (LEVELS[0] / (LEVELS[1] - LEVELS[0]))
    q_hi = q[:5, -1] + (q[:5, -1] - q[:5, -2]) * ((1.0 - LEVELS[-1]) / (LEVELS[-1] - LEVELS[-2]))
    assert np.allclose(ends[:, 0], q_lo)
    assert np.allclose(ends[:, 1], q_hi)
    # Duplicated taus are allowed and give duplicated columns.
    dup = apply_pit_map(q[:5], LEVELS, np.array([0.0, 0.25, 0.25, 0.75, 1.0]))
    assert np.allclose(dup[:, 1], dup[:, 2])
    # Crossed quantiles are monotonised before interpolation.
    bad = q.copy()
    bad[:, 2] = bad[:, 0] - 0.5
    assert np.allclose(apply_pit_map(bad, LEVELS, taus), apply_pit_map(np.maximum.accumulate(bad, axis=1), LEVELS, taus))
    # 7-level grid works with n_grid=7.
    lv7 = [0.025, 0.05, 0.25, 0.5, 0.75, 0.95, 0.975]
    q7 = np.sort(rng.normal(size=(300, 7)), axis=1)
    t7 = pit_map_calibrator(rng.normal(size=300), q7, lv7, n_grid=7)
    out7 = apply_pit_map(q7, lv7, t7)
    assert out7.shape == (300, 7)
    assert np.all(np.diff(out7, axis=1) >= -1e-12)


# ---------------------------------------------------------------------------
# helpers / validation
# ---------------------------------------------------------------------------


def test_validation_errors():
    y = np.zeros(3)
    q = np.tile([1.0, 2.0, 3.0], (3, 1))
    levels = [0.1, 0.5, 0.9]
    with pytest.raises(ValueError):
        pit_summary(y, q, [0.1, 0.1, 0.9])  # not strictly increasing
    with pytest.raises(ValueError):
        pit_summary(y, q, [0.0, 0.5, 0.9])  # outside (0, 1)
    with pytest.raises(ValueError):
        pit_summary(y, q[:, :2], levels)  # column count mismatch
    with pytest.raises(ValueError):
        pit_summary(np.zeros(4), q, levels)  # row count mismatch
    bad = q.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        pit_summary(y, bad, levels)
    with pytest.raises(ValueError):
        scale_calibrator(q, levels, y, s_min=0.0)
    with pytest.raises(ValueError):
        apply_scale(q, levels, 0.0)
    with pytest.raises(ValueError):
        apply_scale(q, levels, -1.0)
    with pytest.raises(ValueError):
        pit_map_calibrator(y, q, levels, n_grid=4)
    with pytest.raises(ValueError):
        pit_map_calibrator(np.zeros(4), q, levels)
    with pytest.raises(ValueError):
        apply_pit_map(q, levels, np.array([]))
    with pytest.raises(ValueError):
        apply_pit_map(q, levels, np.array([0.1, np.nan, 0.9]))
    with pytest.raises(ValueError):
        apply_pit_map(q, levels, np.array([0.1, 0.5, 1.2]))
    with pytest.raises(ValueError):
        apply_pit_map(q, levels, np.array([-0.1, 0.5, 0.9]))
    with pytest.raises(ValueError):
        apply_pit_map(q, levels, np.array([0.1, 0.7, 0.5]))
