# Calibration module + 1d diagnostic report

## Files
- `src/skuld/calib.py` — pure numpy/scipy calibration helpers: `pit_from_quantiles`,
  `pit_summary(y, q, levels, n_bins=10)`, `apply_scale(q, levels, s)`,
  `scale_calibrator(q, levels, y, s_min=0.2, s_max=5.0, n_grid=97)`,
  `conformal_interval(lo, hi, y, target=0.90, symmetric=True)`.
- `tests/test_calib.py` — 18 tests (PIT exact on hand examples, tail extrapolation,
  scale recovery/pinball reduction, dispersion determinism, apply_scale monotonicity,
  conformal target coverage on held-out samples symmetric + asymmetric, validation).
- `scripts/calib_diag.py` — diagnostic over `out/preds/1d/h{1,5,20}/f{1..5}_s0.parquet`;
  writes `reports/calib_diag_1d.json` (~139 KB).
- `reports/calib_diag_1d.json` — full numeric results.
- `reports/calibration_diag_1d.md` — diagnostic note with tables and recommendation.
- `_scratch/agents/calib_report.md` — this report.

## Test run
Command:
```
cd /d/SKULD && .venv/Scripts/python.exe -m pytest tests/test_calib.py
```
Raw output:
```
..................                                                       [100%]
18 passed in 1.65s
```
Full suite `... -m pytest tests -q`: exit 0, all dots (72 + 36), no failures.

## Design notes
- `pit_summary`: PIT from a piecewise-linear quantile CDF with linear tail extrapolation
  (clipped to [0, 1]; `y == q[:, k]` gives PIT exactly `levels[k]`; vectorized via
  `(Q <= y).sum(axis=1)`). Returns: `n`, `levels`, `coverage` dict keyed `"lo-hi"` for every
  symmetric level pair with `nominal`/`empirical`/`gap`, `pit_hist` (10-bin density),
  `pit_deviation` (total-variation distance to uniform), `pit_max_bin_deviation`,
  `ks_stat`, `ks_p`, `pinball` per level, `mean_pinball`.
- `scale_calibrator`: transforms `median + s*(q - median)` with median = q at level 0.5
  (linear interpolation if 0.5 absent), objective = mean pinball loss over levels (convex
  in s, vectorized). Deterministic: 97-point log grid in [s_min, s_max] brackets the
  minimum, then 100 golden-section iterations (tol 1e-10 in log s).
- `conformal_interval`: split-conformal order statistic `k = ceil((n+1)*level)` (clamped to
  [1, n]); symmetric score `max(lo - y, y - hi)` returns `(c, c)`; `symmetric=False` uses
  `lo - y` and `y - hi` each at level `1 - (1-target)/2`. Coverage on calibration >= target;
  held-out coverage ~ target. Additive, so apply `[lo - c_lo, hi + c_hi]`; correction may be
  negative when the base interval is too wide.
- `pit_summary` and `scale_calibrator` apply a cumulative max across levels to remove tiny
  numerical quantile crossings without mutating inputs.

## Diagnostic findings (raw pooled, all 5 folds)
- Return 90% coverage (z and r identical): 0.8868 (h1), 0.8880 (h5), 0.8846 (h20) vs 0.90;
  50% coverage 0.4916–0.5016 (median nearly calibrated).
- M: cov90 0.8795 / 0.8841 / 0.8821; m (on |m_h|): 0.8699 / 0.8820 / 0.8842; cov50
  0.4811–0.4902.
- PIT: KS p <= 3.5e-293 everywhere; TV deviation 3.6–5.2 pp; histogram deficit in outer
  deciles (~0.083/0.085) and excess near 0.2–0.3 and 0.7–0.8 (~0.116/0.118).
- Per fold (return_z cov90): worst h20 f3 0.8670, f4 0.8755 (cov50 0.4388); best h20 f2
  0.9008; all fold KS p <= 2.6e-40.
- Per class (return_r cov90, h20): crypto 0.836, metal 0.827, commodity 0.859, bond 0.862,
  index 0.877, fx_cross 0.905, fx 0.906; commodity/crypto/metal also have cov50 0.44–0.48.
  M/m follow the same ordering (h20 M: crypto 0.831, metal 0.817, commodity 0.851, fx 0.910).
- Scale diagnostic (fit on each fold's first test year, eval on the rest; DIAGNOSTIC ONLY):
  s ~ 1.00–1.09 for returns at h1/h5, 1.00–1.17 at h20; pooled eval cov90 moves
  0.8894->0.9017 (h1 z), 0.8968->0.9090 (h5), 0.8934->0.9082 (h20); M/m 0.87–0.89 -> 0.909–0.920.
  Mean pinball change within ±0.30% in all 12 cases. KS p remains ~0 after scaling, and
  several folds overshoot (h20 f3/f4 return_z 0.936/0.941; h20 f4 m 0.977).
- Recommendation: fit `scale_calibrator` on the inner validation slice of each train window
  (`splits.inner_val_split`), per horizon/target, preferably per asset class with shrinkage
  toward 1, and store the calibrator (e.g. `calib_s_z`, `calib_s_M`, `calib_s_m`) in preds.
  Use `conformal_interval` on the same inner slice if PIT shape/class bias needs a direct
  interval-coverage correction.

## Notes / deviations
- Brief says preds exist for h20 f5; on the first script run the file was still being
  written by another task (FileNotFoundError at 12:40); a rerun once present succeeded
  (h20 pooled n = 228 703).
- z-space and r-space return coverage/KS are identical because `r_h ≈ z_h * scale`;
  pinball differs by units, and `scale_calibrator` s differs slightly between spaces because
  r-space pinball weights rows by `scale`.
- `conformal_interval` exposes `symmetric=True` as an extra keyword (default symmetric);
  brief only required the 4-arg signature.
- `reports/calib_diag_1d.json` meta labels `scale_diag` as diagnostic only, not the final
  protocol.
