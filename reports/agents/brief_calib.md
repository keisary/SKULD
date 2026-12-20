# Brief — SKULD calibration diagnostics + calibration module

Project SKULD at D:/SKULD (Windows, bash MSYS). Full autonomy granted; do not ask questions.

Context: SKULD forecasts trend/return/candles at T+H. Out-of-sample daily predictions exist in
`out/preds/1d/h{h}/f{1..5}_s0.parquet` — columns include ts, code, cls, ix, r_h, z_h, dir_h, tb_h,
M_h, m_h, scale, p_dir, p_tb_bear/hold/bull, mu_z, qz_{05,25,50,75,95}, qM_*, qm_*, sigma1, nu,
base_p_dir, base_qz_*, base_qM_*, base_qm_*. Labels: `docs/CONTRACTS.md`. Metrics: `skuld/metrics.py`.
Project venv python: `D:/SKULD/.venv/Scripts/python.exe`. Never run `python -c` or heredocs — write a
script and run it by path. Never touch other files; no git commands.

Observed problem (measured): the 90% return band [qz_05*scale, qz_95*scale] covers 0.875-0.884
instead of 0.90, and PIT is far from uniform (KS p≈0); excursion bands M/m cover ~0.87-0.88 vs 0.90.

## Deliverables (allowlist: ONLY these paths)
1. `D:/SKULD/src/skuld/calib.py` — pure numpy/scipy functions, docstrings:
   - `pit_summary(y, q, levels)` -> dict with per-interval coverage (e.g. [q05,q95], [q25,q75]),
     PIT histogram deviation, KS p-value, mean pinball.
   - `scale_calibrator(q, levels, y)` -> scalar s>0 around the median such that quantiles become
     `median + s*(q - median)`, fitted to minimise mean pinball loss on (y, q) (grid or scalar
     search; deterministic). `apply_scale(q, levels, s)`.
   - `conformal_interval(lo, hi, y, target=0.90)` -> additive correction (c_lo, c_hi) so that
     empirical coverage of [lo−c_lo, hi+c_hi] equals target on the calibration sample (split
     conformal: use the |y−interval| score quantile; symmetric or asymmetric variants).
   - `isotonic_pit_map(pit, y)` not needed — keep the module small and tested.
2. `D:/SKULD/tests/test_calib.py` — tests: scale_calibrator reduces pinball on synthetic
   mis-scaled data; conformal_interval reaches target coverage on a held-out synthetic sample;
   pit_summary exact on hand examples; apply_scale monotonic.
3. `D:/SKULD/scripts/calib_diag.py` — diagnostic over the preds files: for each h (1,5,20) and each
   fold, compute coverage/PIT/KS for return (z and r space), M, m; also per asset class; also
   apply `scale_calibrator` FIT ON THE FOLD'S FIRST TEST YEAR and evaluated on the REST (this
   demonstrates the achievable correction and its stability; label it clearly as a diagnostic,
   not the final protocol). Print + save `D:/SKULD/reports/calib_diag_1d.json`.
4. `D:/SKULD/reports/calibration_diag_1d.md` — short diagnostic note (findings table by horizon:
   before/after coverage and pinball; per-class notes; recommendation for the training-time fix:
   fit calibrator on the inner validation slice of each train window and store it in the preds).

Report file: same content summary. Keep final message <= 250 words. Quote raw pytest output.
