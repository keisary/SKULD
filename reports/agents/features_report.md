# Features report — SKULD

## Files written
- `D:/SKULD/src/skuld/features.py` — `FEATURE_COLS` (42 features), `WARMUP = 80`, `compute_features(df, tf)`.
- `D:/SKULD/tests/test_features.py` — 33 tests (truncation/causality 1d+1h at 6 cut points, columns/dtypes/no-inf, warmup, ranges, flat bars, time features, index preservation, reference formulas, input validation).
- `D:/SKULD/_scratch/agents/features_report.md` — this report.

## Tests
Command (brief): `cd /d/SKULD && D:/SKULD/.venv/Scripts/python.exe -m pytest tests/test_features.py -q`
Raw output (double `-q` from pyproject addopts):
```
.................................                                        [100%]
```
Same run with summary enabled (`-o addopts="--import-mode=importlib" -q`):
```
.................................                                        [100%]
33 passed in 1.76s
```
0 failed, 0 warnings (pandas 3.1.2, numpy 2.5.5, pytest 9.2.0).

## Timing (real data, `skuld.data.load_bars`)
- EUR-USD 1h: 74,619 rows × 42 cols in **0.098 s** (target < 30 s), 0 inf, 79 NaN rows (all < WARMUP), index preserved.
- EUR-USD 1d: 7,584 rows in 0.024 s, same guarantees.

## Choices / deviations
No contract deviation. Implementation details for unspecified/zero cases:
- Rolling std uses `ddof=0` everywhere (contract specifies it for rv; kept consistent for vol_of_vol, bb_z, zscores, lvol_z).
- Flat bars: `body_frac`, wicks = 0; `stoch_k` neutral 0.5; `rsi_14` = 50 when avg gain = avg loss = 0; `range_ratio_20`/`vol_ratio_20` = 1.0 when the 20-bar mean is 0.
- `hour` = 0 for `1d`, so `hour_sin` = 0 and `hour_cos` = 1.
- Output float64; NaNs only in first 79 rows (within WARMUP); no ±inf.
