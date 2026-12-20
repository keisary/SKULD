# SKULD — Interfaces & contracts (v1)

All modules live in `D:/SKULD/src/skuld/`. Project venv: `D:/SKULD/.venv/Scripts/python.exe`
(never the Hermes python). Tests: `D:/SKULD/.venv/Scripts/python.exe -m pytest tests -q`
(from `D:/SKULD`; `pyproject.toml` sets `--import-mode=importlib`).

## Bars contract (validated raw data)

`skuld.data.load_bars(code, tf, side="bid")` returns a `pandas.DataFrame`:
- index: tz-aware UTC `DatetimeIndex`, sorted ascending, unique, name `timestamp`
- columns: `open, high, low, close, volume` — float64, all > 0, `high >= max(open, close)`,
  `low <= min(open, close)`, `high >= low`, `volume >= 0`
- rows = observed bars only; weekends/holidays are absent (no forward-fill, never)
- `tf` in `{"1d", "1h"}` for v1 (data exists for 57 instruments, 2003/2012→2026-12).

## features.py contract

```python
FEATURE_COLS: list[str]
WARMUP: int  # max lookback in bars (>= 80)
def compute_features(df: pd.DataFrame, tf: str) -> pd.DataFrame: ...
```
- One instrument/tf at a time; returns a DataFrame with the **same index** and columns exactly
  `FEATURE_COLS` (float32 or float64; NaN allowed only in the warmup, no ±inf).
- Strictly causal: the value at row t uses only rows `<= t`. Verified by truncation test:
  `compute_features(df.iloc[: t + 1])` equals `compute_features(df).iloc[t]` for all features.
- Required columns (exact names, all present):
  - returns: `ret_1 ret_2 ret_3 ret_5 ret_10 ret_20 ret_60` — log(close_t / close_{t-l})
  - candle: `oc_ret` = log(close/open), `gap` = log(open_t / close_{t-1}),
    `hl_range` = log(high/low), `body_frac` = |close-open|/(high-low), `upper_wick`,
    `lower_wick` (wick fractions of the bar range; 0 when range == 0)
  - volatility: `rv_5 rv_10 rv_20 rv_60` (std of 1-bar log returns over the last l bars, ddof=0),
    `parkinson_20`, `garman_klass_20`, `atr_14_pct` (Wilder ATR / close), `vol_of_vol_20_60`
    (std of rv_20 over the last 60 bars), `range_ratio_20` = hl_range / mean(hl_range, 20)
  - momentum: `rsi_14` (0-100), `stoch_k_14` (0-1), `stoch_d_3` (SMA3 of K, 0-1),
    `macd_hist_pct` = (ema12 − ema26 − signal9) / close, `bb_z_20` = (close − sma20)/std20,
    `sma_ratio_20_60` = sma20/sma60 − 1, `zscore_20`, `zscore_50` (close vs rolling mean/std),
    `drawdown_20` = close / max(high, 20) − 1 (≤0), `drawup_20` = close / min(low, 20) − 1 (≥0)
  - volume: `lvol` = log1p(volume), `lvol_z_20` = (lvol − rolling mean20)/rolling std20,
    `vol_ratio_20` = volume / rolling mean(volume, 20), `dlogvol_1` = log1p(vol_t) − log1p(vol_{t-1})
  - time (UTC): `dow` (0-6), `dom` (1-31), `month` (1-12), `hour` (0-23; 0 for `1d`), `hour_sin`, `hour_cos`
- Vectorized pandas/numpy; target < 30 s per 75 000-row instrument.
- Tests in `tests/test_features.py`: truncation/causality, columns == FEATURE_COLS, warmup NaNs,
  no inf, sanity ranges (rsi 0-100, stoch 0-1, wicks sum ≤ 1 + eps), flat-bar (high==low) safety.

## labels.py contract

```python
def compute_labels(df: pd.DataFrame, horizons: Sequence[int], barrier_k: float = 1.0,
                   vol_window: int = 20) -> pd.DataFrame: ...
```
- Returns DataFrame indexed like `df`, **same index**, one column group per horizon `h`:
  - `r_h{h}` = log(close_{t+h} / close_t) — forward return, NaN if t+h out of range
  - `z_h{h}` = r_h{h} / (sigma_t * sqrt(h) + 1e-12), where
    `sigma_t = std(log(close/close.shift(1)) over the last vol_window bars ending at t, ddof=0)`
    (strictly uses data ≤ t); winsorized to ±10
  - `dir_h{h}` = int8 (1 if r_h > 0 else 0); NaN where r_h is NaN
  - `tb_h{h}` = int8 triple barrier over bars t+1..t+h with barriers
    upper = close_t·exp(+k·sigma_t·√h), lower = close_t·exp(−k·sigma_t·√h):
    scan j=1..h: if bar j low ≤ lower AND high ≥ upper → −2 (invalid, ambiguous);
    elif high ≥ upper → +1 (BULL); elif low ≤ lower → −1 (BEAR); else 0 (HOLD after h)
  - `M_h{h}` = max_{j=1..h} log(high_{t+j}/close_t) (≥0), `m_h{h}` = min_{j=1..h} log(low_{t+j}/close_t) (≤0)
- All labels computed vectorized (no Python loop over rows); NaN when insufficient future bars.
- Tests in `tests/test_labels.py`: hand-built series with known path (bull/bear/hold/double-touch),
  z normalisation, excursion max/min, exact NaNs at tail, no mutation of input.

## metrics.py contract

Pure numpy/scipy functions (no state), each tested in `tests/test_metrics.py`:
- `pinball(y, q, alpha)` -> mean pinball loss
- `crps_from_samples(y, samples)` -> mean CRPS, samples shape (K, N) or (N,)
- `coverage(y, lo, hi)` -> empirical coverage
- `pit_values(y, samples)` -> PIT (fraction of samples < y)
- `brier(y, p)`, `log_loss_metric(y, p)` (clip to [1e-12, 1-1e-12]), `ece(y, p, n_bins=10)`
- `dm_test(loss_a, loss_b, h=1)` -> (stat, p_value) two-sided, Newey–West HAC with lag h−1
- `psr(returns, sr_bench=0.0)` -> probabilistic Sharpe ratio
- `deflated_sharpe_ratio(returns, n_trials)` -> DSR (Bailey–López de Prado)
- `block_bootstrap_ci(x, stat=np.mean, block=20, n=2000, seed=0)` -> (lo, hi) 95 %
Tests verify analytic properties (pinball on exact quantile is minimal; CRPS of point mass =
MAE; coverage of constant interval; DM symmetric; DSR decreases with n_trials; etc.).

## Rules for contributors

- Only edit files in your allowlist; never touch another module or `skuld.db`-like shared files.
- Never run `git add/commit/push` — the orchestrator commits.
- Never use `python -c` (platform consent gate); run scripts by path.
- Write the file first, then iterate; no placeholders, run your tests and quote raw output.
