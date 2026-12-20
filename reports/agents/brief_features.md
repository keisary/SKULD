# Brief — SKULD feature library

Project: SKULD at D:/SKULD (Windows, bash shell via MSYS). Autonomous session: full autonomy granted by the
owner; do not ask questions, decide and proceed.

Context: new quantitative research project forecasting trend/return/OHLC candles at horizon T+H.
Data is validated Dukascopy OHLCV bars (57 instruments, timeframes 1d & 1h). You write the causal
feature library everything else consumes.

READ FIRST: `D:/SKULD/docs/CONTRACTS.md` (the `features.py contract` section is normative).
Sample real data (if you want to test on real bars):
`skuld.data.load_bars("EUR-USD", "1d")` / `"1h"` with `sys.path.insert(0, "D:/SKULD/src")`.

## Your deliverable (only these files)
1. `D:/SKULD/src/skuld/features.py`
2. `D:/SKULD/tests/test_features.py`
3. Your report: `D:/SKULD/_scratch/agents/features_report.md`

Do NOT touch any other file (no git, no data writes, no other module).

## Requirements (normative contract + tests)
- Implement `compute_features(df, tf)` for tf in {"1d", "1h"}: same index as input, columns exactly
  `FEATURE_COLS` (list exported by the module) with the exact column names listed in CONTRACTS.md.
- Strictly causal: value at row t depends only on rows <= t. Add the truncation test: features on
  `df.iloc[:t+1]` equal features on full df at row t (test several t values, allow exact or 1e-6).
- Handle flat bars (high==low) without division by zero (body_frac, wicks -> 0 or neutral value).
- Warmup: first `WARMUP` rows may be NaN but no ±inf anywhere; after warmup all finite.
- Vectorized pandas/numpy — no Python per-row loops. Real target: < 30 s per 75k rows.
- Also expose `FEATURE_COLS` and `WARMUP` (int).

## Tests to include (at least)
1. causality/truncation on synthetic random walk (1d and 1h);
2. columns == FEATURE_COLS, dtypes numeric, no inf;
3. warmup: NaN only within first WARMUP rows; finite after;
4. sanity ranges: rsi_14 in [0,100], stoch_k_14 & stoch_d_3 in [0,1], wicks in [0,1], body_frac in [0,1],
   upper_wick+lower_wick+body_frac <= 1+1e-6, drawdown_20 <= 0, drawup_20 >= 0, hl_range >= 0;
5. flat-bar safety (synthetic constant-price bars: no inf, no crash);
6. index preservation & name.

Edge cases:
- `hour` for tf=="1d" must be 0; `hour_sin/hide_cos` derived from hour (0 for 1d).
- `stoch_k_14` / `stoch_d_3`: use rolling high/low windows ending at t; clamp 0..1; handle zero-range window.
- EMAs (for macd): use pandas ewm(span=..., adjust=False) — causal.
- rsi_14: Wilder's smoothing (ewm alpha=1/14, adjust=False) on gains/losses -> 0..100; neutral (50) where
  avg_loss==0 and avg_gain==0.
- parkinson_20 = sqrt(mean(log(high/low)^2 / (4 ln 2)) over 20); garman_klass_20 = sqrt(mean(0.5*log(h/l)^2
  - (2 ln2 - 1)*log(c/o)^2, 20)) — clamp inside sqrt at >= 0.
- atr_14_pct: Wilder ATR over 14 (TR = max(high-low, |high-prevclose|, |low-prevclose|)) / close.

## Commands
- Run tests: `cd /d/SKULD && D:/SKULD/.venv/Scripts/python.exe -m pytest tests/test_features.py -q`
- Never use `python -c` or heredocs (platform consent gate blocks them); write a script file and run
  `D:/SKULD/.venv/Scripts/python.exe <script>`.
- No git commands. No network needed.

## Report (write to _scratch/agents/features_report.md)
- Files written, number of features, test command + raw pass/fail count, timing measured on a real
  instrument (e.g. EUR-USD 1h ~74k rows), any deviation from the contract and why.
- Keep it short (<= 250 words). Your final message repeats the same summary.
