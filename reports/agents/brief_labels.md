# Brief — SKULD labels library

Project: SKULD at D:/SKULD (Windows, bash shell via MSYS). Autonomous session: full autonomy granted by the
owner; do not ask questions, decide and proceed.

Context: new quantitative research project forecasting trend/return/OHLC candles at horizon T+H.
Data is validated Dukascopy OHLCV bars (57 instruments, timeframes 1d & 1h). You write the label engine
(triple barrier, forward returns, excursions) that every model target is built from.

READ FIRST: `D:/SKULD/docs/CONTRACTS.md` (the `labels.py contract` section is normative).

## Your deliverable (only these files)
1. `D:/SKULD/src/skuld/labels.py`
2. `D:/SKULD/tests/test_labels.py`
3. Your report: `D:/SKULD/_scratch/agents/labels_report.md`

Do NOT touch any other file (no git, no data writes, no other module).

## Requirements (normative contract + tests)
Implement `compute_labels(df, horizons, barrier_k=1.0, vol_window=20)`:
- same index as df; for each h in horizons, columns (exact names):
  `r_h{h}`, `z_h{h}`, `dir_h{h}`, `tb_h{h}`, `M_h{h}`, `m_h{h}`.
- `r_h{h}` = log(close_{t+h}/close_t), NaN out of range.
- `sigma_t` = rolling std (ddof=0) of log returns `log(close_t/close_{t-1})` over the last `vol_window`
  bars ENDING AT t (uses info <= t only; the first vol_window returns are NaN -> z/barriers NaN there).
- `z_h{h}` = r_h / (sigma_t*sqrt(h) + 1e-12), clipped to [-10, 10] (NaN stays NaN).
- `dir_h{h}` int8 = 1 if r_h>0 else 0 (NaN where r_h NaN).
- `tb_h{h}` int8 triple barrier, barriers upper=close_t*exp(+k*sigma_t*sqrt(h)), lower=close_t*exp(-k*sigma_t*sqrt(h)),
  scanning bars j=1..h in order:
    if bar j has low <= lower AND high >= upper -> -2 (invalid/ambiguous), stop;
    elif high >= upper -> +1 (BULL), stop; elif low <= lower -> -1 (BEAR), stop;
    after h bars without touch -> 0 (HOLD).
  NaN where insufficient future bars (t+h > last index) or sigma_t is NaN.
- `M_h{h}` = max_{j=1..h} log(high_{t+j}/close_t) (>= 0, NaN if t+h out of range).
- `m_h{h}` = min_{j=1..h} log(low_{t+j}/close_t) (<= 0, NaN if t+h out of range).
- Vectorized (no per-row Python loop; a loop over j=1..h is acceptable since h <= 60, but vectorize
  across rows). Must finish quickly on 75k rows and h up to 60.

## Tests to include (exact hand-built cases, plus real data sanity)
1. hand-built series: bullish path touches upper -> tb=+1, r matches log ratio, M/m exact;
2. bearish path -> tb=-1; flat path -> tb=0; bar touching both barriers -> -2;
3. order matters: upper touched at j=2 and lower at j=3 -> +1 (first touch wins), etc.;
4. z_h: equals r/(sigma*sqrt(h)) with a known constant-vol synthetic series; clipped at ±10;
5. tail NaNs: last h rows have NaN labels; no NaN before that once warmup passed;
6. dir consistency: dir==1 iff r>0; M>=0, m<=0, r within [m, M] when finite;
7. input not mutated; index preserved;
8. real data sanity: EUR-USD 1d, h=5, k=1.0 -> class shares of tb roughly balanced-ish (print them);
   no inf.

## Commands
- Run tests: `cd /d/SKULD && D:/SKULD/.venv/Scripts/python.exe -m pytest tests/test_labels.py -q`
- Never use `python -c` or heredocs (platform consent gate blocks them); write a script and run it.
- No git commands. No network needed.

## Report (write to _scratch/agents/labels_report.md)
- Files, test command + raw pass/fail count, class shares on EUR-USD 1d h=5, timing, any deviation.
- Keep it short (<= 250 words). Your final message repeats the same summary.
