# Brief — SKULD evaluation metrics library

Project: SKULD at D:/SKULD (Windows, bash shell via MSYS). Autonomous session: full autonomy granted by the
owner; do not ask questions, decide and proceed.

Context: new quantitative research project forecasting trend/return/OHLC candles at horizon T+H.
You write the scoring & statistical test library used by every evaluation report.

READ FIRST: `D:/SKULD/docs/CONTRACTS.md` (the `metrics.py contract` section is normative).

## Your deliverable (only these files)
1. `D:/SKULD/src/skuld/metrics.py`
2. `D:/SKULD/tests/test_metrics.py`
3. Your report: `D:/SKULD/_scratch/agents/metrics_report.md`

Do NOT touch any other file (no git, no data writes, no other module).

## Requirements — pure numpy/scipy functions
- `pinball(y, q, alpha)` -> float, mean pinball (quantile) loss.
- `crps_from_samples(y, samples)` -> float: samples array shape (N, K) or (N,), mean CRPS using the
  energy form CRPS = E|X−y| − 0.5·E|X−X'| (implement O(N K log K) or O(N K^2) for small K).
- `coverage(y, lo, hi)` -> float fraction of y in [lo, hi].
- `pit_values(y, samples)` -> array PIT = mean(samples < y) per observation.
- `brier(y, p)` mean; `log_loss_metric(y, p)` (clip p to [1e-12, 1−1e-12]); `ece(y, p, n_bins=10)`
  (equal-width bins, weighted |mean p − mean y|).
- `dm_test(loss_a, loss_b, h=1)` -> (stat, p_value): Diebold–Mariano two-sided with Newey–West HAC
  (lag = h−1; variance = gamma0 + 2*sum_{k=1..lag}(1-k/(lag+1))*gamma_k), normal approx (scipy.stats.norm).
  d = loss_a − loss_b; H1: E[d] != 0. Positive stat => loss_a > loss_b.
- `psr(returns, sr_bench=0.0)` -> probabilistic Sharpe ratio (Bailey & López de Prado 2012):
  use per-period SR estimate = mean/std(ddof=1); skewness and kurtosis (non-excess, Fisher kurtosis 3)
  with the standard formula PSR = Φ( (SR − SR*)·sqrt(n−1) / sqrt(1 − γ3·SR + (γ4−1)/4·SR²) ).
  Return 0.0 if std == 0 or n < 3.
- `deflated_sharpe_ratio(returns, n_trials)` -> DSR: compute SR, then expected max SR under the null
  E[max] ≈ sqrt(V) * ((1−γ)·Φ⁻¹(1−1/N) + γ·Φ⁻¹(1−1/(N·e))) with γ = Euler–Mascheroni 0.5772 and
  V = 1/(n−1) (variance of SR estimates across trials under iid null); return PSR with benchmark
  SR* = E[max]. Must decrease as n_trials grows.
- `block_bootstrap_ci(x, stat=np.mean, block=20, n=2000, seed=0)` -> (lo, hi) 95 % CI using a circular
  moving-block bootstrap (deterministic given seed).
- All functions must handle NaN-free float arrays; keep them documented with short docstrings.

## Tests (at least)
1. pinball: at alpha=0.5 equals 0.5*MAE; optimal constant forecast for alpha=0.9 is the 90th pct
   (check loss at empirical quantile < loss at median ± shift on an asymmetric sample);
2. CRPS: point-mass samples == MAE for that forecast; symmetric sample known small case by brute force;
3. coverage: simple interval checks; pit_values uniform-ish for well-specified Gaussian samples
   (mean in [0.4, 0.6]);
4. brier/log-loss/ECE: perfect prediction -> 0-ish; known small vector value; symmetric labels;
5. DM test: identical losses -> stat 0, p=1 (or nan safe); loss_b = loss_a + constant positive shift ->
   stat > 0, p < 0.05 for large n; symmetry: dm(a,b).stat = -dm(b,a).stat;
6. PSR/DSR: positive Sharpe series -> PSR high; constant series -> 0 safe; DSR decreases with n_trials;
7. bootstrap CI: seeded determinism (two calls equal), contains mean, ordering lo < hi.

## Commands
- Run tests: `cd /d/SKULD && D:/SKULD/.venv/Scripts/python.exe -m pytest tests/test_metrics.py -q`
- Never use `python -c` or heredocs (platform consent gate blocks them); write a script and run it.
- No git commands. No network needed.

## Report (write to _scratch/agents/metrics_report.md)
- Files, test command + raw pass/fail count, formulas used (1 line each), any deviation.
- Keep it short (<= 250 words). Your final message repeats the same summary.
