# Metrics library report

## Files
- `src/skuld/metrics.py` — 11 pure numpy/scipy functions.
- `tests/test_metrics.py` — 23 tests covering the 7 required groups.
- `_scratch/agents/metrics_report.md` — this report.

## Test run
Command:
```
cd /d/SKULD && D:/SKULD/.venv/Scripts/python.exe -m pytest tests/test_metrics.py -q
```
Raw output (`-q` doubles pyproject `addopts = "-q"`, hiding the summary line):
```
.......................                                                  [100%]
```
Same run with `-o addopts="" -q`:
```
.......................                                                  [100%]
23 passed in 1.62s
```

## Formulas
- pinball: `mean(max(a*(y-q), (a-1)*(y-q)))`.
- CRPS: energy form; `0.5*E|X-X'| = sum_j (2j+1-K)*x_(j)/K^2` (O(K log K)).
- coverage: inclusive `lo <= y <= hi`; PIT: `mean(samples < y)` (strict).
- brier: `mean((p-y)^2)`; log loss: clipped `[1e-12, 1-1e-12]`; ECE: equal-width bins, `sum_b n_b/n*|mean p - mean y|`.
- DM: `d = loss_a-loss_b`; Newey-West `var = g0 + 2*sum_{k=1..h-1}(1-k/h)*gk`; `stat = mean(d)/sqrt(var/n)`; two-sided normal p. Positive stat means loss_a worse.
- PSR: `Phi((SR-SR*)*sqrt(n-1)/sqrt(1-g3*SR+(g4-1)*SR^2/4))`, SR=mean/std(ddof=1), scipy skew / Fisher kurtosis; 0 if n<3 or std=0.
- DSR: PSR with `SR* = sqrt(1/(n-1))*((1-0.5772)*Phi^-1(1-1/N)+0.5772*Phi^-1(1-1/(N*e)))`.
- bootstrap: circular moving blocks, percentile 2.5/97.5, `default_rng(seed)`.

## Deviations
- Contract `(K, N)` vs brief `(N, K)`: both accepted; contract wins when square; 1-D means K draws for one y, or one forecast per observation when length matches y.
- Brief DM bullet (`loss_b = loss_a + shift -> stat > 0`) contradicts `d = loss_a-loss_b`; tests use the consistent sign plus mirror.
- Zero variance, nonzero mean: `(+/-inf, 0.0)`; identical losses: `(0.0, 1.0)`.
- Test inserts `src/` into `sys.path` (package not installed).
