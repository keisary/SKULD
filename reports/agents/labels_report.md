# Labels engine — report

## Files

- `D:/SKULD/src/skuld/labels.py` — `compute_labels(df, horizons, barrier_k=1.0, vol_window=20)`, vectorised (per-horizon loop over `j=1..h` only, vectorised across rows).
- `D:/SKULD/tests/test_labels.py` — 25 tests (hand-built bull/bear/hold/double-touch, scan order, z constant-vol + clip, tail/warmup NaNs, dir/excursion invariants, immutability/index, dtypes, validation, EUR-USD 1d, 75k speed).

## Tests

Command (`pyproject.toml` already adds `-q`, so the exact brief command prints only dots; summary reproduced with `-o addopts`):

```
cd /d/SKULD && D:/SKULD/.venv/Scripts/python.exe -m pytest tests/test_labels.py -o addopts="--import-mode=importlib" -q
.........................                                                [100%]
25 passed in 1.00s
```

The exact brief command `... -m pytest tests/test_labels.py -q` gives 25 dots, exit code 0.
Independent brute-force reference check (400 random bars, h in {1,3,5,12}, k=1.3): 0 mismatches.

## EUR-USD 1d, h=5, k=1.0, vol_window=20

7 584 bars; 25 NaN = 20 warmup + 5 tail.

- counts: `{-2: 22, -1: 2367, 0: 2818, 1: 2352}`
- shares: `-2: 0.0029, -1: 0.3131, 0: 0.3728, +1: 0.3112`

## Timing (project venv)

- EUR-USD 1d (7 584 rows), h=5: 0.002 s
- 75 000 synthetic rows, 7 horizons (1..60): 0.065 s
- EUR-USD 1h (74 619 rows), [1, 5, 20, 60]: 0.047 s; no inf

## Deviations / choices

- `dir`/`tb` are pandas nullable `Int8` (int8 with NaN per contract).
- `M`/`m` use `max/min_{j=1..h}` then clip at 0 to guarantee the contract's `M >= 0`, `m <= 0` in rare gap-only windows; exact otherwise.
- `sigma_t` valid from row `vol_window`; ValueError/TypeError on non-positive or duplicate horizons, `vol_window < 1`, `barrier_k < 0`/NaN.
