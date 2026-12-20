# SKULD

Probabilistic multi-horizon forecasting of **trend**, **return** and **candles (OHLC)** at horizon `T+H`,
built end-to-end from Dukascopy OHLCV bars: data pipeline -> causal features -> labels -> LightGBM heads ->
calibration -> walk-forward evaluation -> cross-sectional economic protocol.

Status: 2026-12-20 — daily (1d) pipeline complete and evaluated; hourly (1h) bars and panel built;
see `docs/RESULTS.md` for measured numbers and `docs/DESIGN.md` for the pre-registered protocol.

## Quickstart

```bash
# project venv (Python 3.13, uv)
uv venv --python 3.13 D:/SKULD/.venv
uv pip install --python D:/SKULD/.venv/Scripts/python.exe \
    dukascopy-python numpy pandas pyarrow polars scipy scikit-learn lightgbm statsmodels arch matplotlib tqdm pytest

# 1) data (Dukascopy API v1 through dukascopy_python)
python scripts/download_data.py --tf 1d --side bid --workers 6
python scripts/download_data.py --tf 1d --side ask --workers 6
python scripts/download_data.py --tf 1h --side bid --workers 5

# 2) panels (features + labels, per instrument)
python scripts/build_panel.py --tf 1d --workers 4
python scripts/build_panel.py --tf 1h --workers 4

# 3) baselines + heads (purged walk-forward folds, 1d)
python scripts/build_baselines.py --tf 1d --workers 5
python scripts/run_heads.py --tf 1d --horizons 1 5 20 --seeds 0 --workers 2 --n-jobs 4

# 4) evaluation
python scripts/eval_heads.py --tf 1d --horizons 1 5 20       # proper scores per head
python scripts/econ_xsec.py --tf 1d --horizons 1 5 20          # rank-IC + long/short portfolios
python scripts/final_strategy.py --seeds 0                     # SKULD-CS-MU-BLEND v1 (primary economic result)

# tests
python -m pytest tests -q
```

## Layout

| path | role |
|---|---|
| `src/skuld/universe.py` | 93 instruments (FX 17+30, metals 4+6, indices 15, commodities 10, crypto 8, bonds 3) |
| `src/skuld/data.py` | Dukascopy download + validation + manifests (`data/bars/{tf}/{code}/`) |
| `src/skuld/features.py` | 42 causal features (returns, candle geometry, vol, momentum, volume, time) |
| `src/skuld/features_cs.py` | 20 cross-sectional features (per-date ranks, market aggregates) |
| `src/skuld/labels.py` | forward returns, z-scores, direction, triple barrier, excursions `M_h`, `m_h` |
| `src/skuld/panel.py` | per-instrument supervised panels (`data/panel/{tf}/{code}.parquet`) |
| `src/skuld/splits.py` | purged walk-forward folds (embargo = h bars per instrument) |
| `src/skuld/metrics.py` | CRPS, pinball, PIT, Brier, log-loss, ECE, DM-HAC, PSR, DSR, block bootstrap |
| `src/skuld/calib.py` | PIT diagnostics, scale calibrator, split-conformal intervals |
| `src/skuld/models/` | heads (LightGBM), baselines (GARCH-t, constant quantiles) |
| `scripts/` | download, panel build, baselines, heads, evaluation, final strategy, meta-label, calibration |
| `reports/` | dated JSON/Markdown measurement outputs |
| `docs/` | `CONTRACTS.md`, `DESIGN.md`, `RESULTS.md` |

## Key facts

- Dukascopy `dukascopy_python==7.0.0`: API **v1** (`freeserv.dukascopy.com`) works; API v2 (`jetta.dukascopy.com`)
  returns HTTP 403 from this host. Candles are UTC OHLCV (open/high/low/close/volume), BID and ASK sides.
- Validation drops (never repairs) invalid bars: 0 invalid over 249k daily + 3.2M hourly bars at first pass
  (57 instruments); universe extended to 93 instruments on 2026-12-20.
- Non-crypto daily bars drop Saturday/Sunday fragments of the 24/5 session; crypto keeps 7 days.
- Everything is strictly causal; labels look forward by construction and splits purge `h` bars per instrument.

See `docs/RESULTS.md` for the measured verdicts (gates G1-G5) and `docs/DESIGN.md` for the protocol.
