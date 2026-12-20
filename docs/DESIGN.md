# SKULD — Design & pre-registered evaluation plan

Status: v1, frozen 2026-12-20 (before any model was fitted). Update via a dated section, never silently.

## 1. Purpose

Forecast, from OHLCV bars only, three objects at horizon `T+H` (H bars):

1. **Trend** — direction / triple-barrier class at T+H (probability).
2. **Return** — the conditional distribution of `r_H = log(C_{T+H}/C_T)`.
3. **Candles** — the OHLC envelope at T+H: quantile bands for the upside excursion
   `M_H = max_{1..h} log(High/C_T)` and downside excursion `m_H = min_{1..h} log(Low/C_T)`,
   from which the fan chart (and a coherent OHLC bar) is composed.

Core hypothesis: the three outputs are three *reads* of one conditional distribution
`P(OHLC_{T+1..T+H} | X_T)` — they must be mutually coherent by construction
(`high >= max(open, close) >= low`).

## 2. Data (measured 2026-12-20)

- Source: Dukascopy Bank SA via `dukascopy_python==7.0.0`, API v1
  (`freeserv.dukascopy.com/2.0/index.php`, path `chart/json3`); API v2 (`jetta.dukascopy.com`)
  returned HTTP 403 from this host and is not used.
- Universe: **57 instruments** — FX majors 7, FX crosses 10, metals 4, indices 15,
  commodities 10, crypto 8, bonds 3 (`skuld/universe.py`).
- Partitions: `1d` BID + ASK (spread estimation) and `1h` BID.
- Footprint after validation:
  - `1d`: **249 161 bars**, 0 invalid, 0 duplicate, 2003-05-04 → 2026-12-18.
  - `1h`: **3 229 765 bars**, 0 invalid, 0 duplicate, 2015-01-01 → 2026-12-18 (crypto to 12-20).
- Validation (`skuld/data.py::validate_bars`): duplicates dropped, OHLC coherence
  (`high >= max(open,close)`, `low <= min(open,close)`, `high >= low`), positivity, volume ≥ 0.
  Invalid rows are dropped and counted (0 so far), never repaired.
- Daily bars are UTC calendar-day aggregations: for 24/5 instruments the Sat/Sun fragments
  of the 24/5 session are dropped in panel construction; crypto keeps 7 days.
- Measured spread (median, 1d closes bid vs ask, last 3y): FX 0.36–1.9 bps, indices 0.7–6 bps,
  metals 1.8–12 bps, crypto 7–700 bps (class medians: fx 1.01, fx_cross 1.28, index 3.01,
  metal 6.10, bond 4.21, commodity 14.07, crypto 96.6). Used in economic gates.

## 3. Features and labels (contracts in `docs/CONTRACTS.md`)

- **Features** (`skuld/features.py`, strictly causal, 45 columns): multi-horizon log returns,
  candle geometry (body/wicks/range/gap), volatility (realized, Parkinson, Garman–Klass,
  ATR%, vol-of-vol, range ratio), momentum (RSI, Stochastic, MACD hist, Bollinger z, SMA ratio,
  z-scores, drawdown/drawup), volume, UTC calendar terms, plus asset-class dummies and the
  instrument code as LightGBM categorical.
- **Labels** (`skuld/labels.py`) per horizon h: `r_h`, `z_h = r_h/(σ_t√h)` winsorized ±10,
  `dir_h`, `tb_h` (triple barrier ±k·σ_t√h, k=1.0; +1 bull / −1 bear / 0 hold / −2 ambiguous),
  `M_h`, `m_h` (excursions).
- Horizons: 1d → {1, 3, 5, 10, 20}; 1h → {1, 4, 12, 24, 48}. Evaluation anchors: 1d {1, 5, 20},
  1h {1, 12, 48}.

## 4. Heads and models

| Head | Target | Model | Output |
|---|---|---|---|
| ① Trend | `tb_h` 3-class (and `dir_h`) | LightGBM multiclass + isotonic/Platt calibration | P(bull/hold/bear) |
| ② Return & vol | `z_h`; realised vol | LightGBM Huber/quantile for μ and quantiles; HAR-RV + GARCH(1,1) for σ, GBM on |residual| | Student-t(μ,σ,ν) + quantile grid |
| ③ Candles | `M_h`, `m_h` scaled by σ_t√h | LightGBM quantile regression (α = .05,.1,.25,.5,.75,.9,.95) | fan chart OHLC |

Baselines to beat (per head, same folds):
- B0 persistence / unconditional base rate;
- B1 GARCH(1,1)-t (vol only, per instrument, refit on train);
- B2 HAR-RV-like shrunk vol (rolling std + |r| averages);
- B3 LightGBM without context features (feature ablation);
- B4 zero-shot candle models are out of scope of the primary gates (already falsified in
  prior work: TSFM 0/160, Kronos IC +0.022).

## 5. Splits (purged walk-forward)

- Daily folds (`skuld/splits.py`): test blocks 2016–17, 2018–19, 2020–21, 2022–23, 2024–26;
  expanding train up to the fold's `train_end`, then per-instrument purge of `h` bars so no
  training label reaches into the test window (embargo = h bars by construction).
- Hourly folds: test 2021–22, 2023–24, 2025–26; train expanding from 2015.
- Early stopping: last 15 % of each train window by time (never the test window).
- Normalisation: features are scale-free by construction; no train statistics are used outside
  the labels' σ_t (computed causally). Any future normalisation must be fit on train only.

## 6. Metrics and pre-registered gates

| Gate | Object | Pass criterion (pre-registered) |
|---|---|---|
| G1 | Trend | pooled out-of-sample log-loss better than base-rate by DM-HAC p < 0.05 (HAC lag h−1) and ECE < 0.05 in ≥ 3 of 5 daily folds |
| G2 | Return | CRPS better than GARCH-t baseline, DM-HAC p < 0.05; pinball(q10/q50/q90) reported |
| G3 | Candles | 80 % band empirical coverage ∈ [0.75, 0.85] and 95 % band ∈ [0.90, 0.97] on pooled test; pinball better than constant-range baseline |
| G4 | Economics | long/short rule from ① / ② with spread cost: net Sharpe and DSR ≥ 0.95 over the number of tested variants; beats B&H, SMA200 and TSMOM baselines on the same folds |
| G5 | Honesty | every number reported with fold breakdown, n, seeds (10+ seeds for stochastic models); null results reported as such |

A gate that fails is a **negative result** and is reported as-is: the deliverable is a measured
verdict, not a promise.

## 7. Repository layout

```
D:/SKULD
├─ src/skuld/     data.py universe.py features.py labels.py panel.py splits.py metrics.py
│                 models/ (trend, return_vol, candles, baselines, compose) evaluate.py
├─ scripts/       download_data.py build_panel.py train_*.py evaluate_*.py
├─ tests/         pytest suites (data, features, labels, metrics, splits, models)
├─ data/bars/     validated OHLCV parquet + manifests (gitignored)
├─ data/panel/    feature+label partitions (gitignored)
├─ reports/       dated JSON/CSV/MD measurement outputs
└─ docs/          CONTRACTS.md, DESIGN.md, RESULTS.md, WAVES.md
```


## 8. Final protocol — SKULD-CS-MU-BLEND v1 (frozen 2026-12-20, after exploratory phase)

After the gate phase showed no time-series directional edge (G1/G4), the working edge was looked for in
the cross-section. The protocol below was frozen before the seed-1 robustness run and implemented in
`scripts/final_strategy.py`:

- score = mean of cross-sectional percentile ranks of `mu_z` (Huber head on `z_h`) at h=5 and h=20,
  centred (−0.5); per-instrument EMA (halflife 5 daily observations).
- universe = median spread ≤ 15 bps AND class ∈ {fx, fx_cross, index, crypto}.
- rebalance every 5th date of the pooled OOS test calendar (hold `r_h5`), top/bottom 15 % per side
  (min 1), inverse-vol weighted within each leg (`scale = σ_t·√5`), each leg gross 0.5.
- costs = Σ |Δw| · 0.5 · spread_bps · 1e-4 per rebalance (measured BID/ASK spreads, no slippage).
- evaluated on the 5 purged walk-forward test folds (2016-2026), reported for seeds 0 and 1 and the
  ensemble of their rank scores, with permutation null and DSR over 15/30/50 trials.

## 9. Changelog

- 2026-12-20 (morning): v1 frozen on the 57-instrument universe (1d 249 161 bars, 1h 3 229 765 bars).
- 2026-12-20 (afternoon): universe extended to 93 instruments (36 FX crosses + 6 cross-metals), hourly
  panel rebuilt (5 327 660 rows). Pre-registered gates written for 57 instruments; final numbers use 93.
  Exploratory phase: cross-sectional ranks/portfolios, weighting schemes, class filters, meta-labeling,
  calibration diagnostic. Final protocol frozen (section 8) before the seed-1 run. Results: `docs/RESULTS.md`.
