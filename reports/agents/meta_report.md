# SKULD — Meta-labeling report (1d)

Date: 2026-12-20 · script: `scripts/meta_label.py` · tests: `tests/test_meta_label.py` · JSON: `reports/meta_label_1d.json`

## 1. Methods

- **Primary rules** (computed per instrument from `close`, strictly causal):
  - `sma200`: `primary_sign = +1` if `close > SMA200` else `-1`, SMA200 = 200-bar rolling mean (`min_periods=200`).
  - `tsmom`: `primary_sign = sign(close_t / close_{t-252} - 1)`.
  - Rows where the lookback is undefined (warm-up) are excluded from train and test.
- **Meta label**: `y = 1` if `(primary_sign * r_h - cost) > 0` else `0`, with `cost = 0.5 * spread_bps_med * 1e-4` per trade (`data/spreads.csv`, median spread by code; missing spread filled with the cross-sectional median). `r_h` is the panel forward log return at horizon `h`.
- **Features**: `FEATURE_COLS` (42) + `CS_FEATURES` (20, via `add_cs_features` applied once on the full panel before splitting) + categorical `code`/`cls` = 64 predictors (`skuld.models.common.make_X`).
- **Model**: LightGBM binary classifier, same params as the heads (`num_leaves=63, lr=0.05, n_estimators=600, min_child_samples=200, subsample=0.8/freq 1, colsample=0.8, reg_lambda=1.0`), `n_jobs=3`, `seed=0`, early stopping (50 rounds) on an inner chronological validation split = last 15 % of the purged training window (`inner_val_split`).
- **Splits**: `skuld.splits.FOLDS_1D` f1..f5 (test blocks 2016-17, 2018-19, 2020-21, 2022-23, 2024-26), `split_panel` with per-instrument purge `ix <= first_test_ix - h - 1`, horizon `h ∈ {1, 5, 20}`.
- **Outputs**: `out/meta/1d/h{h}/{fold}_s0.parquet` with columns `rule, fold, ts, code, cls, ix, p_meta, primary_sign, r_h, spread_bps_med` (both rules stacked in one file; `rule` is an added disambiguating column — see Issues). 30 fits total (2 rules × 3 horizons × 5 folds), all `status=ok`.
- **Evaluation** (net of spread costs): for each fold, rebalance dates = `sorted(test dates)[::h]`; per date and variant, `w_i = primary_sign_i * 1[p_meta_i >= tau] / n_active` (0 if no active instrument), `sum |w_i| = 1`; `P&L_t = Σ_i w_i,t r_h,i,t − Σ_i |w_i,t − w_i,t−1| * 0.5 * spread_bps_i * 1e-4` (previous weights carried across folds, 0 before the first date). Metrics: annualized Sharpe (`ppy = 252/h`), t-stat (`mean/(std/√n)`), annualized arithmetic return/vol, mean turnover, PSR (`skuld.metrics.psr`), cumulative compound net return, per-fold Sharpe. Variants: `primary_raw` (no meta filter, tau = 0), `tau ∈ {0.50, 0.55, 0.60, 0.65}`, `top_frac ∈ {0.50, 0.30}` (per-date cross-sectional top-k by `p_meta`, `k = round(frac * n)`), and baseline `always_long` (all instruments long, equal weight). Results pooled across the 5 folds: n = 3740 / 749 / 188 periods for h = 1 / 5 / 20.

## 2. Counts trained per fold × horizon × rule

`label_rate_train` is the meta-label base rate on the purged train set; `auc_test` is test ROC-AUC of `p_meta` against the meta-label.

| h | fold | rule | n_train | n_val | n_test | label_rate_train | auc_test | best_iter |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | f1 | sma200 | 125698 | 18901 | 33205 | 0.482 | 0.538 | 31 |
| 1 | f1 | tsmom | 122243 | 18352 | 33096 | 0.482 | 0.518 | 34 |
| 1 | f2 | sma200 | 158902 | 23859 | 37076 | 0.481 | 0.522 | 43 |
| 1 | f2 | tsmom | 155339 | 23311 | 36544 | 0.481 | 0.530 | 45 |
| 1 | f3 | sma200 | 195969 | 29447 | 40033 | 0.480 | 0.524 | 40 |
| 1 | f3 | tsmom | 191873 | 28835 | 39927 | 0.481 | 0.523 | 42 |
| 1 | f4 | sma200 | 235999 | 35463 | 43572 | 0.481 | 0.523 | 69 |
| 1 | f4 | tsmom | 231799 | 34771 | 43244 | 0.482 | 0.524 | 44 |
| 1 | f5 | sma200 | 279563 | 41976 | 71572 | 0.481 | 0.528 | 64 |
| 1 | f5 | tsmom | 275034 | 41309 | 71145 | 0.481 | 0.526 | 44 |
| 5 | f1 | sma200 | 125438 | 18830 | 33205 | 0.493 | 0.516 | 11 |
| 5 | f1 | tsmom | 121983 | 18344 | 33096 | 0.497 | 0.518 | 16 |
| 5 | f2 | sma200 | 158642 | 23847 | 37076 | 0.492 | 0.516 | 15 |
| 5 | f2 | tsmom | 155079 | 23302 | 36544 | 0.495 | 0.508 | 19 |
| 5 | f3 | sma200 | 195669 | 29412 | 40033 | 0.489 | 0.527 | 15 |
| 5 | f3 | tsmom | 191573 | 28800 | 39927 | 0.493 | 0.512 | 11 |
| 5 | f4 | sma200 | 235687 | 35387 | 43572 | 0.491 | 0.530 | 11 |
| 5 | f4 | tsmom | 231495 | 34767 | 43244 | 0.495 | 0.520 | 14 |
| 5 | f5 | sma200 | 279219 | 41951 | 71200 | 0.492 | 0.530 | 28 |
| 5 | f5 | tsmom | 274694 | 41206 | 70773 | 0.495 | 0.535 | 18 |
| 20 | f1 | sma200 | 124463 | 18674 | 33205 | 0.498 | 0.508 | 3 |
| 20 | f1 | tsmom | 121008 | 18188 | 33096 | 0.498 | 0.520 | 4 |
| 20 | f2 | sma200 | 157667 | 23678 | 37076 | 0.497 | 0.511 | 12 |
| 20 | f2 | tsmom | 154105 | 23137 | 36544 | 0.495 | 0.504 | 5 |
| 20 | f3 | sma200 | 194544 | 29213 | 40033 | 0.491 | 0.549 | 2 |
| 20 | f3 | tsmom | 190453 | 28606 | 39927 | 0.492 | 0.522 | 2 |
| 20 | f4 | sma200 | 234517 | 35217 | 43572 | 0.493 | 0.508 | 1 |
| 20 | f4 | tsmom | 230355 | 34620 | 43244 | 0.493 | 0.503 | 2 |
| 20 | f5 | sma200 | 277943 | 41743 | 69805 | 0.494 | 0.532 | 1 |
| 20 | f5 | tsmom | 273419 | 41045 | 69378 | 0.497 | 0.542 | 1 |

Mean test AUC: h=1 sma200 0.527 / tsmom 0.524; h=5 sma200 0.524 / tsmom 0.518; h=20 sma200 0.522 / tsmom 0.518. Best iteration collapses to 1–12 for h=20 (early stopping fires almost immediately).

## 3. Results table (net of spread costs)

`n` = number of rebalance periods pooled over f1..f5; `turn` = mean per-period portfolio turnover `Σ_i |Δw_i|`; `act` = mean fraction of instruments active; `cum` = cumulative compound net return; last column = per-fold Sharpes f1/f2/f3/f4/f5. `—` = no active instrument (flat portfolio, Sharpe undefined). All values rounded to 3 decimals (`reports/meta_label_1d.json` holds full precision).

| rule | h | variant | param | n | Sharpe | t | ann_ret | ann_vol | turn | PSR | cum | act | f1/f2/f3/f4/f5 Sharpe |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| always1 | 1 | always_long |  | 3740 | -0.922 | -3.553 | -0.284 | 0.308 | 0.478 | 0.000 | -0.993 | 1.000 | 0.98/-0.71/0.18/-1.97/-1.85 |
| sma200 | 1 | primary_raw (no meta) | 0.00 | 3740 | -1.150 | -4.430 | -0.305 | 0.266 | 0.531 | 0.000 | -0.994 | 1.000 | -0.16/-0.16/-0.40/-1.98/-2.62 |
| sma200 | 1 | tau | 0.50 | 3740 | -1.172 | -4.515 | -0.284 | 0.242 | 1.249 | 0.000 | -0.990 | 0.312 | -0.03/-0.02/-0.37/-2.52/-1.79 |
| sma200 | 1 | tau | 0.55 | 3740 | -0.663 | -2.553 | -0.102 | 0.154 | 0.474 | 0.006 | -0.815 | 0.029 | -0.42/-0.31/-0.28/-0.90/-0.94 |
| sma200 | 1 | tau | 0.60 | 3740 | -0.399 | -1.535 | -0.013 | 0.033 | 0.014 | 0.037 | -0.182 | 0.001 | 0.66/-0.61/0.45/-0.02/-0.65 |
| sma200 | 1 | tau | 0.65 | 3740 | — | — | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | —/—/—/—/— |
| sma200 | 1 | top_frac | 0.50 | 3740 | -1.435 | -5.528 | -0.408 | 0.285 | 0.966 | 0.000 | -0.999 | 0.509 | -0.19/-0.22/-0.46/-2.76/-3.26 |
| sma200 | 1 | top_frac | 0.30 | 3740 | -0.986 | -3.799 | -0.311 | 0.315 | 1.174 | 0.000 | -0.995 | 0.302 | -0.01/-0.07/-0.21/-2.54/-2.03 |
| tsmom | 1 | primary_raw (no meta) | 0.00 | 3732 | -0.967 | -3.720 | -0.247 | 0.256 | 0.515 | 0.000 | -0.984 | 1.000 | -0.33/0.07/0.08/-1.69/-3.22 |
| tsmom | 1 | tau | 0.50 | 3732 | -1.555 | -5.983 | -0.322 | 0.207 | 1.209 | 0.000 | -0.994 | 0.313 | -0.83/-0.52/-0.46/-2.67/-2.51 |
| tsmom | 1 | tau | 0.55 | 3732 | -0.938 | -3.608 | -0.132 | 0.141 | 0.399 | 0.000 | -0.878 | 0.033 | -0.86/-0.62/0.17/-1.76/-0.92 |
| tsmom | 1 | tau | 0.60 | 3732 | -0.395 | -1.522 | -0.015 | 0.038 | 0.014 | 0.033 | -0.211 | 0.001 | 0.69/-0.67/—/-0.69/0.15 |
| tsmom | 1 | tau | 0.65 | 3732 | — | — | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | —/—/—/—/— |
| tsmom | 1 | top_frac | 0.50 | 3732 | -1.511 | -5.816 | -0.414 | 0.274 | 0.933 | 0.000 | -0.999 | 0.509 | -0.68/-0.27/-0.35/-2.68/-3.92 |
| tsmom | 1 | top_frac | 0.30 | 3732 | -1.114 | -4.286 | -0.330 | 0.296 | 1.110 | 0.000 | -0.996 | 0.303 | -0.50/-0.42/-0.44/-2.91/-1.85 |
| always1 | 5 | always_long |  | 749 | -0.360 | -1.387 | -0.100 | 0.277 | 0.893 | 0.080 | -0.874 | 1.000 | 0.94/-0.47/0.92/-1.43/-0.97 |
| sma200 | 5 | primary_raw (no meta) | 0.00 | 749 | -0.243 | -0.935 | -0.059 | 0.244 | 0.971 | 0.177 | -0.735 | 1.000 | -0.25/0.04/-0.30/0.05/-0.74 |
| sma200 | 5 | tau | 0.50 | 749 | -0.281 | -1.082 | -0.058 | 0.205 | 1.291 | 0.144 | -0.689 | 0.333 | 0.17/0.05/-0.16/-0.17/-0.79 |
| sma200 | 5 | tau | 0.55 | 749 | 0.243 | 0.937 | 0.034 | 0.138 | 0.534 | 0.826 | 0.430 | 0.024 | 0.63/-0.88/0.51/-0.05/0.30 |
| sma200 | 5 | tau | 0.60 | 749 | -0.076 | -0.294 | -0.000 | 0.006 | 0.011 | 0.373 | -0.007 | 0.000 | —/—/—/—/-0.14 |
| sma200 | 5 | tau | 0.65 | 749 | — | — | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | —/—/—/—/— |
| sma200 | 5 | top_frac | 0.50 | 749 | -0.217 | -0.838 | -0.055 | 0.253 | 1.221 | 0.202 | -0.728 | 0.510 | -0.23/-0.12/0.29/-0.22/-0.95 |
| sma200 | 5 | top_frac | 0.30 | 749 | -0.292 | -1.127 | -0.086 | 0.293 | 1.312 | 0.130 | -0.854 | 0.303 | -0.01/-0.25/-0.31/0.58/-1.00 |
| tsmom | 5 | primary_raw (no meta) | 0.00 | 747 | -0.278 | -1.069 | -0.067 | 0.239 | 0.955 | 0.141 | -0.759 | 1.000 | -0.20/-1.11/0.23/0.32/-0.63 |
| tsmom | 5 | tau | 0.50 | 747 | -0.168 | -0.648 | -0.034 | 0.200 | 1.263 | 0.259 | -0.549 | 0.404 | -0.55/-1.02/0.04/-0.37/0.59 |
| tsmom | 5 | tau | 0.55 | 747 | -0.022 | -0.086 | -0.002 | 0.084 | 0.502 | 0.466 | -0.077 | 0.027 | -0.37/0.65/-0.26/0.90/-0.49 |
| tsmom | 5 | tau | 0.60 | 747 | -0.310 | -1.192 | -0.009 | 0.030 | 0.037 | 0.098 | -0.136 | 0.001 | -0.78/-0.36/—/—/— |
| tsmom | 5 | tau | 0.65 | 747 | — | — | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | —/—/—/—/— |
| tsmom | 5 | top_frac | 0.50 | 747 | -0.136 | -0.524 | -0.034 | 0.251 | 1.203 | 0.299 | -0.628 | 0.510 | -0.32/-0.95/0.21/0.14/0.03 |
| tsmom | 5 | top_frac | 0.30 | 747 | -0.043 | -0.165 | -0.012 | 0.276 | 1.293 | 0.435 | -0.522 | 0.303 | -0.51/-1.25/0.76/-0.41/0.44 |
| always1 | 20 | always_long |  | 188 | 0.108 | 0.417 | 0.035 | 0.328 | 0.558 | 0.661 | -0.268 | 1.000 | 1.13/-0.13/0.49/-0.60/0.23 |
| sma200 | 20 | primary_raw (no meta) | 0.00 | 188 | 0.306 | 1.183 | 0.082 | 0.267 | 0.771 | 0.884 | 0.989 | 1.000 | 0.31/-0.84/0.47/0.93/0.43 |
| sma200 | 20 | tau | 0.50 | 188 | 0.259 | 1.000 | 0.040 | 0.155 | 0.832 | 0.876 | 0.547 | 0.183 | 0.65/-0.39/0.73/-0.48/0.20 |
| sma200 | 20 | tau | 0.55 | 188 | 0.149 | 0.574 | 0.004 | 0.029 | 0.157 | 0.718 | 0.060 | 0.011 | —/0.35/-0.58/—/— |
| sma200 | 20 | tau | 0.60 | 188 | -0.347 | -1.339 | -0.005 | 0.015 | 0.032 | 0.001 | -0.076 | 0.000 | —/-0.82/-0.58/—/— |
| sma200 | 20 | tau | 0.65 | 188 | — | — | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | —/—/—/—/— |
| sma200 | 20 | top_frac | 0.50 | 188 | 0.406 | 1.567 | 0.110 | 0.270 | 1.082 | 0.956 | 2.083 | 0.511 | 0.43/-0.88/0.49/0.95/0.76 |
| sma200 | 20 | top_frac | 0.30 | 188 | 0.407 | 1.572 | 0.130 | 0.320 | 1.182 | 0.961 | 2.498 | 0.307 | 0.93/-0.83/0.60/0.96/0.65 |
| tsmom | 20 | primary_raw (no meta) | 0.00 | 188 | 0.460 | 1.775 | 0.136 | 0.296 | 0.718 | 0.967 | 2.989 | 1.000 | -0.18/0.06/0.70/0.89/0.69 |
| tsmom | 20 | tau | 0.50 | 188 | 0.579 | 2.237 | 0.133 | 0.229 | 1.069 | 0.997 | 4.086 | 0.229 | 0.52/0.58/0.63/0.32/0.79 |
| tsmom | 20 | tau | 0.55 | 188 | -0.365 | -1.409 | -0.030 | 0.084 | 0.065 | 0.012 | -0.402 | 0.005 | —/-0.86/-0.58/—/— |
| tsmom | 20 | tau | 0.60 | 188 | — | — | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | —/—/—/—/— |
| tsmom | 20 | tau | 0.65 | 188 | — | — | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | —/—/—/—/— |
| tsmom | 20 | top_frac | 0.50 | 188 | 0.709 | 2.739 | 0.233 | 0.328 | 1.078 | 0.999 | 14.293 | 0.517 | -0.18/0.13/1.05/1.28/0.86 |
| tsmom | 20 | top_frac | 0.30 | 188 | 0.711 | 2.746 | 0.231 | 0.325 | 1.217 | 0.999 | 13.692 | 0.314 | 0.15/0.12/0.94/1.27/0.94 |

## 4. Verdict

Meta-labeling does not deliver a usable, robust edge here: test AUC is only ~0.50–0.55 across all folds/horizons (best iteration often 1–5 at h=20), so the meta-model barely separates "primary rule was right net of cost" from chance. At h=1 every variant loses (Sharpe −0.4 to −1.5, gross of nothing — negative net of costs; `always_long` is also −0.92); at h=5 filtering does nothing beyond noise. The only encouraging cell is h=20: `tsmom` `top_frac 0.50/0.30` reaches Sharpe 0.71 (t ≈ 2.74, PSR 0.999, n=188 periods) vs 0.46 unfiltered, and `sma200` `top_frac` 0.41 vs 0.31 — positive in 4–5 of 5 folds, but with only 188 overlapping-free periods, one pre-registered recipe tested across many variants (no DSR), and `tau ≥ 0.55` selecting <1–3 % of instruments, this is best read as a weak/noisy candidate rather than a pass; on the pre-registered G4 spirit (net Sharpe/DSR over tested variants beating baselines) the overall meta-labeling exercise is a null/negative result.

## 5. Issues / caveats

- **Extra `rule` column**: the brief fixes one output file per `(h, fold)` (`out/meta/1d/h{h}/{fold}_s0.parquet`) but asks for two primary rules; both rules are stacked in that file and a `rule` column was added so predictions can be attributed (the other columns match the brief exactly).
- **Threshold degeneracy**: `p_meta` is uncalibrated LightGBM output and its distribution is concentrated near 0.48–0.55; `tau=0.65` selects zero instruments in all 30 fits, `tau=0.60` selects ~0.05–0.1 % (a handful of rows, often within a single fold), and even `tau=0.55` covers 0.5–3 % of instruments. Those rows give NaN/meaningless Sharpe (flat portfolio) and should not be read as performance.
- **Evaluation universe includes crypto weekend dates**: for h=1/h=5 the rebalance dates include Sat/Sun, where only the 8 crypto instruments have rows, so `n_active` drops to ~8 and weights jump from ~1/57 to ~1/8 weekly. Combined with 96.6 bps median crypto spreads this creates large turnover (`turn ≈ 0.9–1.3` per period) and heavy drag on all h=1 baselines, including `always_long` (−0.92 Sharpe, cum −0.993); the recipe in the brief ("per date weights / n_active") produces this, it is not a bug in the P&L code, but it dominates the h=1/h=5 conclusions.
- **Short meta-model training**: early stopping on the last 15 % validation stops at iteration 1–12 for many h=5/h=20 fits (the meta-target has almost no learnable structure beyond base rate); `n_estimators` was not increased because early stopping selected it, and the pre-registered G5 "null results reported as such" applies.
- **Turnover continuity across folds**: previous weights are carried from the last rebalance date of fold f into the first of fold f+1 (folds are contiguous); turnover cost on that first date includes the transition. Per-fold Sharpes reset only for reporting.
- **Baseline `always_long`** is computed once per horizon on the union of valid test rows (first occurrence when rules' valid masks differ), equal weight `1/n` per date.

## 6. Reproduction

```
cd D:/SKULD
.venv/Scripts/python.exe scripts/meta_label.py --tf 1d --horizons 1 5 20 --workers 2 --n-jobs 3
.venv/Scripts/python.exe -m pytest tests/test_meta_label.py -q   # 4 passed
.venv/Scripts/python.exe -m pytest tests -q                      # 86 passed
```
