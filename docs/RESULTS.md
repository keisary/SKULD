# SKULD — Results (daily)

> **FINAL STATE — PHASE 2 (2026-12-22) — lire ce bloc d'abord ; le reste du fichier est
> l'historique (phase 1 + correction du 21/12).**
>
> Pipeline unifié `scripts/skuld_v3.py` (par défaut `--head rank`) → `reports/skuld_v3_1d.json`,
> rapport `docs/SKULD_V3_1D.md`. N=203 essais comptés (`docs/TRIALS.md`). Gates : **G1 PASS, G2
> PASS, G3 FAIL (h20), G4 PASS, G5 PASS, G6 PASS**.
>
> - **A volatilité** : σ_combo = HAR-RV × GJR-GARCH(1,1)-t (train-only). QLIKE 0.615/0.428 vs rv20
>   0.846/0.653 (`docs/EXP_VOL_V2.md`).
> - **B distribution** : r_h ~ t(ν)·s·σ_combo roll-forward — CRPS **0.012915 / 0.026024** vs GARCH
>   recal 0.013982 / 0.028241 ; cov90 0.8997 / 0.9019 ; PIT KS p≈0 (**limite**, 4 corrections
>   tentées sans gain : `EXP_DISTRIB_V3B/V3C`).
> - **C enveloppe** : quantiles empiriques roll-forward M/σ, A/σ — pinball M 0.003761 / 0.007951
>   vs ATR-14 0.004200 / 0.008866 ; joint 90/90 0.8211 / 0.8140 (`docs/EXP_ENVELOPE_V3.md`).
> - **D barrières** : Brier skill Platt +0.0015 h5 / **−0.0150 h20 → G3 FAIL** (`EXP_BARRIER2_V3.md`).
> - **E score CS adopté : tête lambdarank** (`EXP_RANK_CS.md`, `EXP_RANK_CONSOL.md`,
>   `EXP_RANK_VALIDATE.md`) — **P1_rank SR 2.288 h5** (t 6.44, α t 6.26, couvert roulant 2.291,
>   DSR@203 1.000, turnover 0.31, folds 0.90/1.23/2.73/3.34/2.94), h20 1.658 ; seed 1 2.038 ;
>   ensemble {0,1} 2.220 ; coûts ×2 **2.078** / ×3 **1.868** ; null permutation max **−0.279** vs
>   obs (0/100) ; sensibilité q/hl 2.286–2.515 (une variante 1.997) ; SPA/RC vs 0 p=0.0005 ; vs EW
>   long-only non rejeté (dominance risque-ajustée seulement).
> - **Limites ouvertes** : 1h non entraîné ; PIT ; G3 ; pas de modèle d'impact/capacité ni de
>   slippage réaliste (P&L = close + demi-spread, stress ×2/×3) ; **aucune preuve en réel**
>   (paper trading non fait). Voir `docs/CLOSING_PHASE2.md`.
> - Reproduce : `python scripts/skuld_v3.py --root D:/SKULD --horizons 5 20 --out reports/skuld_v3_1d.json`
>   (entraîne `out/preds_rank_s0` si absent) ; tests : `pytest tests -q -p no:warnings`.

Date: 2026-12-20. All numbers below are measured on disk by the scripts in `scripts/`
(reports in `reports/`); nothing is estimated. Test split: 5 purged walk-forward folds
(test blocks 2016-17, 2018-19, 2020-21, 2022-23, 2024-26; expanding train; per-instrument
purge of `h` bars, `skuld/splits.py`).

> **PHASE-2 CORRECTION (2026-12-21) — the phase-1 numbers below were produced by a flawed harness;
> read this block first.** Details: `docs/research/eval_audit.md`, `docs/research/return_vol.md`,
> `docs/research/direction.md`, `docs/research/candles.md`, `docs/PHASE2_PLAN.md`.
>
> 1. **Cross-sectional backtest**: `final_strategy.py` rebalanced on `dates[::5]` of the civil
>    calendar (24 % weekend dates → periods of 3–15 bars, overlapping/holed). Clean harness
>    (`src/skuld/evalp.py`, `scripts/eval_clean.py`: weekday grid, disjoint period returns on real
>    closes, simple-return P&L, measured costs, HAC): **Sharpe 0.907** seed 0 (0.933 ensemble)
>    instead of 1.124; **0.820** with the spread filter rebuilt pre-test (`data/spreads_pre2016.csv`);
>    **0.848** at cost ×2; DSR30 0.81. Against the passive equal-weight universe of the same filter
>    the strategy has **beta 1.149 (t 9.49), alpha t 0.78, hedged Sharpe 0.245 (t 0.87)** while the
>    passive EW earns Sharpe 0.999 (t 3.63). 173 trials counted → **DSR 0.62**. G4 is **not established**.
> 2. **GARCH baseline**: `baselines.garch_sigma_path` crashed on `cond.iloc[-1]` (arch≥8 returns an
>    ndarray) and silently fell back to constant vol + nu=8 for **every** fold/instrument. After the fix
>    (rebuilt `out/base`, refreshed preds, `reports/eval_1d.json`), on matched rows: head CRPS
>    0.00607 / 0.01374 / 0.02787 vs real GARCH-t 0.00609 / 0.01370 / 0.02770 (DM p 0.075 / 0.32 / 0.011);
>    GARCH coverage 0.902 vs head 0.885–0.888. **G2 is a tie at h=1/5 and a loss at h=20 → FAIL.**
> 3. Direction (G1) stays FAIL; the triple-barrier 3-class gain is a volatility read
>    (`p_tb_hold` corr −0.76 with predicted vol). Candles (G3): joint 90/90 coverage 0.78 vs 0.81;
>    head skill significant only at h=1; ATR-14-normalised baseline beats the head at h=5/h=20.
> 4. Phase-2 experiments (calibration, real-GARCH head, ATR-14 candles, beta-neutral variant) are
>    in `docs/EXP_*.md` and `reports/*v2*.json`.

## 0. Data built from scratch (Dukascopy, `dukascopy_python==7.0.0`, API v1)

| timeframe | instruments | raw bars | invalid dropped | panel rows (features+labels) |
|---|---:|---:|---:|---:|
| 1d | 93 | 441 865 | 2 (NZD-JPY, high<open) | 369 821 |
| 1h | 93 | 5 413 405 | 0 | 5 327 660 |

- Universe: FX majors 7, FX crosses 40, metals 10, indices 15, commodities 10, crypto 8, bonds 3
  (`skuld/universe.py`; extended from 57 to 93 on 2026-12-20 before the final model run).
- Validation: duplicates dropped, OHLC coherence enforced (invalid rows dropped and counted, never
  repaired). Non-crypto daily bars are Monday-Friday (Sat/Sun fragments of the 24/5 session dropped);
  crypto keeps 7 days.
- Spreads measured from BID/ASK 1d closes (last 3y, median): fx 1.0 bps, fx_cross 2.3, index 3.0,
  metal 6.7, bond 4.2, commodity 14.1, crypto 96.6. **78 of 93 instruments have median spread ≤ 15 bps.**
- Contracts and pre-registered gates: `docs/CONTRACTS.md`, `docs/DESIGN.md`.

## 1. Head-level out-of-sample results (dense daily panel, 93 instruments, seed 0)

Pooled over the 5 test folds; metrics vs the same-fold training baseline.

| head | target | OOS metric | h=1 | h=5 | h=20 |
|---|---|---|---|---|---|
| ① trend (binary dir) | P(r_h > 0) | log-loss vs base rate | **0.6911** vs 0.6930 (p=0.016) | 0.6922 vs 0.6926 (p=0.94) | 0.6921 vs 0.6920 (p=0.17) |
| ① trend (binary dir) | accuracy | acc vs base | 0.522 vs 0.510 | 0.514 vs 0.519 | 0.526 vs 0.527 |
| ① trend (3-class TB) | bear/hold/bull | accuracy vs base distribution | **0.458** vs 0.401 | **0.436** vs 0.377 | **0.415** vs 0.365 |
| ② return | r_h distribution | CRPS vs unconditional / GARCH(1,1)-t | **0.00630** / 0.00638 / 0.00681 | **0.01427** / 0.01438 / 0.01525 | **0.02888** / 0.02912 / 0.03063 |
| ② return | 90 % band | empirical coverage (nominal 0.90) | 0.887 | 0.888 | 0.885 |
| ③ candles M (up) | pinball mean vs base | — | **0.00178** vs 0.00185 | **0.00410** vs 0.00420 | **0.00873** vs 0.00887 |
| ③ candles m (down) | pinball mean vs base | — | **0.00191** vs 0.00197 | 0.00438 vs 0.00444 (p=0.72) | 0.00895 vs 0.00901 (p=0.86) |

Head CRPS beats GARCH(1,1)-t at all three horizons (DM-HAC on daily loss differences: h1 stat −20.7,
h5 −13.5, h20 −6.3; all p < 1e-9). Calibration is imperfect: PIT is not uniform (KS p ≈ 0) and the
90 % band covers ~0.886 instead of 0.90; the calibration diagnostic (`reports/calibration_diag_1d.md`)
shows a per-horizon scale factor (s ≈ 1.00-1.17) fitted out-of-sample moves coverage to 0.90-0.91
without changing pinball materially. It was not folded into the production head run.

## 2. Cross-sectional skill (out-of-sample, daily)

Daily cross-sectional rank IC of head scores vs `r_h` (all instruments with spread ≤ 15 bps):

| score | h=5 | h=20 |
|---|---|---|
| `mu_z` (Huber mean of z) | +0.027 (t 3.7) | +0.049 (t 3.5) |
| `qz_50` (median quantile) | +0.036 (t 4.6) | +0.068 (t 4.6) |
| `p_dir` (direction prob.) | +0.036 (t 4.5) | +0.061 (t 4.3) |

Per-class IC is concentrated in FX crosses (+0.031, t 4.0, in the 93-instrument universe), crypto
(+0.055, t 4.1), indices (+0.018, t 1.7); metals and commodities are flat-to-negative. The
cross-sectional signal is the economically useful output of the model; the time-series direction head
is not (section 1, gate G1).

## 3. Pre-registered gates (docs/DESIGN.md §6) — verdicts

| gate | verdict | measured |
|---|---|---|
| G1 trend | **FAIL (direction) / partial (TB)** | binary direction ≈ base rate at h=5/20; TB 3-class accuracy +4-6 pp (volatility-informed, not tradable direction alone) |
| G2 return | **PASS** | CRPS < GARCH-t at h=1/5/20, DM p < 1e-9 |
| G3 candles | **PARTIAL** | M pinball better at all h; m pinball only h=1; 90 % coverage 0.885-0.888 < 0.90 and PIT non-uniform → calibration gate not met as written (fix diagnosed) |
| G4 economics | **FAIL for time-series rule; PASS for the cross-sectional protocol below** | ①/② long-short in time series: no net edge (best Sharpe ≈ 0.2-0.5, t < 2); cross-sectional protocol: table below |
| G5 honesty | reported | folds, seeds, n, null tests below |

## 4. Primary economic result — SKULD-CS-MU-BLEND v1

Protocol (frozen before the seed-1 run, implemented in `scripts/final_strategy.py`):

- score = mean of cross-sectional percentile ranks of `mu_z` at h=5 and h=20, centred (−0.5), per
  instrument EMA-smoothed (halflife 5 daily observations);
- universe: median spread ≤ 15 bps AND class ∈ {fx, fx_cross, index, crypto};
- rebalance every 5th date of the pooled test calendar (holding `r_h5`); top/bottom 15 % each side
  (min 1 name), inverse-volatility weighted within each leg using `scale = σ_t·√5`, dollar-neutral
  (each leg 0.5 gross);
- costs: Σ |Δw| · 0.5 · spread_bps · 1e-4 per rebalance (measured spreads, no slippage);
- OOS folds f1..f5 = 2016-01 → 2026-12; 571 rebalance periods; `ppy = 252/5`.

| run | Sharpe | t | ann. ret | ann. vol | max DD | turnover | PSR | DSR(15/30/50) | Sharpe 95 % CI (block boot.) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| seed 0 | **1.124** | 3.78 | +7.4 % | 6.6 % | −17.8 % | 0.48 | 0.9997 | 0.967 / 0.941 / 0.916 | [0.52, 1.89] |
| seed 1 | **1.096** | 3.69 | +6.7 % | 6.1 % | −12.9 % | 0.53 | 1.000 | 0.965 / 0.937 / 0.909 | [0.53, 1.81] |
| seeds {0,1} ensemble | 1.075 | 3.62 | — | — | — | — | — | — / 0.925 / — | — |

Per-fold Sharpe (seed 0): f1 0.85 · f2 2.13 · f3 1.60 · f4 −0.15 · f5 2.32.
(seed 1): f1 1.11 · f2 1.42 · f3 1.44 · f4 +0.15 · f5 1.84 — all five folds positive.

Yearly net returns (seed 0): 2016 +3.2 %, 2017 +7.0 %, 2018 +8.2 %, 2019 +9.4 %, 2020 +20.2 %,
2021 +14.9 %, **2022 −12.3 %**, 2023 +10.5 %, 2024 +7.5 %, 2025 +14.5 %, 2026 +4.5 %.
Ten of eleven years positive; the single bad year is the 2022 trend/rate-shock regime.

Permutation null (100 permutations of the score within each date, same universe/weights/turnover):
mean Sharpe −0.71, 95th percentile −0.21, max −0.08 → the observed 1.12 is above every null draw.
Gross Sharpe before costs: 1.181 (seed 0) → costs consume ~0.06 Sharpe (~0.74 bps per period).

## 5. What was tried and failed (null / negative results, reported as such)

- **Time-series long/short from ①/②** (thresholded `p_dir`, `p_tb`, `mu_z`, `qz_50`, 4 thresholds ×
  long-short/continuous weights × h=1/5/20): Sharpe ≤ 0.5, mostly negative; turnover 0.4-1.3 per
  period pays more than the signal earns.
- **Meta-labeling** (SMA200 and TSMOM primary rules × h=1/5/20 × thresholds/top-fractions): test AUC
  0.50-0.55, no robust net Sharpe; the only positive cell (h=20 TSMOM top-50 %, Sharpe 0.71, n=188)
  is one of many variants and is recorded as noisy, not as a pass (`reports/meta_label_1d.json`).
- **SMA200 / TSMOM baselines on the spread-filtered universe**: net Sharpe ≤ 0 at h=5, ≤ 0.08 at h=20
  (vs buy-and-hold equal weight 1.01 on the same universe and period — a long-only passive portfolio).
- **Trend filter agreement, long-only variants**: no improvement over the plain protocol.

## 6. Caveats (what is NOT proven)

- No live trading, no slippage/commission model beyond half-spread; fills at the bar close implied by
  `r_h5` are an assumption, not an execution simulation.
- The candidate protocol is the survivor of an exploratory search (≈ 40-60 evaluated variants across
  the session). DSR at 30 trials is 0.94 (just below the 0.95 threshold); at 15 trials 0.97. The
  honest reading: strong OOS evidence that the cross-sectional head carries tradable information
  net of measured spreads, not yet a pre-registered single-shot confirmation.
- The 2022 drawdown (−12.3 %) is a genuine regime failure of the cross-sectional relative-value bet.
- Calibration of the interval bands is imperfect (PIT non-uniform); the correction is diagnosed and
  tested (`src/skuld/calib.py`, 18 tests) but not yet wired into the head run.
- Hourly panel built (5.33 M rows) but the heads were not trained/evaluated at 1h yet.
- Universe expansion 57 → 93 instruments happened mid-session; the pre-registered gates were written
  on 57 instruments, the final numbers on 93 (documented in `docs/DESIGN.md` §Changelog).

## 7. Reproduction

```bash
cd D:/SKULD
.venv/Scripts/python.exe scripts/build_baselines.py --tf 1d --workers 5
.venv/Scripts/python.exe scripts/run_heads.py --tf 1d --horizons 1 5 20 --seeds 0 1 --workers 2 --n-jobs 4
.venv/Scripts/python.exe scripts/eval_heads.py --tf 1d --horizons 1 5 20
.venv/Scripts/python.exe scripts/final_strategy.py --seeds 0 1
.venv/Scripts/python.exe -m pytest tests -q        # 108 tests
```
