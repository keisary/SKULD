# Brief — SKULD meta-labeling (daily)

Project SKULD at D:/SKULD (Windows, bash MSYS). Full autonomy granted; do not ask questions.

Context: SKULD forecasts trend/return/candles at T+H. Out-of-sample daily predictions exist in
`out/preds/1d/h{h}/f{1..5}_s0.parquet` (columns: ts, code, cls, ix, r_h, z_h, dir_h, tb_h, M_h, m_h,
scale, p_dir, p_tb_*, mu_z, qz_*, qM_*, qm_*, sigma1, nu, base_*). Panel data (features+labels):
`data/panel/1d/{code}.parquet`; splits: `skuld/splits.py` (FOLDS_1D, split_panel, inner_val_split);
contracts: `docs/CONTRACTS.md`, `docs/DESIGN.md`. Spreads: `data/spreads.csv` (col spread_bps_med).
Project venv python: `D:/SKULD/.venv/Scripts/python.exe`. Never run `python -c` or heredocs — write a
script and run it by path. Never touch other files; no git commands.

## Task
Build and run **meta-labeling** on two primary rules (long/short):
1. `sma200`: primary_sign = +1 if close > SMA200 else −1 (SMA200 = 200-bar rolling mean of close).
2. `tsmom`: primary_sign = sign(close_t / close_{t−252} − 1).
For horizons h in {1, 5, 20}, folds f1..f5 (use skuld.splits.FOLDS_1D + split_panel with purge):
- meta-label y = 1 if (primary_sign * r_h − cost) > 0 else 0, with cost = 0.5 * spread_bps_med * 1e-4
  (round trip spread cost, per-trade).
- meta-model: LightGBM binary classifier on the same features as the heads: `skuld.features.FEATURE_COLS`
  + `skuld.features_cs.add_cs_features` columns (CS_FEATURES) + categorical code/cls. Use an inner
  chronological validation split (last 15% of train) for early stopping. n_jobs=3, seed=0.
- predict p_meta on test rows.

## Deliverables (allowlist: ONLY these paths)
- `D:/SKULD/scripts/meta_label.py` — CLI: `--tf 1d --horizons 1 5 20 --workers 2 --n-jobs 3`
- `D:/SKULD/out/meta/1d/h{h}/{fold}_s0.parquet` — columns: fold, ts, code, cls, ix, p_meta, primary_sign, r_h, spread_bps_med
- `D:/SKULD/reports/meta_label_1d.json` — results table
- `D:/SKULD/tests/test_meta_label.py` — at least: cost/label construction on synthetic rows, no-lookahead
  of the purge (train label window cannot touch test), CLI smoke on tiny synthetic frame.
- `D:/SKULD/_scratch/agents/meta_report.md` — report

## Evaluation to print and store (net of spread costs)
Portfolio: positions on non-overlapping periods: rebalance dates = sorted(test dates)[::h] per fold;
per date, weights across instruments: w_i = primary_sign_i * 1[p_meta_i >= tau] / n_active (equal
weight, long or short per sign), 0 if no active; P&L = sum w_i r_h,i (net) minus turnover cost
(|w_t − w_{t−1}| * 0.5 * spread_bps * 1e-4 per instrument sum). Metrics per (rule, h, tau):
annualized Sharpe (ppy = 252/h), t-stat, ann return, ann vol, turnover, PSR, cumulative, per-fold Sharpe.
Thresholds tau in {0.50, 0.55, 0.60, 0.65} and a top-fraction variant (keep top 50% / 30% by p_meta).
Baselines: primary rule WITHOUT meta filter (tau=0) and "always 1" (all instruments same sign).
Print a compact table at the end.

Report file: methods, counts trained per fold/horizon, the table (rule × h × tau), 2-4 sentences of
verdict, and any issue. Keep final message <= 250 words.
