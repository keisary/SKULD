# SKULD v3 — Phase 0 : rapport (23/12/2026)

Statut : **Phase 0 faite — critères G_data / G_feat / G_harness remplis**. Commit sur `main`.

## 0.1 Panier 31 — données (Dukascopy 1d, filtre dow ≤ 4)

- 31 codes = 12 FX + 12 indices + 7 métaux/énergie (cf. `src/skuld/universe_v3.py`).
- **3 substitutions** après audit de couverture (trous Dukascopy) : NZD-USD (trou 2005-2009) →
  **NZD-JPY** ; GBP-JPY (trou 2005-2009) → **CAD-JPY** ; HKG.IDX-HKD (trou 2025-12-12→2026-01-08) →
  **ESP.IDX-EUR** (Espagne 35). Tous trois ont une couverture ≥ 0.999–1.000 et un historique long.
- Téléchargements : CHI.IDX-USD bid + ask (23/12) ; rien d'autre (stock déjà sur disque).

## 0.1 Panel — `data/panel_v3/1d/<code>.parquet`

| contrôle | valeur | critère |
|---|---:|---|
| lignes | **140 583** | – |
| codes | **31/31** | 31/31 |
| features | **54** | – |
| doublons (ts, code) | **0** | 0 |
| lignes dow ≥ 5 | **0** | 0 |
| couverture min (jours ouvrés) | **0.9682** (ESP) | ≥ 0.95 |
| part finie des features (après warmup) min | **0.9984** | ≥ 0.99 |
| labels h=20 finis min (part) | **0.9695** (XPT) | ≥ 0.95 |
| NaN OHLC | **0** | 0 |
- Horizons : h=1, 5, 20, 40 (labels r_h, z_h, dir_h, tb_h, M_h, m_h).
- Audit : `reports/panel_v3_audit.json`. Générateur : `scripts/build_panel_v3.py`.
- Débuts : FX 2003–2006, indices 2012 (CHI 2017-07, US2000 2018), XAG 2014, XPT 2021, COPPER 2012.

## 0.2 Features v3 (noyau + ajouts) — `src/skuld/features_v3.py` (54 colonnes)

- Noyau (24) : `ret_1/5/20/60, rv_5/10/20/60, parkinson_20, garman_klass_20, atr_14_pct,
  vol_of_vol_20_60, zscore_20, zscore_50, drawdown_20, drawup_20, sma_ratio_20_60, hl_range,
  body_frac, upper_wick, lower_wick, gap, dow, month`.
- Ajouts (4) : `skew_10, skew_20, kurt_20, vol_regime` (log rv_20 / médiane 252 j).
- CS (26) : 15 rangs `cs_*` (centrés par date, somme nulle), 5 marché (`cs_mkt_ret_1`,
  `cs_mkt_ret_20`, `cs_mkt_vol_20`, `cs_disp_20`, `cs_breadth_20`), 4 relatifs (`cs_ret20_rel`,
  `cs_ret60_rel`, `cs_vol_rel`, `cs_vol_class_rel`), `beta_60`, `corr_60_cls`.
- Audit (`reports/panel_v3_features.json`, 31 codes, 2017+) — top |IC| contre le rang h=20 :
  `corr_60_cls` **0.078**, `vol_of_vol_20_60` 0.048, `cs_vol_of_vol_20_60` 0.048, `beta_60` 0.044,
  `atr_14_pct` 0.040, `cs_atr_14_pct` 0.040, `parkinson_20` 0.040, `garman_klass_20` 0.040,
  `rv_10` 0.037 …
- 0 feature à variance nulle ; finite share min 0.968 (NaNs de warmup uniquement ; ≥ 0.998
  après `WARMUP_V3`). *Corrigé le 23/12 : le premier rapport avait été calculé sur 34 fichiers
  (3 parquets obsolètes des codes remplacés) — voir `docs/REVIEW_V3_P0_P1.md`.*
- Tests : `tests/test_features_v3.py` (4 verts : univers, finitude, causalité, rangs CS).

## 0.3 Harnais v3 — folds, coûts, check

- Folds `src/skuld/splits_v3.py` : **f1 2017-2018, f2 2019-2020, f3 2021-2022, f4 2023-2024,
  f5 2025-2026** (26/26/26/26/25 dates de rebalancement h=20 dans chaque fenêtre).
  `evalp.FOLD_BOUNDS` est basculé sur `FOLD_BOUNDS_V3` dans les scripts v3 (phase 2 inchangée).
- Coûts `data/spreads_v3.csv` : spread médian pré-2017 (Dukascopy bid/ask, filtre dow ≤ 4) par
  instrument ; 31/31 non-NaN (CHI/US2000/XPT : proxy = 252 premiers jours, source indiquée) ;
  min 0.79 bps (EUR-USD), max 32.9 bps (GAS). `commission_bps = 0`, `financing_bps_day = 0`
  (placeholders — à remplacer par les chiffres Exness à l'étape 4.2).
- **Check harnais** (`scripts/v3_harness_check.py` → `reports/v3_harness_check.json`) :
  - **EW long 31** (poids égaux, h=20, coûts ×1) : Sharpe **0.483** (t 2.57), ann 3.35 %,
    vol 7.4 %, maxDD −19.2 %, folds 0.19/0.61/0.52/1.32/1.06 (308 périodes).
  - **Score démo `cs_ret_20`** (invvol, q=0.15) : Sharpe **−0.17** (t −0.93), α t −0.96,
    β 0.02 → le harnais discrimine bien (mauvais score = négatif).
- Tests `pytest tests -q -p no:warnings` : verts.

## Fichiers

- `src/skuld/{universe_v3,features_v3,splits_v3}.py`
- `scripts/{build_panel_v3,derive_spreads_v3,panel_v3_features,v3_harness_check}.py`
- `tests/test_features_v3.py`
- `reports/{panel_v3_audit,panel_v3_features,v3_harness_check}.json`
- `data/panel_v3/1d/*.parquet` (140 583 lignes, gitignoré), `data/spreads_v3.csv` (gitignoré)

## Limites / suite

- **Financement overnight** pas encore dans le modèle de coûts (placeholder 0) ; spread Exness
  réel à collecter (étape 4.2) — la table actuelle est un proxy Dukascopy pré-2017.
- Données jusqu'au 2026-12-18 (3 jours de retard).
- → **Phase 1** (baselines à battre : EW, momentum 12-1, mean-reversion 5j, SMA 20/60, vol-target ;
  σ_combo sur 31) est la suite immédiate.
