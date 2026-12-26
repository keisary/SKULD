# SKULD v3 — spécification technique de l'état courant (snapshot)

**Date** : 2026-12-26 · **HEAD** : `5305a4e` (main) · **N = 63** (inchangé — aucun entraînement)
**Portée** : tout est lu dans le code / les JSON / les séries existantes. `NON MESURÉ` = information absente des fichiers.
**Provenance** : code (`src/skuld`, `scripts`), `reports/*.json`, `out/*` (prédictions OOF), `docs/*.md`.
Métriques D70 recalculées par `scripts/snapshot_d70.py` (lecture seule, aucune modification des données) → `reports/snapshot_d70_metrics.json`.

---

## 1. Architecture exacte de A1 (`panel_tf_torch` / `panel_tf_night`)

A1 = **Transformer panel**, variante « night2 » : `PanelTransformerNight` (hérite de `PanelTransformerTorch`,
`src/skuld/models_v3/panel_tf_torch.py` + `panel_tf_night.py`). Hyperparamètres de l'expérience A1 (commande
`scripts/night_tf.py --tag A1 --lr 2e-3 --dropout 0 --loss-mode mse --early-stop mse --max-epochs 30 --patience 8`).

| paramètre | valeur exacte | source |
|---|---|---|
| `n_feat` | 54 (FEATURES_V3) | `night_tf.py` |
| `seq_len` L | 60 (séances journalières) | `SEQ_LEN=60` |
| `patch` | 5 → T = 12 tokens, F_in = 54×5 = 270 | `panel_tf_torch.__init__` |
| `d_model` | 16 | idem |
| `d_ff` | 32 | idem |
| `n_heads` | **1** tête attention temporelle (Q,K,V = Linear(d→d), bias=False) | `_forward_all` |
| `n_layers` | **1** bloc temporel (pas de paramètre n_layers dans le code) | idem |
| attention cross-actifs | 1 tête, 31 slots (Wcq/Wck/Wcv), masque des slots absents | idem |
| tête de sortie | fc1 16→16 (ReLU) → fc2 16→1 | idem |
| normalisation interne | `LayerNorm(elementwise_affine=False)` : ln1 (post-attn temporelle), ln2 (post-FFN), ln_c (post cross-actifs) | idem |
| `dropout` | **0** (A1) — l'option existe dans `PanelTransformerNight` | commande |
| `weight_decay` | 1e-3 (AdamW, découplé : ndim≥2 sauf `pos` ; 0 pour biais et `pos`) | `_param_groups` |
| `lr` | 2e-3 | commande |
| optimizer | **AdamW** (betas/eps par défaut) | `_param_groups` |
| scheduler | **aucun** (cosine=False) | `PanelTransformerNight.__init__` |
| `batch_dates` | 16 dates par bloc (≤ 16×31 = 496 lignes) ; ordre des blocs permuté chaque époque `default_rng(seed+7919)` | `fit` |
| `grad_clip` | 5.0 (`clip_grad_norm_`) | `fit` |
| epochs max / patience | 30 / 8 | commande |
| critère early stopping | **MSE de validation interne** (dernier 15 % chronologique des dates du train purgé, `VAL_FRAC=0.15`) ; meilleurs poids restaurés | `prep_fold`/`fit` |
| seeds | **0, 1, 2, 3, 4** (5 seeds) ; ensemble = moyenne des rangs percentiles par date | `night_tf.py` |
| normalisation d'entrée | 49 features actif → rang percentile par date − 0,5 ; 5 `cs_mkt_*` brutes ; puis **z-score par colonne avec μ,σ du fit seul** (NaN→0) | `exp_v3_panel_mlp.build_inputs`, `prep_fold` l.73-78 |
| déterminisme | `torch.manual_seed(seed)`, `cuda.manual_seed_all`, `cudnn.deterministic=True`, `cudnn.benchmark=False` | `__init__` |
| folds | walk-forward : f1 train ≤2016-12-31 / test 2017-18 ; f2 ≤2018-12-31 / 2019-20 ; f3 ≤2020 / 2021-22 ; f4 ≤2022 / 2023-24 ; f5 ≤2024 / 2025-26 ; purge/embargo h=20 (`split_panel`) | `FOLDS_1D_V3` |
| perte | **MSE(score, y)** (`loss_mode="mse"`) | `panel_tf_torch._loss` l.220-221 |
| cible y | `y = rang percentile par date de z_h20 − 0,5` (∈[−0,5 ; +0,5]) ; `z_h20 = clip(r_h20/(σ_t·√20), ±10)`, `r_h20 = log(close[t+20]/close[t])`, σ_t = écart-type glissant (ddof=0) des 20 derniers log-rendements 1 jour | `exp_v3_panel_tf.prep_fold` l.68, `skuld/labels.py` |

**Constructeur de portefeuille** (`src/skuld/evalp.py` : `build_weights` l.138, `_pnl_from_weights` l.218,
`rebalance_dates` l.74, `period_returns` l.87) :

- Dates de rebalancement = `weekday_dates(tous ts de panel)` puis `idx[::20]` (dernière retirée) → **128 périodes
  disjointes** 2017-2026. Rendement de période = `close_asof(t_{k+1}) / close_asof(t_k) − 1` (`ret_simple = expm1(log ret)`).
- `q = 0.15` → par date : `k = max(1, floor(n·0.15))` **par côté** ; n=31 → **k=4** (4 longs, 4 shorts).
- Pondération `invvol` : `scale_i = rv_20,i · √20` ; long : `w_i = 0.5 · (1/scale_i) / Σ_long(1/scale)` ;
  short : `w_i = −0.5 · (1/scale_i) / Σ_short(1/scale)`. → **dollar-neutre** (Σw = 0 exactement), **brut = 1.0**.
- **Pas** de cap par actif ni par classe ; **pas** de neutralisation bêta dans le harnais principal
  (option `weight_mode="beta_neutral"` existe dans `build_weights`, non utilisée pour A1/D70).
- `min_names = 10` : la date est sautée si l'univers valide < 10 actifs.
- Coûts : `coût_i = |w_{i,t} − w_{i,t−1}| × (0.5 · spread_bps_i + slippage_bps) × 1e−4 × cost_mult` ;
  `slippage_bps = 0`, `cost_mult = 1` (stress ×2/×3) ; `spread_bps_i = spread_bps_med` de `data/spreads_v3.csv`
  (médiane des spreads si code absent) ; `turnover = Σ|Δw|` ; `net = Σ w·ret_simple − Σ coût` ; 1re période :
  `w_prev = 0` → turnover initial complet.
- Swaps **hors calcul de coût** : grille par classe appliquée à l'exposition brute de classe :
  `adj = pnl − rate · (20/252) · Σ|w_classe|` (S1 : fx 0,5 %/an, index 2 %, metal 3 % ; S2 : 1/3/4 % ; S3 : 2/4/6 %).

---

## 2. `specialists_pooled` (LightGBM par classe) — `scripts/exp_v3_specialists.py`

- **Découpage** : 3 modèles `LGBMRegressor`, un par classe **fx (12 actifs), index (12), metal (7)**, chacun
  entraîné sur les seules lignes de sa classe (mêmes folds walk-forward, même purge h=20).
- **Features** : X = 54 `FEATURES_V3` (float32, valeurs brutes — pas de standardisation) +
  catégorielles `code` (catégories fixes `CODES_V3`) et `cls` (`CLASSES_V3`).
- **Cible** : `z_h20_cs = z_h20 − moyenne par date de z_h20`.
- **Hyperparamètres LightGBM** (`scripts/v3a1_common.PARAMS`) : `num_leaves=63`, `learning_rate=0.05`,
  `n_estimators=600`, `min_child_samples=200`, `subsample=0.8`, `subsample_freq=1`, `colsample_bytree=0.8`,
  `reg_lambda=1.0`, `objective="regression"`, `random_state=seed (0)`, `n_jobs=4` ;
  early stopping **50 tours** sur `l2` du **dernier 15 % des dates** du train (split chronologique par date).
- **Assemblage** : la prédiction `spec` d'une ligne = sortie du spécialiste de **sa** classe ;
  « **specialists_pooled** » = la colonne `spec` sur l'univers complet 31 actifs (un seul cross-section).
  Dans **D70** : `S = rang percentile par date de spec − 0,5` (sur les 31), `T = rang percentile par date
  du score Transformer (ensemble 5 seeds) − 0,5`, `score_D70 = 0.7·T + 0.3·S`.
- Modèle global 2.1 (pour mémoire) : `LGBMRegressor` MSE sur `z_h20_cs`, même X/params, colonne `mu_mse`
  (`out/preds_v3_rank_s0/h20/`), IC 0,0455 (t 2,58), pas d'alpha.

---

## 3. Les 31 instruments et les 54 features

### 3.1 Instruments (spread = `spread_bps_med` utilisé en backtest, bps)

| code (fx) | spread | p75 | p90 |
|---|---:|---:|---:|
| EUR-USD | 0.79 | 1.10 | 2.08 |
| GBP-USD | 1.13 | 1.52 | 3.07 |
| EUR-JPY | 1.44 | 1.75 | 3.53 |
| USD-JPY | 1.55 | 2.29 | 2.84 |
| EUR-CHF | 1.64 | 2.32 | 4.20 |
| USD-CHF | 1.67 | 2.51 | 4.72 |
| USD-CAD | 1.76 | 2.65 | 4.57 |
| AUD-USD | 2.04 | 2.48 | 5.31 |
| EUR-GBP | 2.28 | 2.71 | 5.08 |
| CAD-JPY | 3.12 | 4.81 | 8.23 |
| AUD-JPY | 3.13 | 3.83 | 6.72 |
| NZD-JPY | 4.38 | 6.15 | 8.66 |

| code (index) | spread | p75 | p90 |
|---|---:|---:|---:|
| USA30.IDX-USD | 1.42 | 2.60 | 2.75 |
| USA500.IDX-USD | 2.47 | 2.74 | 3.32 |
| USATECH.IDX-USD | 2.73 | 5.85 | 6.81 |
| AUS.IDX-AUD | 3.36 | 4.07 | 7.46 |
| DEU.IDX-EUR | 4.57 | 8.35 | 9.14 |
| FRA.IDX-EUR | 5.05 | 13.83 | 14.73 |
| JPN.IDX-JPY | 5.38 | 5.92 | 6.27 |
| GBR.IDX-GBP | 6.43 | 7.53 | 7.83 |
| EUS.IDX-EUR | 6.49 | 7.35 | 7.78 |
| ESP.IDX-EUR | 9.37 | 10.96 | 14.15 |
| USSC2000.IDX-USD | 11.03 | 13.27 | 14.70 |
| CHI.IDX-USD | 12.61 | 15.16 | 28.60 |

| code (metal) | spread | p75 | p90 |
|---|---:|---:|---:|
| XAU-USD | 5.05 | 7.71 | 10.48 |
| LIGHT.CMD-USD | 8.07 | 12.77 | 21.56 |
| COPPER.CMD-USD | 8.08 | 10.19 | 12.44 |
| BRENT.CMD-USD | 11.83 | 19.89 | 29.13 |
| XAG-USD | 21.90 | 25.21 | 34.30 |
| XPT.CMD-USD | 29.37 | 32.40 | 68.03 |
| GAS.CMD-USD | 32.89 | 41.80 | 53.01 |

Source : `data/spreads_v3.csv` — `spread_bps_med` = médiane bid/ask **Dukascopy pré-2017** (proxy, pas Exness) ;
`commission_bps = 0` et `financing_bps_day = 0` sur les 31 lignes (placeholders) ; 28 lignes « dukascopy bid/ask pre-2017 (proxy) »,
3 lignes « first-252 proxy (post-2017 start) » (CHI, USSC2000, XPT).

### 3.2 Les 54 features (`src/skuld/features_v3.py`, `skuld/features.py`)

Notation : r_k = log(close_t/close_{t−k}) ; C/O/H/L = bougie du jour ; « rang » = rang percentile par date − 0,5.

| # | nom | définition courte / fenêtre | normalisation |
|---:|---|---|---|
| 1-4 | ret_1, ret_5, ret_20, ret_60 | r_k, k = 1, 5, 20, 60 | rang (dans X Transformer) |
| 5-8 | rv_5, rv_10, rv_20, rv_60 | écart-type glissant (ddof=0) des log-rendements 1 j, fenêtre w | rang |
| 9 | parkinson_20 | sqrt( mean20( ln(H/L)² / (4 ln2) ) ) | rang |
| 10 | garman_klass_20 | sqrt( mean20( 0.5 ln(H/L)² − (2ln2−1) ln(C/O)² ) ) | rang |
| 11 | atr_14_pct | ATR(14, EWM α=1/14) / close | rang |
| 12 | vol_of_vol_20_60 | std glissante 60 de rv_20 | rang |
| 13 | zscore_20 | (close − moyenne 20) / écart-type 20 | rang |
| 14 | zscore_50 | (close − moyenne 50) / écart-type 50 | rang |
| 15 | drawdown_20 | close / max(high, 20) − 1, borné ≤ 0 | rang |
| 16 | drawup_20 | close / min(low, 20) − 1, borné ≥ 0 | rang |
| 17 | sma_ratio_20_60 | SMA20 / SMA60 − 1 | rang |
| 18 | hl_range | ln(H / L) | rang |
| 19 | body_frac | \|C − O\| / (H − L), borné [0,1] | rang |
| 20 | upper_wick | (H − max(O,C)) / (H − L), [0,1] | rang |
| 21 | lower_wick | (min(O,C) − L) / (H − L), [0,1] | rang |
| 22 | gap | ln(O_t) − ln(C_{t−1}) | rang |
| 23 | dow | jour de la semaine 0–4 | rang |
| 24 | month | mois 1–12 | rang |
| 25 | skew_10 | skewness glissante (10) des log-rendements 1 j | rang |
| 26 | skew_20 | skewness glissante (20) | rang |
| 27 | kurt_20 | kurtosis glissante (20) | rang |
| 28 | vol_regime | ln( rv_20 / médiane rv_20 sur 252 (min 120) ) | rang |
| 29-43 | cs_ret_1, cs_ret_5, cs_ret_20, cs_ret_60, cs_rv_5, cs_rv_10, cs_rv_20, cs_rv_60, cs_parkinson_20, cs_atr_14_pct, cs_vol_of_vol_20_60, cs_hl_range, cs_zscore_20, cs_drawdown_20, cs_drawup_20 | rang percentile par date de la feature de base (déjà centré) | déjà rang (puis rang dans X) |
| 44 | cs_mkt_ret_1 | moyenne des ret_1 sur les 31 actifs (même date) | brute → z-score |
| 45 | cs_mkt_ret_20 | moyenne des ret_20 | brute → z-score |
| 46 | cs_mkt_vol_20 | moyenne des rv_20 (= vol de marché) | brute → z-score |
| 47 | cs_disp_20 | écart-type transversal des ret_20 | brute → z-score |
| 48 | cs_breadth_20 | part des actifs avec ret_20 > 0 | brute → z-score |
| 49 | cs_ret20_rel | ret_20 − cs_mkt_ret_20 | rang |
| 50 | cs_ret60_rel | ret_60 − moyenne transversale de ret_60 | rang |
| 51 | cs_vol_rel | rv_20 / cs_mkt_vol_20 | rang |
| 52 | cs_vol_class_rel | ln( rv_20 / médiane de rv_20 dans sa classe, même date ) | rang |
| 53 | beta_60 | β glissant 60 j (min 40) : cov(ret_1, cs_mkt_ret_1)/var(cs_mkt_ret_1) | rang |
| 54 | corr_60_cls | corrélation glissante 60 j (min 40) de ret_1 avec le rendement moyen de sa classe | rang |

Dans le Transformer, X = 49 features « actif » (tout sauf les 5 `cs_mkt_*`) prises en **rang percentile par date − 0,5**,
les 5 `cs_mkt_*` en **valeur brute**, puis **z-score par colonne (μ, σ du fit seul)**. Pour LightGBM :
les 54 valeurs brutes + `code` + `cls` catégorielles. (Le vecteur contexte `C` (61) de `build_inputs` n'est pas utilisé par le Transformer.)

---

## 4. D70 — métriques de risque, exposition, facteurs (séries existantes)

D70 = `0.7 · rang(T A1, 5 seeds) + 0.3 · rang(specialists_pooled, spec)` — 78 065 lignes scorées, 2 599 dates, 128 périodes.
Source : `reports/snapshot_d70_metrics.json` (recalcul via `scripts/snapshot_d70.py`) ; `reports/night2_D_eval.json`.

### 4.1 Risque & statistiques de trading

| métrique | valeur |
|---|---:|
| `ann_ret` (net) | 7,51 % |
| `ann_vol` | 6,29 % |
| `maxDD` | −7,84 % |
| `Calmar` (ann_ret / \|maxDD\|) | 0,958 |
| Sharpe net | 1,184 |
| `t_hac` | 4,27 |
| `n_periodes` | 128 |
| `win_rate` (périodes) | 62,5 % |
| `profit_factor` | 2,392 |
| turnover moyen / période | 1,225 |
| `DSR@63` | 0,927 |
| α t vs EW | 3,18 |
| β vs EW (t_β) | 0,215 (t 1,97) |
| Sharpe couvert roulant | 1,191 |
| autres (Sortino, skew, kurt des pnl) | `NON MESURÉ` |

### 4.2 Exposition moyenne par classe (par période)

| classe | net moyen | brut moyen |
|---|---:|---:|
| fx | −0,328 | 0,403 |
| index | +0,417 | 0,468 |
| metal | −0,089 | 0,128 |
| **total** | **0** (dollar-neutre) | **1,000** |

### 4.3 Contributeurs (net cumulé sur 2017-2026)

- **Top 5** : USA500.IDX-USD +0,1116 ; USA30.IDX-USD +0,1063 ; JPN.IDX-JPY +0,1052 ; EUS.IDX-EUR +0,0848 ; USATECH.IDX-USD +0,0809.
- **Bottom 5** : USSC2000.IDX-USD −0,0360 ; XAU-USD −0,0247 ; EUR-JPY −0,0231 ; NZD-JPY −0,0215 ; COPPER.CMD-USD −0,0156.
- Net par classe : index +0,705 ; fx +0,046 ; metal +0,007.

### 4.4 Décomposition factorielle (HAC, lag 19 ; 128 obs)

| facteur | corr | β | t_β | R² |
|---|---:|---:|---:|---:|
| ew_long (EW passif) | 0,356 | 0,215 | 1,97 | 0,127 |
| sp500 (USA500) | 0,495 | 0,179 | 2,16 | 0,245 |
| usd_leg (moyenne USD-JPY, USD-CAD, USD-CHF) | −0,232 | −0,268 | −1,72 | 0,054 |
| gold (XAU) | 0,036 | 0,015 | 0,34 | 0,001 |
| lowvol (−rv_20, portefeuille CS) | −0,183 | −0,096 | −1,73 | 0,033 |
| trend_20_60 (sma_ratio_20_60, portefeuille CS) | −0,346 | −0,222 | −3,42 | 0,120 |
| mom_12_1 (portefeuille CS) | −0,018 | −0,010 | −0,12 | 0,000 |
| meanrev_5 (−ret_5, portefeuille CS) | 0,234 | 0,153 | 1,95 | 0,055 |

### 4.5 Par tercile de volatilité (cs_mkt_vol_20, seuils 0,00811 / 0,01021)

| bucket | n | Sharpe | ann_ret | vol |
|---|---:|---:|---:|---:|
| bas (low) | 43 | 0,565 | 2,88 % | 5,11 % |
| mid | 42 | 1,462 | 8,59 % | 5,88 % |
| haut (high) | 43 | 1,442 | 10,91 % | 7,56 % |

### 4.6 Par année (128 périodes)

| année | n | somme des rendements | Sharpe |
|---|---:|---:|---:|
| 2017 | 13 | +0,0469 | 0,751  |
| 2018 | 13 | +0,0085 | 0,108  |
| 2019 | 13 | −0,0174 | −0,293  |
| 2020 | 13 | +0,2509 | 2,894  |
| 2021 | 13 | +0,0988 | 2,407  |
| 2022 | 13 | +0,0697 | 0,867  |
| 2023 | 13 | +0,0655 | 1,030  |
| 2024 | 13 | +0,0716 | 1,802  |
| 2025 | 13 | +0,1042 | 2,216  |
| 2026 | 11 | +0,0583 | 1,050  |

### 4.7 Prédictions OOF : ce qui existe sur disque

| objet | chemin | contenu |
|---|---|---|
| **A1 (Transformer, 5 seeds)** | `out/night2_A1/*.parquet` — 25 fichiers `panel_tf_night_f{k}_s{seed}.parquet` (5 folds × 5 seeds) | `ts, code, cls, fold, variant, seed, score, r_h20, z_h20, scale` |
| specialists_pooled | `out/preds_v3_spec_s0/h20/f{1..5}_s0.parquet` (5 fichiers) | `ts, code, cls, ix, fold, r_h, z_h_cs, scale, mu_mse, spec, g_rank, s_rank, mu_combo_eq, mu_combo_nnls` |
| global 2.1 (mu_mse) | `out/preds_v3_rank_s0/h20/f{1..5}_s0.parquet` | `mu_rank, mu_rank300, mu_mse, …` |
| **D70** | **pas de parquet sauvegardé** — reconstruit à l'identique par `scripts/night2_hybrid.py` ou `scripts/snapshot_d70.py` depuis `out/night2_A1` + `out/preds_v3_spec_s0` ; métriques dans `reports/night2_D_eval.json` et `reports/snapshot_d70_metrics.json` | — |
| doc A1 | `docs/EXP_V3_PANEL_TF_TORCH.md` (phase 3bis, existe), `reports/NIGHT2_SKULD_2026-12-25.md`, `docs/TRIALS_V3.md` (N=63) | — |

**Vérifié sur disque** : `out/night2_A1` = 25 fichiers ; `out/preds_v3_spec_s0/h20` = 5 fichiers.

---

## 5. Coûts réels Exness : **ABSENT**

- Aucun export MT5, aucun CSV de swaps long/short, aucune grille de commission Exness dans `D:/SKULD`.
  (Recherche de `swap`, `commission`, `mt5`, `MetaTrader`, `exness` : seuls `docs/CADRAGE_V3.md` et
  `docs/ROADMAP_V3_WORK.md` mentionnent Exness comme broker cible / CFD MT5 — rien de chiffré.)
- Ce qui existe : `data/spreads_v3.csv` — `spread_bps_med` = médiane bid/ask **Dukascopy** (pré-2017 pour 28 actifs ;
  3 actifs post-2017 : 252 premiers jours) ; `commission_bps = 0` ; `financing_bps_day = 0` (placeholders
  explicites, cf. docstring `scripts/derive_spreads_v3.py`).
- Les swaps ne sont donc que des **hypothèses en grille** (S1/S2/S3, cf. §1) ; ni taux réels, ni financement journalier réel.
- À vérifier / construire avant exécution réelle : tableau Exness par actif × sens (swap long, swap short, triple swap
  mercredi), commission par lot, spread réel du compte choisi (Standard vs Raw Spread), marge/levier.

---

*N reste 63 : aucun entraînement lancé, aucun essai compté pour ce snapshot.*