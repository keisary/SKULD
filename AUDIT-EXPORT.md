# SKULD — AUDIT-EXPORT

Export technique pour audit externe (IA/ML/DL + direction scientifique). Dépôt `D:/SKULD`, branche `main`,
commit `8e74b73` (2026-12-24). Toute valeur citée provient d'un script/rapport du dépôt (chemins indiqués).
Tout ce qui n'a pas été mesuré est écrit `NON MESURÉ`.

**Statut hold-out : il n'existe AUCUN hold-out final scellé.** Les 5 folds OOS (2017→2026) ont tous été
évalués en walk-forward ; aucune période n'est restée « jamais lue ». Rien dans ce document n'est un
résultat sur un jeu scellé.

---

## 1. Identité, périmètre et contraintes

### 1.1 Type de trading, marchés, instruments
- **Style : swing 1d multi-marché, long/short CFD** (courtier Exness = exécution seulement ; symboles
  Exness non utilisés dans les données). Timeframe unique : **1d**. Horizons de label : **h ∈ {1, 5, 20, 40}** ;
  **h principal = 20** (durée de détention 20 barres ouvrées ≈ 4 semaines).
- **31 instruments** (`src/skuld/universe_v3.py`) : **12 FX** — EUR-USD, USD-JPY, GBP-USD, AUD-USD,
  USD-CAD, USD-CHF, NZD-JPY, EUR-JPY, EUR-GBP, AUD-JPY, CAD-JPY, EUR-CHF ; **12 indices** —
  USA500.IDX-USD, USATECH.IDX-USD, USA30.IDX-USD, DEU.IDX-EUR, GBR.IDX-GBP, FRA.IDX-EUR, EUS.IDX-EUR,
  JPN.IDX-JPY, ESP.IDX-EUR, AUS.IDX-AUD, USSC2000.IDX-USD, CHI.IDX-USD ; **7 métaux/énergie** —
  XAU-USD, XAG-USD, XPT.CMD-USD, BRENT.CMD-USD, LIGHT.CMD-USD, GAS.CMD-USD, COPPER.CMD-USD.
  Substitutions après trous Dukascopy : NZD-USD→NZD-JPY, GBP-JPY→CAD-JPY, HKG.IDX-HKD→ESP.IDX-EUR.

### 1.2 Données et découpage
- Période totale du panel : **2003-05-05 → 2026-12-18**, **140 583 lignes**, 6 163 dates, 31 codes
  (`reports/panel_v3_audit.json`). Débuts par actif : FX 2003–2006 ; indices 2012 (CHI 2017-07,
  US2000 2018) ; XAG 2014 ; XPT 2021 ; COPPER 2012. 3 jours de retard (dernier jour 2026-12-18).
- **Folds walk-forward v3** (`src/skuld/splits_v3.py`, `FOLDS_1D_V3`) :
  f1 test 2017-01-01→2018-12-31 ; f2 2019-01-01→2020-12-31 ; f3 2021-01-01→2022-12-31 ;
  f4 2023-01-01→2024-12-31 ; f5 2025-01-01→2026-12-31. Train = tout le passé, **purgé par actif**
  (`split_panel` : on garde `ix ≤ premier ix test − h − 1`, h = 20).
  Tailles (réglage D0) : f1 n_fit 46 384 / n_val 14 691 / n_test 14 963 ; f2 58 685 / 17 273 / 15 600 ;
  f3 71 189 / 20 369 / 15 825 ; f4 84 287 / … / 16 097 ; f5 97 541 / … / 15 757
  (validation interne = 15 % finaux des dates du train purgé).
  Dates de rebalancement h=20 par fold : 26/26/26/26/25 = 129 ; **128 périodes P&L**.
- DEV = période antérieure à chaque fold (train + validation interne) ; TEST = fenêtre du fold.

### 1.3 Objectifs et seuils de validation pré-enregistrés (`docs/ROADMAP_V3_WORK.md`)
| gate | critère |
|---|---|
| G_data | 31/31 panel, 0 doublon, dow ≤ 4, ≥ 95 % couverture |
| G_feat | 0 NaN, pas de fuite, labels h=20 ≥ 95 % finis |
| G_harness | harnais v3 tourne, 2 folds ≥ 2017, coûts réels Exness |
| G_base | baselines évaluées et battues |
| **G_rank** | IC > baseline, **α t_hac > 2**, **DSR ≥ 0,95**, folds tous positifs, **Sharpes couvert roulant > 0,5**, tient à coûts ×2/×3, hors null permutation |
| G_spec | la combinaison bat le global seul et les spécialisés seuls |
| G_dir | AUC > 0,52, Brier skill > 0 |
| G_dist | CRPS < GARCH recal, pinball < ATR-14 |
| G_a2 | l'approche 2 bat l'approche 1 sur le harnais, sinon non retenue |
| G_validate | sensibilité, null, ×2/×3, seeds, SPA |
| G_exec | P&L net > 0 avec coûts Exness réels, capacité chiffrée |
| G_paper | réalisé ≈ simulé, net positif 1–3 mois |

Référence à battre : **EW long 31 même fenêtre 2017-2026 : Sharpe 0,663 (t 2,89), ann 6,42 %, vol 10,2 %,
maxDD −19,2 %, folds 0,19/0,61/0,52/1,32/1,23** (`reports/ew_test_window_v3.json`, 128 périodes).
EW long full 2003-2026 : Sharpe 0,483 (t 2,57, 308 périodes) (`reports/v3_harness_check.json`).

### 1.4 Contraintes matérielles et temps
- Machine : Windows 11, **Ryzen 7 4800H (8 c / 16 t)**, **19,4 Go RAM**, **GTX 1660 Ti 6 Go** (CUDA
  capability 7.5), venv Python 3.13.3, `torch 2.6.0+cu124`.
- Temps mesurés (`_elapsed_s` des rapports) : exp_v3_rank 197,7 s ; spécialisés 321,2 s ; directionnel 310,6 s ;
  distribution 46,7 s ; Panel MLP (CPU) 186,0 s ; Transformer CPU 63,6 s ; Transformer torch MSE **688,6 s
  pour 15 fits (5 folds × 3 seeds, GPU)** → **39,3 s / fold / seed** en moyenne (18,5–79,7 s) ; grille D0
  (18 configs LightGBM) 2 618,6 s ; D1 82,0 s ; D2 226,3 s ; D3 163,1 s.

---

## 2. Données, exécution et coûts réels

### 2.1 Source et construction
- **Dukascopy** via `dukascopy_python==7.0.0` (API v1), barres journalières (pas de ticks pour la v3).
  Stock : `data/bars/1d/<CODE>/{bid,ask}.parquet` (94 codes dont 31 du panier v3).
- **Prix** : le panel utilise les barres **bid** (`load_bars(code, "1d")` → side `bid` par défaut) : OHLC bid.
  Pas de mid ni de trade. Index UTC. Filtre `dayofweek ≤ 4` (Dukascopy inclut des fragments samedi/dimanche).
  `data/spreads_v3.csv` = spread bid/ask (bps) Dukascopy pré-2017 en proxy.
- Couverture : min **0,9682** (ESP.IDX-EUR) ; part finie des features après warmup (160 lignes) min **0,9984** ;
  labels h=20 finis min **0,9695** (XPT) ; 0 doublon (ts,code) ; 0 ligne dow ≥ 5 ; 0 NaN OHLC.

### 2.2 Exécution simulée
- Signal calculé à la clôture t (bid), **position prise à la clôture t**, tenue jusqu'à la clôture t+h ;
  rendements de période **disjoints** (rebalancement tous les h=20 jours ouvrés) : `ret_k = close(t_{k+1})/close(t_k) − 1`,
  P&L simple. Pas d'ordre limite, pas de latence, pas de stop intra-période, pas de slippage
  (`slippage_bps = 0` par défaut), pas de market impact.
- Harnais : `src/skuld/evalp.py` (`run_cs_portfolio`, `summarize`, `regression_diagnostics`, `permutation_null`).

### 2.3 Modèle de coûts
- `coût = turnover × (0,5 × spread_bps + slippage_bps) × 1e-4 × cost_mult` ; `turnover = Σ_i |w_i,t − w_i,t−1|`
  (aller-retour compté des deux côtés). Spread = **médiane pré-2017** par instrument (proxy, `data/spreads_v3.csv`,
  28 codes) ; CHI / US2000 / XPT = proxy 252 premiers jours. **commission_bps = 0** et **financing_bps_day = 0**
  (placeholders — coûts Exness réels pas encore collectés). Stress : cost_mult ∈ {1, 2, 3}.
- Spreads : **min 0,79 bps (EUR-USD), max 32,89 (GAS)**, médiane 4,38, moyenne 6,87, p90-p95 ≈ 25,6 bps.
  3 moins chers : EUR-USD 0,79 (p90 2,08) ; GBP-USD 1,13 (3,07) ; USA30.IDX-USD 1,42 (2,75).
  3 plus chers : XAG-USD 21,90 (34,30) ; XPT.CMD-USD 29,37 (68,03) ; GAS.CMD-USD 32,89 (53,01).
  (p95 par actif : NON MESURÉ — la table stocke méd/p75/p90.)

---

## 3. Features et screening de signal

### 3.1 Nombre et familles (`src/skuld/features_v3.py`, `FEATURES_V3` = **54 colonnes**)
- **Noyau (24)** : ret_1, ret_5, ret_20, ret_60, rv_5, rv_10, rv_20, rv_60, parkinson_20, garman_klass_20,
  atr_14_pct, vol_of_vol_20_60, zscore_20, zscore_50, drawdown_20, drawup_20, sma_ratio_20_60, hl_range,
  body_frac, upper_wick, lower_wick, gap, dow, month.
- **Ajouts (4)** : skew_10, skew_20, kurt_20, vol_regime (log rv_20 / médiane 252 j).
- **Rangs cross-sectionnels (15)** `cs_*` : ret_1/5/20/60, rv_5/10/20/60, parkinson_20, atr_14_pct,
  vol_of_vol_20_60, hl_range, zscore_20, drawdown_20, drawup_20.
- **Marché (5)** : cs_mkt_ret_1, cs_mkt_ret_20, cs_mkt_vol_20, cs_disp_20, cs_breadth_20.
- **Relatifs (4)** : cs_ret20_rel, cs_ret60_rel, cs_vol_rel, cs_vol_class_rel.
- **Panel (2)** : beta_60 (bêta glissant 60 j vs panier EW), corr_60_cls (corr 60 j à la classe).
- Information couverte : OHLCV + cross-section + temps (dow, month). **Aucun volume exploité** (FX sans
  volume), **aucun carnet/orderflow/microstructure**, **aucun exogène** (VIX, taux, COT, news) dans le panel v3.
- **Features additionnelles de diagnostic D1 (49, hors panel de production, `scripts/exp_v3_diag_d1.py`)** :
  drivers globaux r1/r5 (USA500, USATECH, XAU, WTI, Brent, USTBOND, BUND, UKGILT), lead-lag (décalages t−1, t−5),
  spreads log(XAU/XAG), log(WTI/Brent), corrélations roulantes 60 j à l'or et au S&P, proxy DXY (paires USD),
  (close−SMA20)/ATR14 → 103 features au total.

### 3.2 Prétraitement / normalisation
- Pas de z-score global sur les 54 features pour LightGBM (arbres) ; NaN retirés par filtre de ligne
  (`rv_20`, `rv_60` finis, `rv_20 > 0`).
- Couche CS : **rang percentile par date, centré (somme nulle)** pour les 15 `cs_*` ; marché bruts ;
  relatifs en différence/ratio.
- Réseaux A2 : 49 features actif → **rang percentile par date − 0,5**, 5 `cs_mkt_*` bruts ; puis **z-score
  appris sur la tranche fit uniquement** ; NaN → 0 ; contexte de date 61 dims (moyenne + écart-type CS
  des 28 features de base + 5 `cs_mkt_*`).
- Effet de cette normalisation : la normalisation par date supprime le niveau de marché (beta/vol commune)
  et ne garde que le relatif pour ces features ; les 5 `cs_mkt_*` conservent le régime (vol, dispersion, breadth).

### 3.3 Anti-leakage / causalité
- `tests/test_features_v3.py` (4 tests) : univers 31, finitude, **causalité** (features à t = données ≤ t),
  rangs CS centrés (somme nulle). Warmup `WARMUP_V3 = 160`.
- Purge par actif de h barres entre train et test (`split_panel`). Cible de train jamais antérieure au test.
- Fuites résiduelles documentées : `docs/REVIEW_V3_P0_P1.md` (parquets obsolètes corrigés le 23/12).

### 3.4 Diagnostics de signal
- IC univarié (Spearman, rang des features vs rang de z_h20, panel 2017+ ; `reports/panel_v3_features.json`) —
  top |IC| : **corr_60_cls 0,0780**, vol_of_vol_20_60 0,0477, cs_vol_of_vol_20_60 0,0477, beta_60 0,0441,
  atr_14_pct 0,0402, cs_atr_14_pct 0,0402, parkinson_20 0,0401, cs_parkinson_20 0,0401, garman_klass_20 0,0397,
  rv_10 0,0375, cs_rv_10 0,0375, rv_60 0,0374.
- Importance (gain LightGBM, D1, 103 features) : code 0,1049 ; rv_60 0,0494 ; x_corr60_gold 0,0494 ;
  cs_rv_60 0,042 ; month 0,041 ; x_goldsilver_log 0,041 ; corr_60_cls 0,041 ; vol_of_vol_20_60 0,039 ;
  vol_regime 0,038 ; beta_60 0,035 ; x_corr60_sp500 0,032 ; x_wtibrent_log 0,032.
- Colinéarité / VIF : **NON MESURÉE** (aucune matrice de corrélation ni VIF exportés).
- Importance SHAP : disponible seulement pour D1 (`reports/exp_v3_diag_d1.json`, `importance_shap_abs_share`).

---

## 4. Labels et cibles (`src/skuld/labels.py`, `compute_labels(bars, horizons, barrier_k=1, vol_window=20)`)
- `r_h = log(close_{t+h} / close_t)` (log-rendement) ;
  `σ_t = std(≈ r_1) sur 20 barres` (ddof=0) ;
  `z_h = clip(r_h / (σ_t·√h + 1e-12), −10, 10)` ;
  `dir_h = 1[r_h > 0]` ;
  `tb_h` : barrières `close_t·exp(±1,0·σ_t·√h)`, premier touché j=1..h : +1 haute, −1 basse, 0 aucune,
  −2 ambigu (même barre) ;
  `M_h = max(0, max_{j≤h} log(high_{t+j}/close_t))`, `m_h = min(0, min_{j≤h} log(low_{t+j}/close_t))`.
- **Cibles d'entraînement** : `z_h20_cs = z_h20 − moyenne par date` ; cible de rang continu
  `rank_pct(z_h20) − 0,5` (A2) ; A1 lambdarank : K=5 quantiles par date de z_h20_cs → classes 0..4 ;
  A1 MSE : régression sur z_h20_cs ; D2 : `r_h5/(rv_20·√5)` (rang CS) ou classification `tb_h20` 3 classes
  (1 / −1 / 0, −2 exclu) → score attendu P(+1) − P(−1).
- **Distribution sur DEV (panel complet 2003-2026, n = 140 583 — pas de hold-out scellé)** :
  | label | n | moyenne | std | skew | kurt | NaN |
  |---|---|---:|---:|---:|---:|---:|
  | r_h1 | 140 552 | 0,00012 | 0,0127 | −1,06 | 55,1 | 0,02 % |
  | r_h5 | 140 428 | 0,00061 | 0,0272 | −0,55 | 25,8 | 0,11 % |
  | r_h20 | 139 963 | 0,00246 | 0,0530 | −0,84 | 22,7 | 0,44 % |
  | r_h40 | 139 343 | 0,00501 | 0,0744 | −1,06 | 22,6 | 0,88 % |
  z_h20 : moyenne 0,0438, std 1,188 ; z_h40 : 0,0685 / 1,221 ; part |z|>10 : 0,07 % (h20).
  `tb_h20` (n = 139 440) : −2 : 25 (0,02 %) ; −1 : 45 058 (32,34 %) ; 0 : 50 109 (35,96 %) ; +1 : 44 151 (31,69 %) ;
  NaN 0,88 % ; `dir_h20` moyenne 0,5414.
- **Purge / embargo** : `split_panel` garde les lignes train `ix ≤ premier ix test − h − 1` par actif.
  Rebalancement tous les h=20 dates ouvrées → périodes disjointes (pas de chevauchement).
- **Alignement cible / tradé** : la cible est le rang CS de `z_h20` (= r_h20 normalisé par σ_t·√20) ;
  le portefeuille trade `r_h20` simple (close→close). corr(z_h20_cs, r_h20) = **0,9999** (doc APPROACH1).
  Dollar-neutre par construction ; pas de contrainte beta/classes dans le portefeuille standard.

---

## 5. Baselines (h=20, panier 31, 307–308 périodes, coûts ×1 sauf mention) — `reports/baselines_v3.json`

| baseline | Sharpe net | Sharpe brut | t_hac | α t vs EW | turnover | vol ann. | maxDD | folds f1..f5 | ×2 | ×3 |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| ew_long (passif) | **0,494** | 0,494 | 2,62 | — | 0,001 | 7,42 % | −19,2 % | 0,19/0,61/0,52/1,32/1,23 | 0,494 | 0,494 |
| ew_voltarget (10 %) | 0,348 | — | 1,88 | — | — | 11,8 % | −36,9 % | 0,43/−0,17/0,37/1,46/1,03 | — | — |
| mom_12_1 | 0,124 | 0,146 | 0,70 | +0,35 | 0,743 | 11,5 % | −42,3 % | −0,94/−0,54/0,54/−0,76/0,12 | 0,102 | 0,080 |
| meanrev_5 | 0,083 | 0,148 | 0,34 | +0,50 | 1,729 | 9,35 % | −53,5 % | 0,60/1,29/−0,51/1,02/1,04 | 0,019 | −0,046 |
| trend_20_60 | −0,142 | −0,097 | −1,08 | −0,70 | 1,384 | 10,1 % | −47,1 % | −0,53/0,31/−0,24/−0,78/0,16 | −0,188 | −0,233 |
| lowvol (−rv_20) | −0,512 | −0,484 | −2,90 | −1,41 | 0,774 | 10,4 % | −77,7 % | −0,31/−0,48/−0,91/−0,98/−0,42 | −0,541 | −0,569 |

- **Baselines ML tabulaires simples** : ridge linéaire (phase 2, W1a) **IC 0,0005 (h5) / 0,0059 (h20) vs GBM
  0,0397** → linéaire rejeté (`docs/EXP_RIDGE_CS.md`) ; LightGBM MSE = contrôle A1 ci-dessous (Sh. 0,226) ;
  LGBM classifiers/directionnel = §6.4. XGBoost/CatBoost/logistique : **NON MESURÉS**.
- **Socle volatilité** (`reports/exp_vol_v3_31.json`, `docs/EXP_VOL_V3B.md`) : QLIKE variance forward
  h5/h20 : rv20 0,5412 / 0,4374 ; HAR 0,5267 / 0,3709 ; GJR multi 0,4523 / 0,2989 ; **combo (HAR×GJR) 0,4403 /
  0,2949** (5/5 folds) ; CRPS combo 0,012840 / 0,025350 ; couverture 90 % 0,9029 / 0,9074 (après calibrage).
  `σ_combo = sqrt(HAR × GJR_multi²/h)`.

---

## 6. Détail de chaque modèle

### 6.1 A1 — tête de rang lambdarank (LGBMRanker) — *testée, échouée puis requalifiée par D0*
- **Idée** : classer les actifs par rendement futur normalisé (cross-section) via un objectif de ranking.
- **Architecture** : LightGBM `LGBMRanker(objective='lambdarank')`, `num_leaves=63, lr=0.05, n_estimators=600,
  min_child_samples=200, subsample=0.8/freq1, colsample_bytree=0.8, reg_lambda=1.0` ; groupes = tailles par date ;
  54 features + catégorielles `code`/`cls` ; labels = 5 quantiles par date de z_h20_cs (0..4).
- **Entraînement** : early stopping 50 rounds sur ndcg@10 (15 % dates finales du train purgé) ; seed 0.
  `best_iteration` = **31/34/20/4/2** arbres (sur-arrêt → sous-apprentissage).
- **OOS** : IC journalier −0,0120 (t −0,66) ; Sharpe −0,250 (t −0,65) ; α t −0,07 ; DSR@13 0,008.
  Variante `fix300` (300 arbres, pas d'ES) : IC 0,0143 ; Sharpe 0,318 ; α t 1,37 ; DSR 0,204.

### 6.2 A1 — contrôle MSE (LGBMRegressor)
Même X/params/folds ; cible z_h20_cs, perte L2, early stopping 50 rounds sur l2 → **3/8/1/1/15 arbres**.
IC 0,0455 (t 2,58) ; Sharpe 0,226 (t 1,13) ; α t −0,12 ; DSR@13 0,185 ; folds 1,30/−0,02/0,44/0,67/−0,55.

### 6.3 A1 — spécialistes par classe + combinaisons
LGBMRegressor par classe (fx 12, index 12, metal 7), même cible/params/folds, seeds 0.
`specialists_pooled` (chaque actif noté par son modèle de classe) : Sharpe **0,760** (t 5,90, IC 0,0789
t 3,30, α t 1,67, DSR@13 0,715, null p 0,010, folds 0,61/0,36/0,91/1,44/1,54).
`combination_eq` (rang global + rang intra-classe) 0,573 ; `combination_nnls` (poids NNLS OOF) 0,180 ;
combinaison ridge non contrainte (f1 smoke) écartée (poids instable).

### 6.4 A1 — directionnel (LGBMClassifier + Platt)
Cible `dir_h20` ; `LGBMClassifier` (mêmes params), early stopping logloss, calibration Platt (a,b) sur
validation interne par fold. 78 242 lignes OOS, 2 579 dates. **AUC 0,5204 brut → 0,5289 calibré** ;
Brier skill +0,0031 ; ECE 0,0168 ; portefeuille `p_cal − 0,5` : Sharpe 0,392 (t 2,21), α t 0,12,
DSR@13 0,328, null p 0,089, folds AUC 0,484/0,525/0,518/0,578/0,509.

### 6.5 A1 — distribution t(ν)·s·σ_combo + enveloppe empirique
- **Loi** : r_h ~ Student-t(ν) d'échelle s·σ_combo·√h ; σ_combo = HAR-RV × GJR-GARCH(1,1)-t (multi-horizon) ;
  (ν, s) **roll-forward** (calibrés sur l'année précédente) ; comparateurs : GARCH(1,1)-t recalé, rv20.
- **OOS h=20** (`reports/exp_v3_dist.json`, n 76 344) : CRPS **0,025425** (combo calibré) < GARCH recal 0,025602
  < rv20 0,025994 ; DM combo vs GARCH −9,79 (p 1,3e−22) ; cov90 **0,9005** ; **PIT KS p ≈ 0** (rejeté) ;
  largeur90 0,1437. h=5 : CRPS 0,012840.
- **Enveloppe** : quantiles empiriques roll-forward M/σ, A/σ → pinball M 0,006872 vs ATR-14 0,006894 (4/5 folds) ;
  couverture jointe 90/90 0,8055 (`docs/EXP_V3_APPROACH1.md` §2.4).

### 6.6 A2 — Panel MLP / DeepSets (`src/skuld/models_v3/panel_mlp.py`, NumPy, CPU)
- **Idée** : un encodeur partagé par actif + pooling inter-actifs + contexte de date (informations croisées).
- **Architecture** : MLP partagé 54→64→32 (ReLU) ; `p_t = mean_i h_i` ; `c_t` 61 dims ; tête
  `[h_i, p_t, c_t]` (125) → 32 → 1 (**~11 k paramètres**). Variantes : `panel_flat` (sans pooling/contexte),
  `panel_ctx_skip` (+ chemin linéaire wide&deep).
- **Perte** : MSE sur `rank_pct(z_h20) − 0,5` ; Adam lr 3e-3, wd 1e-3 (matrices), batch = 24 dates,
  max_epochs 120, patience 25, seeds 0/1, ensemble = moyenne des rangs percentiles par date.
- **OOS** (`reports/exp_v3_panel_mlp.json`) : `panel_ctx` ensemble **SR 0,525** (t 2,08), IC 0,0471 (t 2,54),
  α t 1,92, DSR@7 0,624, null p95 0,560 > obs → null non passé ; ×2 0,473 / ×3 0,420.
  `panel_flat` 0,173 ; `panel_ctx_skip` 0,069. **Dynamique d'apprentissage** : non journalisée → NON MESURÉ
  (seulement early stop).

### 6.7 A2 — Transformer temporel + attention cross-actifs, CPU/Numpy (`panel_tf.py`)
- **Architecture** : séquence 60 j (54 features) → 12 patches de 5 j (270 entrées/token) → embed 270→16
  + position apprise ; 1 couche, 1 tête, self-attention temporelle ; LN ; FFN 16→32→16 ReLU ; LN ; dernier
  token ; attention cross-actifs 1 tête sur 31 slots masqués par date (résiduelle + LN) ; tête 16→16→1 ;
  **~7,4 k paramètres**.
- **Perte** : MSE sur rang ; Adam lr 2e-3, wd 1e-3, batch 16 dates, grad-clip 5, max 30 époques, patience 8,
  seeds 0/1 ; hyperparamètres **fixés a priori** (aucun tuning).
- **OOS** : ensemble **SR 0,737** (t 3,36), IC 0,0630 (t 2,95 ; reb 0,0803 t 4,41), α t 1,53, β **0,465**
  (t 12,25), couvert roulant 0,318 (t 0,98), folds 0,46/1,02/0,47/1,48/0,24, ×2 0,674 / ×3 0,610,
  null max 0,485 < 0,737, **DSR@7 0,807** ; seeds 0,459 / 0,745.
- **Dynamique** : non journalisée → NON MESURÉ.

### 6.8 A2 — Transformer panel, PyTorch GPU (`panel_tf_torch.py`) — port fidèle
- **Architecture** (nn.Module, **7 425 paramètres**) : embed 270→16 (patches 5 j, 12 tokens) + pos (12×16) ;
  self-attention temporelle 1 tête (Wq/Wk/Wv 16×16) ; LN sans affine ; FFN 16→32→16 ReLU ; LN ; dernier token ;
  attention cross-actifs 1 tête (31 slots masqués) ; MLP 16→16→1.
- **Pertes disponibles** : `listnet` (softmax(rang/τ), τ=0,1, CE listwise par date), `quantile5` (K=5),
  `pairwise` (RankNet dense, τ=0,1), `mse` (défaut du run MSE). Entrée (B dates × 31 slots × 60 j × 54).
- **Entraînement** : AdamW lr 2e-3, wd 1e-3 (découplé, matrices seules ; 0 biais/pos), batch_dates 16,
  grad_clip 5, max_epochs 30, patience 8, early stopping sur MSE de validation interne (15 % dates),
  seeds 0/1/2, `torch.manual_seed`, cudnn.deterministic ; ensemble = moyenne des rangs percentiles par date.
- **Dynamique (fold f1, MSE)** : s0 best_epoch 1, 9 époques, val MSE 0,08411 (const 0,08323) → 0,08741 ;
  train MSE 0,08178 (ép.1) → 0,08224 (ép.5) ; s1 val 0,08447 (ép.2), train 0,08269 → 0,07926 (ép.5) → 0,07568 (ép.10)
  (train baisse, val monte après ép.2). **6/15 folds** ont val MSE < constante → R² validation ≈ −0,01…+0,01
  (NON MESURÉ pour les autres folds). GPU 18,5–79,7 s/fold/seed.
- **Résultats ListNet** (`reports/exp_v3_panel_tf_torch.json`) : seeds −0,683 / −0,199 / −0,284 ;
  ensemble **−0,346** (t −1,53), IC −0,0501 ; bêta-neutre (proj_beta_cls) seeds 1/2 SR 0,237/0,417 (α t 0,80/0,98)
  → loin du gate.
- **Résultats MSE** (`reports/exp_v3_panel_tf_torch_mse.json`) : seeds 0,825 / 0,690 / 0,376
  (IC 0,0606 / 0,0293 / 0,0744) ; **ensemble SR 1,015 (t 3,62), α t 3,39, β 0,261 (t 4,74),
  couvert roulant 0,982, IC 0,0699 (t 4,12) / reb 0,0829 (t 4,75), folds 0,24/1,22/0,88/1,24/1,45,
  maxDD −5,9 %, ann 5,74 %, vol 5,67 %, turnover 1,406, ×2 0,944 / ×3 0,872,
  null_perm max 0,607 < 1,015, DSR@22 0,917** (N=45 non recalculé → NON MESURÉ). *Meilleur candidat du projet.*

### 6.9 Diagnostic D0–D3 (mêmes familles, réglages / features / labels changés) — `docs/EXP_V3_DIAG.md`
- **D0** : 18 configs LightGBM (lambdarank & MSE) × lr {0,02; 0,05; 0,1} × n_estimators {100, 300, 600},
  sans early stopping ndcg@10 ; sélection par IC de validation. Meilleur test : lambdarank lr 0,05 n600 →
  SR 0,619 (α t 1,97, DSR@41 0,392, val IC 0,0339) ; retenu par validation : mse lr 0,02 n100 (val IC 0,0533)
  → SR 0,194 (α t 0,17, IC 0,0444) — **le choix validation ne transfère pas**. Courbe val IC (lr 0,05) :
  lambdarank 0,016 (10 arbres) → 0,034 (600) ; MSE 0,0396 → 0,050 (plateau 200-600).
- **D1** : +49 features cross-asset (entraînement inchangé mse lr0.02 n100) → SR 0,533 (α t 1,91, IC 0,0531
  t 1,88, DSR 0,289, null p 0,040).
- **D2** : label `r_h5/(rv_20√5)` rang CS → SR 0,710 (t 2,41, α t 1,57, IC 0,0677 t 2,31, DSR 0,511, null p 0,010,
  folds 0,73/1,20/−0,42/1,69/0,18) ; triple-barrière tb_h20 classification → SR −0,271.
- **D3** : ablation sans obligations (91 features) → SR 0,377 (α t 1,32, DSR 0,137) → les drivers obligataires
  apportent.

---

## 7. Transformation prédiction → portefeuille → exécution (`src/skuld/evalp.py`)
- `build_weights(scores, q=0.15, weight_mode="invvol", min_names=10, scale_col="scale")` :
  par date, `k = max(1, floor(n_present×q))` → n≈31 → **k = 4 par jambe** ; long top-k, short bottom-k ;
  poids intra-jambe ∝ 1/scale_i, normalisés à 0,5 par jambe (`scale = rv_20·√20`) → **gross = 1, net = 0**
  (dollar-neutre). min_names=10, score/scale finis et scale > 0.
- Pas d'EMA ni de no-trade band ni de stop-loss/take-profit ni de filtre de régime dans le harnais standard
  (des variantes existent en phase 2 : hl, q, hystérésis — NON réévaluées en v3).
- Turnover = Σ|Δw| par période (rebalance h=20) ; coûts voir §2.3 ; chiffres pour le meilleur candidat
  (torch MSE ensemble) : **turnover 1,406/période ; Sharpe brut 1,087 vs net 1,015 ; ×2 0,944 ; ×3 0,872**.
  Frais moyens en bps par période : **NON MESURÉ** (non stocké pour l'ensemble ; le coût par période est
  dans `detail` des scripts, pas dans le JSON). Concentration : 4 noms par jambe (q=0,15).
- Exposition brute/nette : 1 / 0 par construction. Beta et classes : non neutralisés par défaut ;
  variante bêta-neutre `proj_beta_cls` (sum w=0, sum w·β=0, classes neutres) testée sur A2 ListNet only.

---

## 8. Protocole de validation et tableau exhaustif des résultats

### 8.1 Schéma
Walk-forward expansif à 5 folds, purge par actif de h=20 barres, périodes disjointes (h=20), validation
interne chronologique (15 % des dates du train) pour l'early stopping. Pas de K-fold aléatoire.
- **Registre des essais** : `docs/TRIALS_V3.md` — **N = 45** (v3 : phase 2 A1 13, phase 3 A2 7,
  phase 3bis 3, diagnostic 22). Héritage phase 2 : `docs/TRIALS.md` N = 203.
- **DSR** : `deflated_sharpe_ratio(returns, n_trials, sr_sd=None)` (`src/skuld/metrics.py`) :
  PSR avec benchmark `E[max SR]` sous H0 iid = `sd·((1−γ)z1 + γ·z2)`, `sd = sqrt(1/(n−1))`,
  z1 = Φ⁻¹(1−1/N), z2 = Φ⁻¹(1−1/(N·e)), γ = 0,5772 ; `dsr_counted` au N du rapport.
  PBO : **NON MESURÉ**. Null : permutation des scores intra-date, 100 tirages (p = fraction ≥ observé).

### 8.2 Tableau des essais v3 (tous ; SR = net coûts ×1 ; colonnes : SR | t_hac | α t | IC (t) | DSR | maxDD | turnover | vol ann. | ret ann. | ×2 / ×3)
| id | SR | t_hac | α t | IC (t) | DSR | maxDD | turn | vol | ret | ×2 / ×3 |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| A1 rank_lambdarank | −0,250 | −0,65 | −0,07 | −0,0120 (−0,66) | 0,008 | −0,273 | 1,28 | 0,054 | −0,0149 | −0,326/−0,403 |
| A1 mse_control | 0,226 | 1,13 | −0,12 | 0,0455 (2,58) | 0,185 | −0,152 | 1,36 | 0,071 | 0,0136 | 0,178/0,130 |
| A1 rank_lambdarank_fix300 | 0,318 | 0,93 | 1,37 | 0,0143 (0,48) | 0,204 | −0,202 | 1,43 | 0,076 | 0,0216 | 0,257/0,196 |
| A1 spec_fx | 0,146 | 0,41 | 0,33 | 0,0146 (0,35) | 0,108 | −0,147 | 1,56 | 0,051 | 0,0061 | 0,109/0,072 |
| A1 spec_index | 0,282 | 1,16 | 0,92 | 0,0853 (3,14) | 0,210 | −0,114 | 1,61 | 0,070 | 0,0175 | 0,196/0,109 |
| A1 spec_metal | −0,032 | −0,15 | −0,40 | 0,0661 (1,72) | 0,035 | −0,563 | 1,28 | 0,189 | −0,0239 | −0,098/−0,163 |
| A1 specialists_pooled | 0,760 | 5,90 | 1,67 | 0,0789 (3,30) | 0,715 | −0,150 | 1,22 | 0,083 | 0,0611 | 0,710/0,660 |
| A1 combination_eq | 0,573 | 3,13 | 0,61 | 0,0589 (3,67) | 0,536 | −0,162 | 1,52 | 0,073 | 0,0398 | 0,519/0,463 |
| A1 combination_nnls | 0,180 | 0,69 | −0,12 | 0,0455 (2,85) | 0,145 | −0,109 | 1,50 | 0,045 | 0,0071 | 0,091/0,001 |
| A1 dir_rule_pcal | 0,392 | 2,21 | 0,12 | 0,0245 (1,02) | 0,328 | −0,116 | 1,29 | 0,078 | 0,0278 | 0,343/0,294 |
| A2 panel_ctx (ens) | 0,525 | 2,08 | 1,92 | 0,0471 (2,54) | 0,624 | −0,126 | 1,45 | 0,101 | 0,0490 | 0,473/0,420 |
| A2 panel_flat (ens) | 0,173 | 0,86 | −2,18 | 0,0673 (3,12) | 0,217 | −0,168 | 1,18 | 0,086 | 0,0111 | 0,125/0,078 |
| A2 panel_ctx_skip (ens) | 0,069 | 0,26 | −0,95 | 0,0420 (2,39) | 0,122 | −0,184 | 1,39 | 0,056 | 0,0023 | −0,006/−0,081 |
| A2 panel_tf CPU (ens) | 0,737 | 3,36 | 1,53 | 0,0630 (2,95) | 0,807 | −0,093 | 1,33 | 0,071 | 0,0508 | 0,674/0,610 |
| A2 torch ListNet ens | −0,346 | −1,53 | 0,35 | −0,0501 | 0,002 | — | — | — | — | −0,405/−0,463 |
| **A2 torch MSE seed0** | 0,825 | 2,12 | 1,62 | 0,0606 (3,64) | 0,792 | −0,077 | 1,44 | 0,066 | 0,0536 | 0,758/0,691 |
| **A2 torch MSE seed1** | 0,690 | 2,04 | 1,57 | 0,0293 (1,73) | 0,612 | −0,081 | 1,42 | 0,061 | 0,0412 | 0,615/0,540 |
| **A2 torch MSE seed2** | 0,376 | 1,52 | −0,12 | 0,0744 (4,30) | 0,252 | −0,235 | 1,41 | 0,079 | 0,0268 | 0,322/0,268 |
| **A2 torch MSE ensemble** | **1,015** | **3,62** | **3,39** | **0,0699 (4,12)** | **0,917** | **−0,059** | **1,41** | **0,057** | **0,0574** | **0,944/0,872** |
| D1 cross_asset_full | 0,533 | 1,64 | 1,91 | 0,0531 (1,88) | 0,289 | −0,154 | 1,17 | 0,067 | 0,0339 | 0,486/0,439 |
| D2 riskadj5_cs_rank | 0,710 | 2,41 | 1,57 | 0,0677 (2,31) | 0,511 | −0,132 | 1,34 | 0,073 | 0,0502 | 0,656/0,601 |
| D2 tb_h20_ev | −0,271 | −0,96 | −0,30 | −0,0376 (−1,44) | 0,001 | −0,312 | 1,45 | 0,079 | −0,0243 | −0,330/−0,388 |
| D3 cross_asset_no_bonds | 0,377 | 1,03 | 1,32 | 0,0482 (1,67) | 0,137 | −0,212 | 1,16 | 0,070 | 0,0241 | 0,334/0,291 |

**Grille D0 (18 configs, LightGBM, folds v3, h=20)** — `reports/exp_v3_diag_d0.json` (val IC ; SR ; α t ; DSR@41) :

| config | val IC | SR | α t | IC (t) | DSR | folds (f1..f5) |
|---|---:|---:|---:|---:|---:|---|
| lambdarank lr.05 n600 | 0,0339 | 0,619 | 1,97 | 0,0266 (0,91) | 0,392 | 0,87/1,01/−1,08/1,59/0,50 |
| mse lr.05 n100 | 0,0457 | 0,413 | 0,97 | 0,0301 (0,89) | 0,167 | – |
| lambdarank lr.1 n600 | 0,0424 | 0,377 | 1,33 | 0,0070 (0,29) | 0,136 | – |
| lambdarank lr.05 n300 | 0,0283 | 0,318 | 1,37 | 0,0143 (0,48) | 0,078 | – |
| mse lr.1 n300 | 0,0453 | 0,218 | 0,25 | 0,0308 (0,99) | 0,058 | – |
| lambdarank lr.02 n600 | 0,0311 | 0,212 | 1,10 | 0,0091 (0,30) | 0,051 | – |
| lambdarank lr.1 n300 | 0,0394 | 0,201 | 1,07 | 0,0053 (0,20) | 0,049 | – |
| **mse lr.02 n100 (retenu val)** | **0,0533** | 0,194 | 0,17 | 0,0444 (1,46) | 0,054 | – |
| mse lr.05 n300 | 0,0495 | 0,177 | 0,34 | 0,0275 (0,83) | 0,046 | – |
| mse lr.1 n100 | 0,0453 | 0,176 | 0,09 | 0,0365 (1,14) | 0,049 | – |
| mse lr.1 n600 | 0,0465 | 0,173 | −0,07 | 0,0315 (1,05) | 0,045 | – |
| lambdarank lr.05 n100 | 0,0287 | 0,105 | 1,19 | 0,0057 (0,19) | 0,023 | – |
| mse lr.02 n600 | 0,0526 | 0,102 | 0,01 | 0,0264 (0,79) | 0,028 | – |
| lambdarank lr.02 n300 | 0,0282 | 0,050 | 0,96 | 0,0071 (0,23) | 0,019 | – |
| mse lr.02 n300 | 0,0517 | 0,034 | −0,30 | 0,0289 (0,90) | 0,018 | – |
| mse lr.05 n600 | 0,0489 | 0,008 | −0,14 | 0,0258 (0,78) | 0,015 | – |
| lambdarank lr.1 n100 | 0,0288 | −0,003 | 0,65 | 0,0015 (0,06) | 0,014 | – |
| lambdarank lr.02 n100 | 0,0247 | −0,048 | 0,41 | 0,0014 (0,05) | 0,009 | – |

**À la marge (pré-sélections comptées)** : 3 configs A2 (lueur/wd sur f1) listées dans
`docs/EXP_V3_PANEL_MLP.md` §2 ; 1 combinaison ridge-z rejetée sur f1 (`reports/exp_v3_specialists_rejected_ridge_z_f1.json`).
**Héritage phase 2 (N=203, `docs/TRIALS.md`)** : P1_rank h5 SR **2,288** (t 6,44, α t 6,26, DSR@203 1,000, folds
0,90/1,23/2,73/3,34/2,94), h20 1,658 ; gates G1/G2/G4/G5/G6 PASS, G3 FAIL (h20) ; **ne fait pas partie de la
refonte v3** (panier 93 actifs, autre harnais).

### 8.3 Stabilité
- Dispersion inter-seeds (torch MSE) : SR 0,825 / 0,690 / 0,376 ; IC 0,0606 / 0,0293 / 0,0744 ; l'ensemble
  monte à 1,015 par diversification des rangs. ListNet : −0,683 / −0,199 / −0,284.
- Par année (torch MSE ensemble, rendement ; Sharpe) : 2017 −1,81 % / −0,50 ; 2018 +3,73 % / 0,81 ;
  2019 −0,62 % / −0,20 ; 2020 +21,42 % / 1,95 ; 2021 +8,30 % / 1,49 ; 2022 +3,30 % / 0,45 ;
  2023 +6,51 % / 1,13 ; 2024 +5,21 % / 1,43 ; 2025 +9,61 % / 1,65 ; 2026 +4,43 % / 1,12.
  IC par fold : 0,014 / 0,018 / 0,088 / 0,109 / 0,123 (t HAC 0,55 / 0,65 / 1,80 / 3,34 / 2,81).
- Par actif (meilleurs/pires contributeurs) : **NON MESURÉ**. Par régime de volatilité : **NON MESURÉ**
  (v3). Win rate / profit factor : **NON MESURÉS**. Sensibilité q / hl / SPA : non refaite en v3 → **NON MESURÉ**.

---

## 9. État du code, bugs et limites connues

### 9.1 Tests
- `D:/SKULD/.venv/Scripts/python.exe -m pytest tests -q -p no:warnings` → **222 tests collectés, 19 fichiers**
  (`pytest --collect-only`), tous verts. Tests v3 : `test_features_v3.py` (4), `test_v3a1_common.py` (6),
  `test_panel_mlp_v3.py` (5), `test_panel_tf_v3.py` (4), `test_panel_tf_torch_v3.py` (6, dont parité CPU/CUDA).
- Déterminisme : seeds fixés, `cudnn.deterministic=True`, ordre des blocs fixé ; re-run à l'identique vérifié
  par tests unitaires (mêmes sorties même seed) ; ré-exécution complète bout-en-bout : NON MESURÉE.

### 9.2 Bugs corrigés (liste non exhaustive, sources docs)
- `baselines.garch_sigma_path` : `cond.iloc[-1]` (arch ≥ 8 renvoie ndarray) → repli silencieux vol constante
  ν=8 pour tous les folds (phase 2) → corrigé + test régression.
- Harnais initial : rebalancement sur `dates[::5]` calendaire (dates week-end, périodes 3–15 barres) →
  remplacé par `evalp` (grille jours ouvrés, périodes disjointes, rendements simples, coûts mesurés, HAC).
- Filtre spread reconstruit après le test (phase 2) → `data/spreads_pre2016.csv` refait pré-test.
- pandas 3 : `ts` en datetime64[us, UTC] → `astype(int64)` en µs (piège corrigé).
- `reports/panel_v3_audit.json` & features : 34 fichiers au lieu de 31 (parquets obsolètes) → supprimés,
  audit recalculé (`docs/REVIEW_V3_P0_P1.md`).
- `exp_rank_cs.py` : `KeyError 'hh20'` (boucle ic), `None` sur `hedged_rolling_sharpe` (format) → corrigés.
- `exp_v3_diag_d1/d2.py` : `parse_head` préfixait deux fois `diag/d0/` (`KeyError`) → corrigé (`13c8748`).
- `exp_vol.py` tz/ω, `exp_envelope_v3.py` conformal, `exp_distrib_v3.py` schéma pyarrow : corrigés (phase 2).

### 9.3 Limites / raccourcis assumés
- **Coûts** : spread = proxy Dukascopy pré-2017, **commission 0**, **financing 0** (placeholders) ; pas de
  slippage, pas d'impact, pas de capacité ; coûts Exness réels à collecter (étape 4.2).
- **Puissance** : 128 périodes h=20 ; DSR non recalculé à N=45 pour le meilleur candidat (0,917 à N=22) ;
  aucun essai ne satisfait α t > 2 **et** DSR ≥ 0,95 (meilleur α t 3,39, meilleur DSR 0,917).
- **Données** : 31 actifs seulement, 2017+ pour le panel v3 (CHI/US2000/XPT plus courts), pas de VIX
  (VOL.IDX-USD ne commence qu'en 2022-10), pas de volume FX, pas de carnet, pas de news/COT.
- **Hyperparamètres** : A1 hérités de la phase 2, aucun tuning croisé (sauf D0) ; A2 fixés a priori ;
  pas de CV interne des hyperparamètres ; pas de SHAP sur le modèle de base.
- **Labellisation** : z_h20 normalisé par σ_t·√20 ; PIT rejeté (KS p≈0) → la loi t·σ_combo n'est pas
  distributionnellement calibrée ; triple-barrière classification échoue.
- **Validation** : aucun hold-out scellé ; toutes fenêtres de test lues plusieurs fois → risque de
  sur-ajustement au test (N=45 essais comptés, mais les réglages D0 sélectionnés par val ne transfèrent pas).
- **Non mesuré** (liste) : colinéarité/VIF, win rate/profit factor, contribution par actif, par régime,
  frais moyens bps par période, PBO, SPA v3, P&L paper trading.

### 9.4 Réutilisable tel quel vs à refaire
- **Réutilisable** : `src/skuld/{universe_v3,features_v3,splits_v3,labels,data,evalp,metrics}.py` ;
  panel `data/panel_v3/1d` + `data/spreads_v3.csv` ; harnais `evalp` (folds v3, IC, DSR, null) ;
  `src/skuld/models_v3/panel_tf_torch.py` (GPU, déterministe, testé) ; scripts d'éval
  (`exp_v3_panel_tf_torch.py`, `exp_v3_diag_d*.py`, `v3a1_common.py`).
- **À refaire / compléter** : coûts Exness réels (spread, commission, swap) ; financer un vrai hold-out
  ou au minimum SPA/sensibilité v3 ; tuning des hyperparamètres (A1 + A2) sur validation ; combinaison
  D1+D2 non testée ; PIT/calibration ; attribution par actif ; SHAP ; comparaison CatBoost/XGBoost ;
  paper trading.

---

### Annexe — sources principales
`reports/panel_v3_audit.json`, `reports/panel_v3_features.json`, `reports/v3_harness_check.json`,
`reports/baselines_v3.json`, `reports/exp_vol_v3_31.json`, `reports/exp_v3_rank.json`,
`reports/exp_v3_specialists.json`, `reports/exp_v3_dir.json`, `reports/exp_v3_dist.json`,
`reports/exp_v3_panel_mlp.json`, `reports/exp_v3_panel_tf.json`, `reports/exp_v3_panel_tf_torch.json`,
`reports/exp_v3_panel_tf_torch_mse.json`, `reports/exp_v3_diag_d0.json` … `d3`, `reports/ew_test_window_v3.json` ;
`docs/PHASE0_V3_REPORT.md`, `docs/EXP_V3_APPROACH1.md`, `docs/EXP_V3_APPROACH2.md`,
`docs/EXP_V3_PANEL_TF_TORCH.md`, `docs/EXP_V3_DIAG.md`, `docs/TRIALS_V3.md`, `docs/METHODOLOGIE_V3.md`,
`docs/RESULTS.md`, `docs/ROADMAP_V3_WORK.md`.
