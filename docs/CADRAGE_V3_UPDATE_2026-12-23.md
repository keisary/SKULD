# SKULD — Cadrage v3 : mise à jour 23/12 (panier 31, features noyau+ajout, filtre dow ≤ 4, deux approches IA)

Complément à `docs/CADRAGE_V3.md`. Décisions prises le 23/12 par Jovanny ; propositions de
l'agent marquées ⏳ tant qu'elles ne sont pas validées.

## 1. Panier figé — 31 instruments (Dukascopy)

- **FX (12)** : EUR-USD, USD-JPY, GBP-USD, AUD-USD, USD-CAD, USD-CHF, NZD-JPY, EUR-JPY, EUR-GBP,
  AUD-JPY, CAD-JPY, EUR-CHF
- **Indices (12)** : USA500, USATECH, USA30, DEU, GBR, FRA, EUS, JPN, ESP, AUS, USSC2000,
  **CHI.IDX-USD (China A50 — téléchargé : 2 426 barres, 2017-07-17 → 2026-12-18, validé)**
- **Métaux/énergie (7)** : XAU-USD, XAG-USD, XPT.CMD-USD, BRENT.CMD-USD, LIGHT.CMD-USD,
  GAS.CMD-USD, COPPER.CMD-USD (XPD exclu — échelle Dukascopy cassée)
- Les symboles Exness ne servent qu'à l'exécution ; les codes Dukascopy sont la référence données.
- **Substitutions (23/12, après audit de couverture Dukascopy)** : NZD-USD → NZD-JPY (trou
  2005-2009), GBP-JPY → CAD-JPY (trou 2005-2009), HKG.IDX-HKD → ESP.IDX-EUR (trou 2025-12-12 →
  2026-01-08). Tous trois remplacent par des paires/indices à couverture ≥ 0.999.
- **Composition exacte : 31 instruments = 12 FX + 12 indices + 7 métaux/énergie** (XAU, XAG, XPT,
  BRENT, LIGHT, GAS, COPPER). Correction du 23/12 : le « 34 » annoncé était une erreur de comptage ;
  XPD exclu (échelle Dukascopy cassée) ; pas de softs (cacao/café/sucre : historique 2017+, spreads
  larges) ni de XAU-EUR/XAU-XAG (redondants).

## 2. Calendrier — filtre dow ≤ 4 (décidé)

- Dukascopy 1d inclut une barre « dimanche » (dow = 6, partielle, ~16 % des lignes FX/indices,
  volume minuscule) → **on filtre les barres samedi/dimanche** (dow ≤ 4).
- Le retour du lundi intègre le gap du week-end (comportement normal d'une barre journalière) ; la
  grille d'évaluation (jours ouvrés) reste cohérente avec ce filtre.
- Historiques courts : CHI 2017, US2000 2018, XPT 2021, XAG 2014 → fenêtre d'évaluation principale
  **2017+** (les folds antérieurs n'ont que FX + indices longs).

## 3. Features — noyau + ajouts (décidé)

**Noyau (gardé de l'existant, validé par l'audit `scripts/feat_audit_v3.py`)** :
- volatilité multi-échelle : `rv_5, rv_10, rv_20, rv_60, parkinson_20, garman_klass_20,
  atr_14_pct, vol_of_vol_20_60` (|IC| 0.035–0.046 = le plus porteur)
- rendements : `ret_1, ret_5, ret_20, ret_60`
- momentum/trend : `zscore_20, zscore_50, drawdown_20, drawup_20, sma_ratio_20_60`
- bougies : `hl_range, body_frac, upper_wick, lower_wick, gap`
- cross-sectionnel existant : 12 rangs CS, 5 features de marché (`cs_mkt_*`, `cs_disp_20`,
  `cs_breadth_20`), 3 relatives (`cs_ret20_rel, cs_ret60_rel, cs_vol_rel`)
- temps : `dow, month`

**Ajouts justifiés par le cadrage multi-marché** :
- rangs CS étendus aux features de vol (rv_5/10/60, parkinson, atr, vol_of_vol) ;
- vol relative par classe (rv / médiane de classe) ;
- bêta roulant au panier (60 j) ; corrélation roulante à la classe (60 j) ;
- skew / kurtosis roulants des rendements (10/20 j) ;
- régime : rv_20 vs médiane 1 an (z-score de vol) ;
- saisonnalité simple (déjà dow/month).

**Retirés** (audit : |IC| ≤ 0.006 ou artefacts) : `rsi_14, stoch_k_14, stoch_d_3, macd_hist_pct,
bb_z_20, range_ratio_20, hour, hour_sin, hour_cos` ; **volume exclu par défaut** (`lvol`,
`lvol_z_20`, `vol_ratio_20`, `dlogvol_1`) — FX volume = broker, indices = fournisseur ;
à tester en option plus tard.

## 4. Labels (contrat)

- **Principal (relatif)** : rang cross-sectionnel par date du rendement futur h=20
  (`z_h20` → percentile par date, centré) — reprend le label qui a fait le résultat SKULD.
- **Secondaire (directionnel)** : signe / rendement futur z-standardisé à h=20, par actif.
- **Sécurité (vol/queue)** : excursion max favorable `M`, adverse `m`, triple-barrière ±k·σ√h
  (déjà dans `labels.py`, à réutiliser).
- **Exécution supposée** : entrée au close de t, sortie au close de t+h ; purge = h barres (20) ;
  secondaires h ∈ {1, 5, 40} évalués pour information.
- **Horizon principal : h=20** (décidé). Les autres = secondaires (pas des essais séparés).

## 5. Deux approches IA parallèles (esquisses — ⏳ à valider en détail)

Tête = ce que les deux approches doivent résoudre, par date, sur 31 instruments :
**A) le rang cross-sectionnel** (quelle brique donne le score qui classe) ; **B) le signe/rendement
directionnel** ; **C) vol/queue en socle** (déjà σ_combo/HAR-GJR ; sera mis à jour si besoin).

### Approche 1 — « expert tabulaire + combinaison supervisée » (inspirée du succès SKULD)
- Base : LightGBM / CatBoost sur les features noyau+ajout, deux têtes : régression sur le score
  cross-sectionnel (MSE sur z_h_cs ou label rang centré) + **lambdarank** (LGBMRanker, groupes =
  dates, K quantiles, ndcg@10) — le combo qui a donné 2.288 en SKULD.
- Ajout : modèle **par classe** (FX, indices, métaux) + **modèle global** cross-marché ; combinaison
  par moyenne pondérée ou méta-modèle (stacking logistique / ridge sur les sorties out-of-fold).
- Directionnel : LightGBM binaire sur le signe (probabilité calibrée) — ou probit.
- Vol/queue : réutiliser `volmodels.py` (HAR-RV × GJR-GARCH(1,1)-t) sur le panier 31 → σ_combo ;
  enveloppe M/A quantiles empiriques → labels de queue.
- Avantages : données tabulaires 1d = peu de samples par instrument (≈ 2 500 jours), pas besoin de
  Deep ; c'est ce qui gagne en finance cross-sectionnelle (« GBM tabulaire reste roi »).
- Risques : la tête directionnelle absolue est faible (AUC ~0.53 en SKULD) ; le rang marche.

### Approche 2 — « architecture neurale multi-actifs (panel / set) »
- Idée : un **réseau partagé** entre actifs qui lit en entrée la matrice (actifs × features à t) et
  produit une prédiction par actif — capture **les relations cross-sectionnelles et inter-classes**
  (corrélations, lead-lag, dispersion) que le modèle tabulaire par-actif doit approximer via
  features manuelles.
- Candidates :
  - **Transformer temporel** par actif (encoder 60–120 jours de features → représentation) +
    **attention cross-actifs** par date (set encoder / transformer avec token = actif) ;
  - **Panel MLP / DeepSets** : MLP partagé sur [features actif, features relatives au marché] —
    plus simple, à tester avant le Transformer ;
  - **Variate-level attention** (type DeepAR cross-sectional / Temporal Fusion Transformer) ;
  - option séquence : GRU/TCN par actif sur 60 j, puis mixage cross-actif.
- Sortie : un score par (date, actif) → même juge que l'approche 1 (rang h=20), plus tête
  directionnelle et quantiles (distribution).
- Avantages : exploite la structure multi-marché ; « IA au centre » ; potentiel si les features
  tabulaires plafonnent.
- Risques : peu de données (≈ 2 400 dates × 31 noms), surapprentissage, meilleure performance
  difficile à obtenir avec ce volume — d'où la comparaison **contre l'approche 1 comme baseline**.

**Juge des deux approches (same harness)** : même panel, mêmes folds purgés, même harnais `evalp`
(IC journalier, P&L net, α t_hac, Sharpe couvert, DSR à N compté, null permutation, coûts ×2/×3) ;
la meilleure est retenue sur le harnais, pas sur un score d'entraînement. Les deux comptent dans
`docs/TRIALS.md`.

## 6. Restes ouverts

- ⏳ Valider les deux approches (et l'ordre / le périmètre exact de l'approche 2 : DeepSets vs
  Transformer vs GRU séquentiel).
- ⏳ Le **volume** : exclu par défaut — confirmer.
- ⏳ Architecture de combinaison des têtes (un seul modèle multi-sorties vs têtes séparées).
- ⏳ `docs/TRIALS.md` : repartir de N=0 pour la refonte v3 (l'historique SKULD reste en référence).
- ⏳ Critères de passage remis à jour (h principal = 20 ; seconde date → folds 2017+).
