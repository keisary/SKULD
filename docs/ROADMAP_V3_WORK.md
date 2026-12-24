# SKULD v3 — Roadmap de travail (refonte swing 1d multi-marché)

Écrit le 23/12/2026 (v2 — réorganisée : **plus de branche `v3` séparée** : `main` est la branche
courante ; on travaille par étapes dans `main`, et les deux approches (A1 / A2) tournent en
**parallèle dans des worktrees** une fois les données/baselines/harnais posés).

Décisions de cadrage : `docs/CADRAGE_V3.md` + `docs/CADRAGE_V3_UPDATE_2026-12-23.md`.
Décisions par défaut (recommandations de l'agent acceptées) : approche 2 = DeepSets/MLP+contexte
d'abord, Transformer seulement si elle apporte ; têtes séparées d'abord (rang / direction / vol),
multi-task ensuite ; volume exclu ; classes = fx / index / metal (3 spécialisés + global).

Chaque étape a : **but → livrables → critère de réussite (mesurable) → ce qui bloque la suite**.
Une étape non réussie = on l'écrit (`docs/EXP_*.md`, échec + cause) et on décide : itérer, ou
changer d'approche. Jamais on ne passe en bonheur.

## Ordre d'exécution (dépendances)

```
Phase 0 (données/features/harnais) ──► Phase 1 (baselines) ──► ┬─► Phase 2 (approche 1) ─┐
                                                                └─► Phase 3 (approche 2) ─┴─► Phase 4 (validation + preuve d'argent)
```

- **Séquentiel** : Phase 0 puis Phase 1 — rien ne peut être jugé avant (pas de harnais, pas de
  baselines à battre).
- **Parallèle dès que 0 et 1 sont posés** : approche 1 (tabulaires) et approche 2 (réseau panel)
  dans **deux worktrees distincts** (`wt/v3-a1`, `wt/v3-a2`), mêmes folds, même harnais ; elles se
  rejoignent à la décision d'architecture (Phase 4).
- Pas de branche `v3` séparée : `main` = intégration pour la v3 (`phase2` reste le tag de la
  phase 2 clôturée, `phase2-final`).
- **Données** : pas de retéléchargement — le stock `data/bars/1d/` (94 instruments, dont CHI
  A50 fraîchement téléchargé) est la source ; le panel v3 est **reconstruit** (features + labels
  + filtre dow ≤ 4) depuis ce stock.

## État d'avancement

- ✅ **Phase 0 terminée (23/12/2026)** — `docs/PHASE0_V3_REPORT.md` : panel 31 (140 583 lignes,
  dow ≤ 4), 54 features, labels h=1/5/20/40, folds v3 (2017-2026), `data/spreads_v3.csv`,
  check harnais (EW long Sharpe 0.483 ; score démo `cs_ret_20` −0.17). Substitutions :
  NZD-USD → NZD-JPY, GBP-JPY → CAD-JPY, HKG → ESP.IDX-EUR (trous Dukascopy).
- ✅ **Phase 1 terminée (23/12/2026)** — `docs/EXP_BASELINES_V3.md` : EW long SR 0.494 (t 2.62) ;
  mom 12-1 0.124, meanrev5 0.083, trend 20/60 −0.142, lowvol −0.512 (tous ≈ nuls/négatifs) ;
  `docs/EXP_VOL_V3B.md` : σ_combo (HAR×GJR) QLIKE 0.440/0.295 vs rv20 0.541/0.437, 5/5 folds,
  cov90 cal 0.903/0.907.
- ✅ **Phases 2 et 3 faites (24/12/2026, merges `4e029f3` / `0f59e20`, N=20)** — `docs/EXP_V3_APPROACH1.md`,
  `docs/EXP_V3_APPROACH2.md` :
  - A1 : G_rank **FAIL** (lambdarank SR −0.25, MSE control IC 0.046 t 2.58, fix300 0.318) ;
    G_spec PASS (pooled specialists SR **0.760**, t 5.90, IC 0.079, folds 5/5, α t 1.67, DSR 0.715) ;
    G_dir PASS marginal (AUC 0.529) ; G_dist PASS (CRPS 0.025425 < GARCH recal 0.025602, 5/5 folds).
  - A2 : Panel MLP SR 0.525 (IC 0.047 t 2.54) ; **Transformer SR 0.737 > EW 0.663** (IC 0.063 t 2.95,
    folds 5/5, null passé) **mais β 0.465 → α t 1.53, couvert 0.318, DSR 0.807, seeds dispersés**.
  - Verdict : aucun système retenu (α t > 2 et DSR ≥ 0.95 non atteints) ; meilleurs candidats :
    pooled specialists (A1) et Transformer panel (A2).
- ⏳ **Prochaine étape : Phase 4** — décision d'architecture, validation (sensibilité, null, ×2/×3,
  seeds, SPA), coûts Exness réels + capacité, paper trading.

---

## Phase 0 — Fondations (données, panel, features, labels, harnais)

### Étape 0.1 — Panel 31 instruments (filtre dow ≤ 4), données vérifiées
- **But** : reconstruire le panel 1d du panier 31 (12 FX + 12 indices dont CHI + 7 métaux/énergie),
  calendrier lundi-vendredi (dow ≤ 4), barres Dukascopy validées.
- **Livrables** : `src/skuld/panel_v3.py` (ou équivalent), `data/panel_v3/1d/*.parquet`,
  `reports/panel_v3_audit.json` (lignes/actif, début/fin, trous, doublons, sauts > 15 %).
- **Critères** : 31/31 fichiers ; 0 doublon ; 0 barre dow ≥ 5 ; couverture ≥ 95 % des jours ouvrés
  par actif sur sa période ; aucun NaN open/high/low/close ; volume ignoré (pas de garde).
- **Bloque la suite ?** Oui — tout dépend de ce panel.

### Étape 0.2 — Features noyau + ajouts, labels
- **But** : implémenter la liste `noyau + ajouts` (≈ 30-40 features, cf. cadrage §3) et les labels
  (rang CS h=20 principal ; directionnel z_h20 ; vol/queue M, m, triple-barrière ; secondaires
  h=1, 5, 40).
- **Livrables** : `src/skuld/features_v3.py`, `src/skuld/labels_v3.py`, tests unitaires
  (`tests/test_features_v3.py`, `test_labels_v3.py`), `reports/panel_v3_features.json` (finitude,
  zéro-var, IC univarié vs rang h=20, par groupe).
- **Critères** : ≥ 99 % des features finies après `WARMUP_V3` (les NaN de warmup sont normaux) ; aucune feature constante ;
  aucune fuite (test explicite : corréler la feature avec le rendement futur doit être nul en
  décalage négatif / la construction n'utilise que des données ≤ t) ; labels h=20 non NaN sur
  ≥ 95 % des dates ; purge de 20 barres appliquée à la construction des folds.
- **Bloque ?** Oui.

### Étape 0.3 — Harnais v3 (évaluation) et folds
- **But** : réutiliser `src/skuld/evalp.py` + `eval_cs_seed1.Harness` sur le panier 31, folds
  purgés à partir de 2017 (historiques courts), cost model réel Exness (spread + commission +
  financement × jours) remplaçant le spread médian 2016.
- **Livrables** : `data/spreads_v3.csv` (spread réel par instrument + financement quotidien,
  source Exness), `src/skuld/evalp_v3.py` ou config, `docs/TRIALS_V3.md` (N repart de 0),
  `scripts/eval_cost_model_check.py`.
- **Critères** : la réplication « zéro » tourne (un portefeuille égal-poids sur le panier, P&L
  net) ; le harnais accepte un score et rend Sharpe/t_hac/α t/DSR/folds/null ; 2 folds minimum
  entièrement couverts (≥ 2017) ; tests de `evalp` verts.
- **Bloque ?** Oui pour juger tout résultat.

---

## Phase 1 — Baselines à battre (rien n'est un résultat sans les battre)

### Étape 1.1 — Baselines naïves
- **But** : produire le seuil de référence — portefeuille **equal-weight long** du panier ;
  **momentum 12-1** (classement par rendement 12 mois skip 1 mois) ; **mean-reversion 5 j** ;
  **trend SMA 20/60** ; **vol-cible** simple.
- **Livrables** : `scripts/baselines_v3.py`, `reports/baselines_v3.json`.
- **Critères** : chaque baseline évaluée sur le harnais v3 (Sharpe, t_hac, α t vs EW, DSR, folds,
  coûts ×2/×3) ; tableau unique ; aucune ne « gagne » sans coûts (si elles perdent net, c'est une
  info : le coût de référence).
- **Bloque ?** Non — mais toute approche IA doit les battre.

### Étape 1.2 — Socle vol/queue (module σ_combo sur 31)
- **But** : refaire le module A existant (HAR-RV × GJR-GARCH(1,1)-t) sur le panier 31, filtres
  dow ≤ 4, h=20 → σ_combo ; évaluer CRPS/couverture vs GARCH recal et rv20.
- **Livrables** : `scripts/exp_vol_v3_31.py`, `reports/exp_vol_v3_31.json`, doc.
- **Critères** : QLIKE σ_combo < rv20 sur les 2 folds de test ; CRPS < rv20/HAR (le « GARCH recal »
  complet est reporté en 2.4) ; couverture 90 % ∈ [0.88, 0.92] après calibration ; pas de NaN.
- **Bloque ?** Non pour la tête de rang ; oui pour les labels de queue.

---

## Phase 2 — Approche 1 : experts tabulaires + combinaison

### Étape 2.1 — Tête de rang lambdarank (le cœur)
- **But** : `LGBMRanker` (groupes = dates, labels = quantiles K=5 du z_h_cs, ndcg@10) sur les
  features v3, folds 2017+, **h=20** ; + variante régression MSE sur label centré comme contrôle.
- **Livrables** : `scripts/exp_v3_rank.py`, prédictions `out/preds_v3_rank_s0/h20/*.parquet`,
  `reports/exp_v3_rank.json`, doc `docs/EXP_V3_RANK.md`.
- **Critères** : IC journalier du score composite > baseline 1.1 ; Sharpe net > baseline ; α t > 2 ;
  folds positifs ; DSR@N ≥ 0.95 ; null permutation ne l'atteint pas ; tient à coûts ×2/×3.
- **Bloque ?** Non — c'est le point de comparaison de l'approche 2.

### Étape 2.2 — Modèles par classe + global, combinaison apprise
- **But** : entraîner 3 spécialisés (fx, index, metal) + 1 global ; combiner (stacking
  logistique/ridge sur sorties out-of-fold, ou moyenne pondérée par validation interne).
- **Livrables** : `scripts/exp_v3_specialists.py`, `reports/exp_v3_specialists.json`, doc.
- **Critères** : la combinaison bat le global seul **et** le meilleur spécialisé seul sur le
  harnais (IC et Sharpe) ; stabilité des poids de combinaison entre folds (écart < 50 %) ; 2
  essais comptés (global, combinaison).
- **Bloque ?** Non.

### Étape 2.3 — Tête directionnelle (signe h=20)
- **But** : LightGBM binaire sur le signe du rendement futur (probabilité calibrée), évalué par
  AUC, Brier, calibration, et une règle simple de portefeuille.
- **Critères** : AUC > 0.52 hors échantillon ; Brier skill > 0 ; calibration ECE < 0.05 ; sinon
  on note « directionnel faible » (comme SKULD) et on n'insiste pas.
- **Bloque ?** Non.

### Étape 2.4 — Tête de distribution / queue (h=20)
- **But** : réutiliser le module B (t(ν)·s·σ_combo roll-forward) et C (enveloppe M/A quantiles
  empiriques) sur le panier 31 + labels de barrière.
- **Critères** : CRPS < GARCH recal ; pinball M < ATR-14 ; joint 90/90 ∈ [0.78, 0.84] ; PIT :
  on accepte l'échec documenté de B2 (comme SKULD) mais on le mesure.
- **Bloque ?** Non.

### Étape 2.5 — Consolidation approche 1
- **But** : pipeline v3 unifié `scripts/skuld_v3_pipeline.py` (données → features → têtes →
  portefeuille → gates), rapport unique ; **verdict de l'approche 1**.
- **Critères** : pipeline reproductible (1 commande) ; rapport `reports/v3_pipeline.json` avec
  gates PASS/FAIL ; N compté ; doc de clôture `docs/EXP_V3_APPROACH1.md`.
- **Bloque ?** Non — mais c'est la référence pour l'approche 2.

---

## Phase 3 — Approche 2 : réseau neuronal multi-actifs (panel / set)

### Étape 3.1 — Panel MLP / DeepSets + contexte (2a)
- **But** : réseau partagé sur [features actif, features relatives marché/classe] + contexte de
  date (moyenne/dispersion) → score par actif ; même cible rang h=20 ; PyTorch CPU (GTX 1660 Ti
  6 Go disponible), seeds 0/1, early stop validation interne.
- **Livrables** : `src/skuld/models_v3/panel_net.py`, `scripts/exp_v3_panel_mlp.py`,
  `reports/exp_v3_panel_mlp.json`, doc.
- **Critères** : se bat **contre** l'approche 1 sur le même harnais (IC, Sharpe, α t, DSR, folds) ;
  si elle ne bat pas l'approche 1, c'est écrit ; si elle bat, on passe à 3.2.
- **Bloque ?** Non — mais si 3.1 ne montre rien, 3.2 (Transformer) n'est lancé que si raison
  claire (ex. : erreur d'apprentissage baisse mais pas le généralis ; ou on veut prouver « IA
  au centre »).

### Étape 3.2 — Transformer temporel + attention cross-actifs (2b) — conditionnel
- **But** : encodeur séquence 60–120 j par actif + attention cross-actifs par date ; shrinkage
  fort (dropout, weight decay, mixup, early stop), seeds multiples, éventuellement pre-training
  semi-supervisé (prédire le rang futur n'est pas seul ; ex. autoencoder temporel).
- **Critères** : même harnais ; comparison directe à 3.1 et 2.1 ; sinon verdict « pas d'apport
  démontré ».
- **Bloque ?** Non.

### Étape 3.3 — Choix de l'architecture finale (A1 tabulaire vs A2 panel)
- **But** : comparatif sur le harnais complet (IC, P&L net, α t, DSR, coûts, null, sensibilité,
  seeds) ; synthèse ; **une** architecture retenue ou une **combinaison** (stacking A1+A2).
- **Critères** : tableau comparatif sur mêmes folds ; le gagnant passe les critères pré-enregistrés
  (α t > 2, couvert roulant > 0.5, DSR ≥ 0.95, folds positifs, coûts ×2/×3, null) ; décision
  documentée `docs/V3_ARCHITECTURE_DECISION.md`.
- **Bloque ?** Oui pour la suite (validation + paper).

---

## Phase 4 — Validation finale et preuve d'argent

### Étape 4.1 — Validation du système retenu (comme W1d en SKULD)
- **But** : sensibilité (q, hl, seuils), null permutation, coûts ×2/×3, seeds, SPA/RC, folds.
- **Critères** : toutes les variantes pré-enregistrées comptées dans `docs/TRIALS_V3.md` ;
  hors null ; tient à ×2/×3 ; ≥ 2 seeds.
- **Bloque ?** Oui pour le paper.

### Étape 4.2 — Modèle de coûts exécutable (Exness) et capacité
- **But** : backtest « exécutable » avec **spread réel Exness + commission + financement overnight
  × jours**, entrée au close ou à l'open (selon ce qu'on peut vraiment exécuter au close de la
  barre), min lot, et estimation de **capacité** (capital max par instrument) ; comparaison aux
  spreads historiques Dukascopy.
- **Critères** : P&L net > 0 sur le harnais avec les coûts Exness ; ruine/capacité chiffrée ;
  sensibilité au slippage (+0.5/+1/+2 bps).
- **Bloque ?** Oui pour le paper.

### Étape 4.3 — Paper trading / démo Exness 1–3 mois
- **But** : bot/moteur qui suit le signal sur compte démo Exness (MT5) ; comparer réalisé vs
  simulé (slippage, fills, latence, financement réel).
- **Critères** : écart réalisé/simulé acceptable ; P&L net positif et stable ; rapport
  `docs/PAPER_TRADING_V3.md`.
- **Bloque ?** Non — c'est le but final de l'objectif « gagner de l'argent ».

---

## Phase 5 — Améliorations (versions supérieures, après le socle)

- Macro / sentiment (données externes : COT, VIX, taux…) ; volumes réels ; événements.
- Modèles multi-task, combinaison A1+A2, features de lead-lag inter-classes.
- Élargir l'univers (actions CFD, autres indices), autres horizons.
- Ces items sont **hors périmètre de la v3 socle** : on les liste pour mémoire, on n'y touche pas
  avant la phase 4.

---

## Tableau récapitulatif des critères de passage (à valider)

| gate | critère | étape |
|---|---|---|
| G_data | 31/31 panel, 0 doublon, dow ≤ 4, ≥ 95 % couverture | 0.1 |
| G_feat | 0 NaN, pas de fuite (test), labels h=20 ≥ 95 % | 0.2 |
| G_harness | harnais v3 tourne, 2 folds ≥ 2017, coûts réels Exness | 0.3 |
| G_base | baselines évaluées, battues | 1.1–1.2 |
| G_rank | IC > baseline, α t > 2, DSR ≥ 0.95, folds +, ×2/×3, null | 2.1 |
| G_spec | combinaison bat global seul et spécialisé seul | 2.2 |
| G_dir | AUC > 0.52, Brier skill > 0 | 2.3 |
| G_dist | CRPS < GARCH recal, pinball < ATR-14 | 2.4 |
| G_a2 | approche 2 bat approche 1 sur le harnais (sinon pas retenue) | 3.1–3.3 |
| G_validate | sensibilité, null, ×2/×3, seeds, SPA | 4.1 |
| G_exec | P&L net > 0 avec coûts Exness réels, capacité chiffrée | 4.2 |
| G_paper | réalisé ≈ simulé, net positif 1–3 mois | 4.3 |
