# SKULD — Phase 2 : audit de l'évaluation et progression

Décision de Jovanny (2026-12-20, après phase 1) : les résultats de phase 1 ne sont **pas concluants**.
Objectif phase 2 : (1) auditer ce qui a été construit, surtout la manière de tester/évaluer
(métriques, indicateurs, splits, coûts), (2) investiguer les points faibles — direction binaire,
rendement, bougies — et choisir les approches qui peuvent les corriger, (3) expérimenter en parallèle
sous git propre (branches, worktrees, commits atomiques).

## 1. Défaut d'évaluation découvert immédiatement (à corriger avant tout chiffre)

`scripts/final_strategy.py` (et les scripts d'éco de la phase 1) sélectionnent les dates de rebalance
par `dates[::5]` sur le **calendrier civil fusionné** (24 % de dates = week-end, crypto seulement).
Mesure (`_scratch/audit_overlap.py`) : l'écart en barres entre deux dates de rebalance est de 5
seulement dans 11–14 % des cas pour FX/indices ; 55 % < 5, 32 % > 5 (max 15) → les `r_h5` se
**chevauchent ou se trouent** ; le Sharpe 1.12 de la phase 1 n'est pas fiable.

Correction à construire (worktree `wt/eval-fix`) :
- calendrier de référence = **jours ouvrés (lun–ven)** communs, rebalance toutes les `h` dates de ce
  calendrier ;
- rendement de période = log(C_{next rebalance}/C_{rebalance}) calculé sur les **clôtures réelles**
  (panneau), par instrument, avec dernière clôture ≤ date si jour férié → périodes disjointes ;
- portefeuille en **rendements simples** pondérés (pas somme de log-rendements) ;
- coûts = demi-spread par mouvement, stress tests ×1/×2/×3 ;
- inférence : bootstrap par blocs, HAC, DSR avec comptage d'essais, null par permutation ;
- tests unitaires (disjonction des périodes par instrument, conservation du turnover, P&L exact sur
  un exemple jouet).

## 2. Autres points d'audit (wave A)

| # | point | statut |
|---|---|---|
| E1 | grille de rebalance / chevauchement des périodes | **BUG confirmé** → wt/eval-fix |
| E2 | rendements simples vs somme de log-rendements | à corriger (même worktree) |
| E3 | filtre de spread `≤ 15 bps` mesuré sur 2023-2026 (inclut la période de test) | look-ahead léger → recalculer le filtre sur données pré-test seulement |
| E4 | DSR / multiplicité (≈ 40-60 variantes), pas de FDR/SPA/PBO | audit → protocole |
| E5 | IC quotidiens chevauchants (h>1) : t HAC h−1 utilisé, à vérifier | audit |
| E6 | stat de direction : log-loss/accuracy vs base sans skill-score/AUC/calibration fine | audit |
| E7 | labels de direction : `r_h>0` contient la dérive ; pas de seuil de coût | redesign labels |
| E8 | CRPS calculé par pseudo-échantillons de quantiles (approximation) | comparer au pinball seul |
| E9 | évaluation des bougies : M et m séparés, pas d'enveloppe OHLC composée, pas de score conjoint | chantier bougies |
| E10 | pas de slippage ; spread mesuré sur clôtures 1d | stress tests |
| E11 | pas de calibration dans le run de production | chantier rendement |
| E12 | les 1h ne sont pas entraînées (panneau prêt) | chantier phase 2 |

## 3. Organisation git

- `main` = phase 1 gelée (commit `3ec3156`).
- `phase2` = branche d'intégration (docs, synthèses, merges).
- Un **worktree par agent d'implémentation** : `D:/SKULD_wt/<nom>` sur branche `wt/<nom>` ; l'agent
  commit dans son worktree (commits atomiques), l'orchestrateur relit, teste et merge dans `phase2`.
- Un sous-agent de recherche n'écrit QUE son fichier `docs/research/<sujet>.md` (pas de commit).
- Données et prédictions restent dans `D:/SKULD/data` et `D:/SKULD/out` (gitignored) ; les worktrees
  y accèdent par chemin absolu (les scripts acceptent `SKULD_SHARED_ROOT=D:/SKULD`).

## 4. Vague A (lancée)

- `wt/eval-fix` — harnais d'évaluation corrigé + tests (`src/skuld/evalp.py`, `scripts/eval_clean.py`).
  **Mergé dans phase2** (e63cfdf). Chiffres corrigés (seed 0) : Sharpe 0.907 (vs 1.124), ensemble 0.933.
  E3 corrigé (filtre spread pré-2016, `scripts/build_spread_table_pretest.py` → 0.820, 069d6fd).
  Stress coûts ×2 : 0.848 (f2a0a17). DSR30 0.73–0.81.
- recherche `eval_audit` — audit indépendant de la méthodologie d'évaluation (`docs/research/eval_audit.md`).
- recherche `direction` — pourquoi la direction échoue, quoi essayer (`docs/research/direction.md`).
- recherche `return_vol` — distribution du rendement : améliorer CRPS/calibration (`docs/research/return_vol.md`).
- recherche `candles` — bougies T+H : enveloppe OHLC, score conjoint (`docs/research/candles.md`).

### État au 2026-12-21 (reprise de session)
- Les 4 recherches avaient des résultats bruts dans `_scratch/research_*` (scripts + sorties) mais
  aucun livrable écrit : relancées en parallèle pour terminer `docs/research/*.md`.
- Worktrees vague B créés sur `phase2` : `D:/SKULD_wt/exp-direction`, `exp-return`, `exp-candles`,
  `exp-econ` (branches `wt/exp-*`), avec jonction `data` → `D:/SKULD/data` et `out/base` copié
  (les prédictions d'expérience restent locales au worktree ; les prédictions phase 1 restent dans
  `D:/SKULD/out/preds`, lues par chemin absolu).

## 5. Vague B (après rapports, à décider)

- expériences d'implémentation en worktrees (`wt/exp-direction`, `wt/exp-return`, `wt/exp-candles`),
  chacune avec tests + résultat mesuré sur le harnais corrigé.
