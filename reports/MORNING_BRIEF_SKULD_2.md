# MORNING BRIEF — SKULD v3 — NUIT 2 (25–26/12/2026) — Exp A→E faites

**Aucun hold-out scellé (rappel).** N = **63** (A1–A4, B, C, D50/D70/D30, E). DSR recalculé à N=63.

| id | config | SR net | swap S1 / S2 | α t | β | IC (t) | IC reb | DSR@63 | folds + |
|---|---|---:|---|---:|---:|---:|---:|---:|---|
| réf. | nuit 1 : MSE lr 2e-3, arrêt MSE, 3 seeds | 1,015 | 0,767 / 0,633 | 3,39 | 0,261 | 0,0699 (4,12) | 0,0829 | 0,847@50 | 5/5 |
| **D70** | hybride 70 % Transformer A1 + 30 % specialists (exploratoire) | **1,184** | 0,941 / **0,814** | **3,18** | 0,215 | 0,0794 (3,92) | 0,0890 | **0,927** | 5/5 |
| **A1** | base 54, lr 2e-3, arrêt MSE (= T seul dans D : 0,933) | 0,915 | 0,716 / 0,610 | 2,57 | −0,007 | 0,0599 (3,25) | 0,0699 | 0,714 | 5/5 |
| D50 | hybride 50/50 (poids fixe) | 0,807 | 0,586 / 0,474 | 2,33 | 0,477 | 0,0848 (3,95) | 0,0886 | 0,569 | 5/5 |
| A3 | base 54, lr 3e-4, arrêt MSE | 0,769 | 0,581 / 0,480 | 2,53 | −0,002 | 0,0552 (3,05) | 0,0545 | 0,530 | 5/5 |
| B | d1exog (47+49+17) | 0,768 | 0,540 / 0,421 | 1,90 | 0,288 | 0,0646 (3,74) | 0,0592 | 0,531 | 4/5 |
| S seul | specialists_pooled (LightGBM par classe) | 0,755 | 0,543 / 0,439 | 1,66 | 0,447 | 0,0772 (3,55) | 0,0789 | 0,511 | 5/5 |
| A2 | base 54, lr 2e-3, arrêt val IC min5 | 0,664 | 0,453 / 0,341 | 1,77 | 0,087 | 0,0588 (3,08) | 0,0626 | 0,402 | 5/5 |
| A4 | base 54, lr 3e-4, arrêt val IC min5 | 0,650 | 0,424 / 0,300 | 1,78 | 0,286 | 0,0774 (4,22) | 0,0739 | 0,380 | 4/5 |
| D30 | hybride 30/70 (exploratoire) | 0,624 | 0,424 / 0,324 | 0,94 | 0,475 | 0,0831 (3,81) | 0,0881 | 0,379 | 5/5 |
| C | base 54, loss IC | 0,444 | 0,292 / 0,201 | −0,71 | 0,631 | 0,0859 (3,87) | 0,0784 | 0,196 | 4/5 |
| E | base 54 + FiLM régime | 0,174 | −0,038 / −0,152 | −1,75 | 0,393 | 0,0559 (2,69) | 0,0628 | 0,037 | 2/5 |

**Meilleur = D70 (hybride 70/30, exploratoire)** : SR 1,184, α t 3,18, DSR@63 0,927 (< 0,95), survit à S2 (0,814),
5/5 folds positifs. Le 50/50 fixe ne bat pas A1 (0,807). Corrélation des prédictions Transformer ↔ specialists 0,299.
**Ce qui échoue** : arrêt val IC (A2/A4), features D1+exog (B), loss IC (C : IC max mais β 0,631), FiLM (E : net négatif).

## Gel prospectif (2017-2026 consommé)
1. T0 = 1er jour de bourse après la reprise ; figer le modèle D70 (poids 0,7/0,3, rangs percentiles par date,
   q 0,15, invvol, h 20) — ou A1 si l'on refuse un poids exploratoire.
2. Paper trading Exness (démo), poids exacts, journal des spreads et swaps réels (D70 : S1 0,941, S2 0,814).
3. Critères à 6/12 mois : net > 0, Sharpe couvert roulant > 0,5, DSR au N courant (63 + futurs), écart réalisé/simulé.
4. Toute variante testée avant T0 compte dans N ; après T0 plus aucune modification.
