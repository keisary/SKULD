# MORNING BRIEF — SKULD v3 — NUIT 2 (25–26/12/2026)

**Aucun hold-out scellé (rappel).** 3 blocs d'expériences faits (A, B, C — 5 seeds chacun) ;
D et E non lancées. N = **59**. GPU : non bridé par Windows ; il faut 5 processus en parallèle
pour sortir du P8 (300 MHz) → 1875 MHz.

| id | config | SR net | swap S1 / S2 | α t | β | IC (t) | IC reb | DSR@59 | folds + |
|---|---|---:|---|---:|---:|---:|---:|---:|---|
| réf. | nuit 1 : MSE lr 2e-3 arrêt MSE, 3 seeds | 1,015 | 0,767 / 0,633 | 3,39 | 0,261 | 0,0699 (4,12) | 0,0829 | 0,847@50 | 5/5 |
| **A1** | base 54, lr 2e-3, arrêt MSE | **0,915** | 0,716 / 0,610 | **2,57** | −0,007 | 0,0599 (3,25) | 0,0699 | **0,723** | 5/5 |
| A3 | base 54, lr 3e-4, arrêt MSE | 0,769 | 0,581 / 0,480 | 2,53 | −0,002 | 0,0552 (3,05) | 0,0545 | 0,539 | 5/5 |
| A2 | base 54, lr 2e-3, arrêt val IC min5 | 0,664 | 0,453 / 0,341 | 1,77 | 0,087 | 0,0588 (3,08) | 0,0626 | 0,411 | 5/5 |
| A4 | base 54, lr 3e-4, arrêt val IC min5 | 0,650 | 0,424 / 0,300 | 1,78 | 0,286 | 0,0774 (4,22) | 0,0739 | 0,389 | 4/5 |
| **B** | d1exog (47+49+17), lr 2e-3, arrêt MSE | 0,768 | 0,540 / 0,421 | 1,90 | 0,288 | 0,0646 (3,74) | 0,0592 | 0,541 | 4/5 |
| **C** | base 54, loss IC, lr 2e-3, arrêt MSE | 0,444 | 0,292 / 0,201 | −0,71 | 0,631 | **0,0859** (3,87) | 0,0784 | 0,202 | 4/5 (f1 −0,41) |
| D | hybride Transformer + specialists_pooled | non lancée | – | – | – | – | – | – | – |
| E | FiLM / MoE / hiérarchique | non lancée | – | – | – | – | – | – | – |

**Classement** : A1 (0,915) > A3 (0,769) ≈ B (0,768) > A2 (0,664) > A4 (0,650) > C (0,444).
**Meilleur = baseline 54 features, lr 2e-3, arrêt MSE (A1)** — DSR@59 0,723 < 0,95 (gate non franchi),
survit au swap S2 (0,610). Par classe (A1) : indices +0,522, métaux +0,169, FX −0,010.
Ni l'arrêt val IC, ni les features D1+exog, ni la loss IC ne battent A1 ; la loss IC maximise l'IC
(0,0859) mais β 0,631 / α t −0,71 → l'IC est un facteur marché.

## Protocole court de gel prospectif / paper trading (2017-2026 consommé)
1. T0 = 1er jour de bourse suivant la reprise ; figer A1 (Transformer MSE, q 0,15, invvol, h 20).
2. Paper trading Exness (démo), poids exacts, journal des spreads et **swaps réels**
   (S1 0,716 → S2 0,610 ; au-delà ~4 %/an → ~0,48).
3. Critères pré-enregistrés à 6/12 mois : net > 0, Sharpe couvert roulant > 0,5, écart réalisé/simulé
   documenté, DSR recalculé au N courant (59 + futurs essais).
4. Toute variante testée avant T0 compte dans N ; après T0, aucune modification.

## Reste à faire
D (hybride, needs exp_v3_rank + exp_v3_specialists preds), E (FiLM/MoE), C2 (loss utilité nette coût-aware).
