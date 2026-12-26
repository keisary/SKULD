# SKULD v3 — NUIT 2 (session GPU dédiée) — journal — 2026-12-25 / 26

Rappel : aucun hold-out scellé sur v3 (2017-2026 déjà lu). Budget : 6 expériences max — **A, B, C, D, E faites**.
Registre : N = **63** (A1–A4 : 4 ; B : 1 ; C : 1 ; D50/D70/D30 : 3 ; E : 1). DSR recalculé à N=63 partout.

## Tableau récapitulatif (5 seeds chacun, SR net sans swap, `night_eval.py`)

| id | config | SR net | t_hac | α t | β | IC (t) | IC reb | DSR@63 | folds | turn | swap S1 / S2 | FX / Indices / Métaux |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---|
| **D70** | hybride 70 % Transformer A1 + 30 % specialists_pooled (exploratoire) | **1,184** | 4,27 | **3,18** | 0,215 | 0,0794 (3,92) | 0,0890 | **0,927** | 0,40/1,42/1,34/1,32/1,59 | 1,23 | 0,941 / **0,814** | 0,046 / 0,705 / 0,007 |
| T seul (= A1, échantillon apparié) | Transformer base 54, lr 2e-3, arrêt MSE | 0,933 | 3,64 | 2,60 | −0,008 | 0,0598 (3,25) | 0,0698 | 0,734 | 0,66/0,80/0,90/1,49/2,08 | 1,39 | 0,734 / 0,628 | −0,001 / 0,523 / 0,171 |
| **A1** | Transformer base 54 (éval complète) | 0,915 | 3,58 | 2,57 | −0,007 | 0,0599 (3,25) | 0,0699 | 0,714 | 0,57/0,78/0,89/1,49/2,08 | 1,39 | 0,716 / 0,610 | −0,010 / 0,522 / 0,169 |
| **D50** | hybride 50/50 (poids fixe, zéro tuning) | 0,807 | 4,56 | 2,33 | 0,477 | 0,0848 (3,95) | 0,0886 | 0,569 | 0,32/0,46/1,35/1,30/1,38 | 1,17 | 0,586 / 0,474 | 0,041 / 0,672 / −0,108 |
| A3 | base 54, lr 3e-4, arrêt MSE | 0,769 | 3,37 | 2,53 | −0,002 | 0,0552 (3,05) | 0,0545 | 0,530 | 1,34/0,15/0,33/1,93/1,55 | 1,40 | 0,581 / 0,480 | 0,060 / 0,550 / −0,013 |
| B | features d1exog (47+49+17), lr 2e-3, arrêt MSE | 0,768 | 3,34 | 1,90 | 0,288 | 0,0646 (3,74) | 0,0592 | 0,531 | 0,85/1,01/0,29/2,28/−0,15 | 1,36 | 0,540 / 0,421 | 0,150 / 0,511 / −0,149 |
| S seul (specialists_pooled) | LightGBM par classe (historique 0,760) | 0,755 | 5,87 | 1,66 | 0,447 | 0,0772 (3,55) | 0,0789 | 0,511 | 0,61/0,35/0,88/1,44/1,54 | 1,22 | 0,543 / 0,439 | 0,046 / 0,663 / −0,074 |
| A2 | base 54, lr 2e-3, arrêt val IC min5 | 0,664 | 2,79 | 1,77 | 0,087 | 0,0588 (3,08) | 0,0626 | 0,402 | 0,92/0,53/0,17/1,26/0,76 | 1,36 | 0,453 / 0,341 | −0,018 / 0,354 / 0,123 |
| A4 | base 54, lr 3e-4, arrêt val IC min5 | 0,650 | 3,13 | 1,78 | 0,286 | 0,0774 (4,22) | 0,0739 | 0,380 | 0,50/0,82/−0,09/1,62/0,99 | 1,42 | 0,424 / 0,300 | 0,055 / 0,462 / −0,115 |
| D30 | hybride 30/70 (exploratoire) | 0,624 | 3,83 | 0,94 | 0,475 | 0,0831 (3,81) | 0,0881 | 0,379 | 0,71/0,01/1,24/1,35/1,23 | 1,19 | 0,424 / 0,324 | 0,075 / 0,675 / −0,216 |
| C | base 54, loss IC | 0,444 | 2,02 | −0,71 | 0,631 | 0,0859 (3,87) | 0,0784 | 0,196 | −0,41/0,67/0,68/0,71/0,80 | 1,08 | 0,292 / 0,201 | −0,022 / 0,343 / 0,035 |
| E | base 54 + FiLM régime (VIX, pente 10-2, cs_mkt_vol_20) | 0,174 | 0,79 | −1,75 | 0,393 | 0,0559 (2,69) | 0,0628 | 0,037 | −0,05/0,08/−0,08/0,14/1,05 | 1,30 | −0,038 / −0,152 | −0,152 / 0,151 / 0,121 |

Seeds : A1 0,825/0,690/0,376/0,250/0,290 ; A2 0,352/0,376/−0,011/0,533/0,377 ; A3 0,230/0,287/0,103/0,165/0,309 ;
A4 0,240/0,655/0,568/0,520/0,398 ; B 0,289/0,417/0,835/0,080/0,467 ; C 0,250/0,305/0,632/0,640/0,571 ;
E −0,105/0,266/0,253/0,706/0,286.

## Verdicts
- **A** : arrêt MSE > arrêt val IC aux deux lr ; lr 2e-3 > 3e-4 ; correctif `min_epochs` OK (plus de verrouillage époque 1).
- **B** : IC un peu mieux (0,0646 vs 0,0599) mais portefeuille < A1 (SR 0,768 ; β 0,288 ; fold 5 négatif).
- **C** : meilleur IC (0,0859) mais α t −0,71, β 0,631 → IC = facteur marché.
- **D** : corrélation prédictions Transformer ↔ specialists **0,299** (faible). Le poids fixe 50/50 ne bat pas A1
  (0,807) ; **D70 (70/30, exploratoire)** = SR **1,184**, α t 3,18, DSR@63 **0,927**, swap S2 **0,814**, 5/5 folds.
  D70 est choisi parmi 3 poids pré-déclarés → compté 3 essais ; reste sous le gate DSR 0,95.
- **E (FiLM)** : échec net — SR 0,174, α t −1,75, S2 négatif, seuls 2 folds positifs ; le conditionnement
  régime dégrade le modèle à cette échelle d'entraînement.

## Infra
GPU non bridé par Windows (powercfg AC 100 %, aucun throttle ; charge lourde 1545–1590 MHz) ; modèle trop petit
→ P8/300 MHz au repos → **5 processus (1/seed) en parallèle** = 63–98 % util, 1875–1905 MHz (run 5 seeds ≈ 10–30 min).
`--skip-train` pour reprendre les folds existants. Régénération D : rank 391 s + specialists 523 s.

## Reste
Loss utilité nette coût-aware (C2, non codée) ; protocole de gel prospectif (cf. brief).
