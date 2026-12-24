# SKULD v3 — vague « diagnostic » : pourquoi A1/A2 échouent ? (D0 → D2)

Worktree `wt/v3-diag` (issu de main), sur le panel v3 (31 instruments, h=20, folds 2017-2026).
Scripts : `scripts/v3diag_common.py`, `scripts/exp_v3_diag_{d0,d1,d2,d3}.py`.
Rapports : `reports/exp_v3_diag_{d0,d1,d2}.json`.

## D0 — calibration / sous-apprentissage (fait)

**Question** : l'échec du lambdarank (SR −0.25, `best_iteration` 2–34 arbres) vient-il d'un
arrêt précoce trop agressif / d'une mauvaise calibration (lr, n_estimators) ?

**Protocole** : 18 configs = 2 objectifs (lambdarank, mse) × lr {0.02, 0.05, 0.1} ×
n_estimators {100, 300, 600} ; 600 arbres ajustés une fois par (objectif, lr, fold), prédictions
à 100/300/600 ; **aucun early stopping** ; sélection de la config retenue sur **IC de validation
interne** (pas le test) ; évaluation même harnais (folds v3, q=0.15 invvol, scale=rv_20·√20,
spreads_v3, null 100 tirages).

**Résultats** (test, 128 périodes) :

| config | val IC | SR | t_hac | α t | IC (t) | DSR@41 | folds |
|---|---:|---:|---:|---:|---:|---:|---|
| **lambdarank lr0.05 n600** (meilleur test) | 0.0339 | **0.619** | 1.87 | 1.97 | 0.0266 (0.91) | 0.392 | 0.87/1.01/−1.08/1.59/0.50 |
| mse lr0.05 n100 | 0.0457 | 0.413 | 1.24 | 0.97 | 0.0301 (0.89) | 0.167 | 1.97/0.76/−1.60/1.43/−0.12 |
| lambdarank lr0.1 n600 | 0.0424 | 0.377 | 1.17 | 1.33 | 0.0070 (0.29) | 0.136 | 0.80/0.73/−1.42/1.51/−0.06 |
| **mse lr0.02 n100 (retenu par val IC)** | **0.0533** | 0.194 | 0.65 | 0.17 | 0.0444 (1.46) | 0.054 | 0.96/0.32/−1.22/0.83/0.11 |
| (rappel) lambdarank arrivé à 2–34 arbres | 0.027–0.033 | −0.250 | −0.65 | −0.07 | −0.012 | 0.008 | – |

- Courbe d'apprentissage (lr 0.05, val IC moyen) : lambdarank 0.016 (10 arbres) → 0.034 (600) ;
  MSE 0.0396 (10) → 0.050 plateau (200–600). → à 100–600 arbres le modèle n'est plus « une
  souche » ; le val IC monte mais reste ~0.03–0.05.
- **Le choix par validation ne transfère pas** : la config au meilleur val IC (mse lr0.02 n100)
  donne SR 0.194 sur le test, alors que le meilleur test (lambdarank lr0.05 n600) n'est que 8e en
  validation → signal instable entre folds (f3 négatif dans tous les cas).

**Verdict D0** : la calibration **explique une partie** de l'échec (SR −0.25 → 0.62 en supprimant
l'early stopping ndcg@10 et en baissant le lr), mais **ne suffit pas** : aucun des 18 réglages
n'atteint α t > 2 ni DSR ≥ 0.95 (max α t 1.97, DSR 0.392), et le meilleur test ≠ meilleur val.
→ La cause n'est pas (seulement) la calibration : passer à D1 (features) et D2 (labels).

**Essais comptés D0** : 18 → N 23 → **41**.

## D1 — features cross-asset (en cours)

## D2 — labels alternatifs (à venir)

## D3 — drivers obligataires (optionnel)
