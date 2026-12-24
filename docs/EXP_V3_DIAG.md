# SKULD v3 — vague « diagnostic » : pourquoi A1/A2 échouent ? (D0 → D3)

Worktree `wt/v3-diag` (issu de main), sur le panel v3 (31 instruments, h=20, folds 2017-2026).
Scripts : `scripts/v3diag_common.py`, `scripts/exp_v3_diag_{d0,d1,d2,d3}.py`.
Rapports : `reports/exp_v3_diag_{d0,d1,d2,d3}.json`. **N compté : 23 → 45** (§ Essais comptés).

## D0 — calibration / sous-apprentissage (fait)

**Question** : l'échec du lambdarank (SR −0.25, `best_iteration` 2–34 arbres) vient-il d'un
arrêt précoce trop agressif / d'une mauvaise calibration (lr, n_estimators) ?

**Protocole** : 18 configs = 2 objectifs (lambdarank, mse) × lr {0.02, 0.05, 0.1} ×
n_estimators {100, 300, 600} ; 600 arbres ajustés une fois par (objectif, lr, fold), prédictions
à 100/300/600 ; **aucun early stopping** ; config retenue sélectionnée sur **IC de validation
interne** (pas le test) ; évaluation même harnais (folds v3, q=0.15 invvol, scale=rv_20·√20,
spreads_v3, null 100 tirages).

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

## D1 — features cross-asset (fait)

**Construit** (sans modifier `features_v3.py`) : 49 nouvelles features → 103 numériques :
drivers globaux (USA500, USATECH, XAU, WTI, Brent, USTBOND, BUND, UKGILT : r1/r5), lead-lag
(r1 et r5 décalés t−1 et t−5 des drivers), spreads (log XAU/XAG, log WTI/Brent), corrélations
roulantes 60 j au S&P et à l'or, proxy DXY, (close−SMA20)/ATR14. Tête = config retenue D0
(mse lr0.02 n100). `reports/exp_v3_diag_d1.json`.

| essai | SR | t_hac | α t | β | IC (t) | DSR | folds | null p |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| diag/d1/cross_asset_full (103 features) | **0.533** | 1.64 | **1.91** | −0.067 | 0.0531 (1.88) | 0.289 | −0.07/0.65/−0.47/1.17/1.47 | 0.040 |
| (réf.) D0 retenu, 54 features | 0.194 | 0.65 | 0.17 | +0.125 | 0.0444 (1.46) | 0.054 | 0.96/0.32/−1.22/0.83/0.11 | 0.218 |

- **Les features cross-asset améliorent nettement** : SR 0.194 → 0.533, α t 0.17 → 1.91, IC
  0.0444 → 0.0531, DSR 0.054 → 0.289, null p 0.040.
- Importance (gain) : `code` 0.105, `rv_60` 0.049, **`x_corr60_gold` 0.049**, `cs_rv_60` 0.042,
  `month` 0.041, **`x_goldsilver_log` 0.041**, `corr_60_cls` 0.041, `vol_of_vol_20_60` 0.039,
  `vol_regime` 0.038, `beta_60` 0.035, **`x_corr60_sp500` 0.032**, **`x_wtibrent_log` 0.032**.
  → les features de ta recherche (spreads, corrélations à l'or/S&P) entrent dans le top 12.

## D2 — labels alternatifs (fait)

Tête identique (mse lr0.02 n100) ; deux labels : (a) rendement ajusté du risque à 5 j
(r_h5 / (rv_20·√5), rang CS par date) ; (b) triple-barrière `tb_h20` en classification 3 classes,
score attendu = P(+1) − P(−1). `reports/exp_v3_diag_d2.json`.

| essai | SR | t_hac | α t | β | IC (t) | DSR | folds | null p |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| **diag/d2/riskadj5_cs_rank** | **0.710** | 2.41 | 1.57 | +0.231 | **0.0677 (2.31)** | 0.511 | 0.73/1.20/−0.42/1.69/0.18 | 0.010 |
| diag/d2/tb_h20_ev | −0.271 | −0.96 | −0.30 | −0.210 | −0.0376 (−1.44) | 0.001 | 0.10/0.18/−0.86/0.22/−0.74 | 0.663 |
| (réf.) label rang z_h20 (D0 retenu) | 0.194 | 0.65 | 0.17 | +0.125 | 0.0444 (1.46) | 0.054 | 0.96/0.32/−1.22/0.83/0.11 | 0.218 |

- **Le label « rendement ajusté du risque à 5 j » est le meilleur du diagnostic** : SR 0.710
  (t 2.41), IC 0.0677 (t 2.31), null p 0.010, folds 4/5 positifs. α t 1.57 reste < 2, DSR 0.511.
- Le triple-barrière en classification échoue (SR −0.27) — le score espéré P(+1)−P(−1) n'est pas
  un bon signal de rang ; piste à abandonner ou reformuler (durée/direction, régression sur le
  temps de sortie).

## D3 — ablation drivers obligataires (fait)

| essai | SR | t_hac | α t | IC (t) | DSR | folds | null p |
|---|---:|---:|---:|---:|---:|---|---:|
| diag/d3/cross_asset_no_bonds (91 features) | 0.377 | 1.03 | 1.32 | 0.0482 (1.67) | 0.137 | −0.07/0.62/−1.10/1.81/0.59 | 0.079 |
| (réf.) D1 avec obligations (103 features) | 0.533 | 1.64 | 1.91 | 0.0531 (1.88) | 0.289 | −0.07/0.65/−0.47/1.17/1.47 | 0.040 |

→ Les drivers obligataires (BUND 2016-05+, UKGILT 2017-12+, USTBOND 2018-12+ ; NaN avant
début gérés par LightGBM) **apportent** : SR 0.377 → 0.533, α t 1.32 → 1.91, DSR 0.137 → 0.289.
VIX (`VOL.IDX-USD`, 2022-10+ seulement) exclu par défaut. Idée notée (non testée) : panel
long historique FX+indices 2003-2016.

## Verdict global du diagnostic

| cause | réponse | preuve |
|---|---|---|
| (4) calibration | **partielle** | D0 : −0.25 → 0.619 (meilleur), mais max α t 1.97 / DSR 0.392 ; le meilleur val ne transfère pas |
| (2) features | **oui, matérielle** | D1 : SR 0.194 → 0.533, α t 0.17 → 1.91 ; spreads/corrélations or & S&P dans le top 12 du gain ; obligations +0.16 de SR (D3) |
| (3) labels | **oui, le plus fort** | D2 : label risque-ajusté 5 j → SR 0.710 (t 2.41), IC 0.0677 (t 2.31), DSR 0.511, null p 0.010 ; triple-barrière négatif |
| (1) données | **non testé sérieusement** | 31 actifs, 2017+ ; VIX indisponible avant 2022-10 ; panel long 2003-2016 non construit |

**Réponse à ta question** : l'échec de A1 n'était **pas** l'objectif lambdarank en soi — c'était
surtout (a) un sous-apprentissage (early stopping), (b) l'absence des features cross-asset de ta
recherche, (c) un label (rang z_h20) inférieur au rendement ajusté du risque 5 j. Avec les trois
corrigés (D0+D1+D2 séparément), on monte de −0.25 à **0.710** de SR (t 2.41, null p 0.010), mais
le gate n'est toujours pas franchi (α t 1.97 max en D0, DSR 0.511 en D2 < 0.95). **La
combinaison D1+D2 (features cross-asset + label risque-ajusté) n'a pas encore été testée** —
c'est le prochain essai naturel.

## Essais comptés

- D0 : 18 configs évaluées → N 23 → 41
- D1 : 1 (`diag/d1/cross_asset_full`) → N 42
- D2 : 2 (`riskadj5_cs_rank`, `tb_h20_ev`) → N 44
- D3 : 1 (`cross_asset_no_bonds`) → N **45**
