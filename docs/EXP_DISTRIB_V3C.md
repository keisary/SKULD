# W2b — calibration conditionnelle au régime de volatilité (wt/w2b-condcal)

Branche `wt/w2b-condcal` (depuis phase2 `881fbf0`), non mergée. Code : `scripts/exp_distrib_v3c.py`.
Rapport : `reports/exp_distrib_v3c.json`. **N reste 196** (aucun nouvel essai de portefeuille).

## Dispositif

Même pipeline σ_combo, mêmes folds, mêmes lignes que B2 (n = 230 658 à h5 / 229 263 à h20 ;
métriques sur 215 231 / 213 941 lignes à tête finie). Pour chaque année Y, sur les lignes OOS de
Y−1 **uniquement** (roll-forward), trois calibrations conditionnelles au régime de vol, comparées à
`combo_cal` (B2 : t(ν)·s·σ_combo, ν et s globaux) recalculé ici — reproduction exacte de B2 :
CRPS 0.012915 / 0.026024, cov90 0.8997 / 0.9019.

- `cond_t3` : 3 terciles de `rv_20` par actif (seuils = quantiles 1/3, 2/3 de l'année de calib) ;
  par bucket b, (ν_b, s_b) minimisant le CRPS (grille ν de B2, `scale_calibrator` 0.5–2.0) ;
  Q = σ_combo·s_b·z(ν_b).
- `cond_t3_mkt` : idem sur `cs_mkt_vol_20`(t) = moyenne cross-section de `rv_20` à la date t
  (régime de marché, variable par date).
- `cond_log` : s_t = s_global·(rv20_t / médiane_calib)^θ, grille θ ∈ [−0.5, 0.5] pas 0.1 × ν B2,
  s_global par `scale_calibrator` ; θ = 0 redonne B2.
- Repli sur (ν, s) globaux B2 si bucket < 500 lignes de calib (jamais déclenché) ou état non fini.

## Résultats globaux (CRPS 5 niveaux, couv. 90 %, PIT KS p, masses PIT de queue)

| h | modèle | CRPS | cov90 | PIT KS p | PIT<.05 | PIT>.95 |
|---|---|---:|---:|---:|---:|---:|
| 5 | combo_cal (B2) | 0.012915 | 0.8997 | 8.5e-227 | 0.0494 | 0.0509 |
| 5 | cond_t3 | 0.012921 | 0.9012 | 6.2e-252 | 0.0489 | 0.0499 |
| 5 | cond_t3_mkt | 0.012923 | 0.8964 | 2.2e-217 | 0.0513 | 0.0523 |
| 5 | cond_log | 0.012920 | 0.9050 | 4.9e-284 | 0.0470 | 0.0480 |
| 20 | combo_cal (B2) | 0.026024 | 0.9019 | ~0 | 0.0446 | 0.0535 |
| 20 | cond_t3 | 0.026034 | 0.9019 | ~0 | 0.0446 | 0.0535 |
| 20 | cond_t3_mkt | 0.026089 | 0.9029 | ~0 | 0.0445 | 0.0526 |
| 20 | cond_log | 0.026052 | 0.8989 | ~0 | 0.0459 | 0.0552 |

DM (CRPS par ligne) contre `combo_cal` : cond_t3 +5.1e-6 (stat 5.74, p 9.3e-9) h5 / +1.0e-5
(3.00, 0.0027) h20 ; cond_t3_mkt +7.9e-6 (5.15, 2.6e-7) / +6.5e-5 (9.25, 2.3e-20) ;
cond_log +5.0e-6 (1.86, 0.063) / +2.9e-5 (2.80, 0.0051). → **toutes strictement pires** que B2.

## PIT par tercile de `rv_20` (KS p ≈ 0 dans tous les buckets, tous modèles)

| h | bucket | n | combo_cal CRPS / cov90 / PIT<.05 / >.95 | cond_t3 | cond_t3_mkt | cond_log |
|---|---|---:|---|---|---|---|
| 5 | b0 faible vol | 76 362 | .004669 / .9070 / .0450 / .0480 | .004673 / .9153 / .0414 / .0433 | .004680 / .9069 / .0450 / .0481 | .004689 / .9192 / .0394 / .0414 |
| 5 | b2 forte vol | 74 987 | .027548 / .8972 / .0515 / .0513 | .027551 / .8903 / .0546 / .0551 | .027545 / .8901 / .0555 / .0544 | .027533 / .8955 / .0523 / .0521 |
| 20 | b0 faible vol | 75 836 | .009663 / .9081 / .0411 / .0508 | .009679 / .9110 / .0395 / .0494 | .009718 / .9143 / .0387 / .0469 | .009703 / .9032 / .0429 / .0539 |
| 20 | b2 forte vol | 74 393 | .055692 / .8890 / .0527 / .0583 | .055684 / .8867 / .0535 / .0599 | .055753 / .8857 / .0537 / .0606 | .055731 / .8865 / .0537 / .0598 |

Terciles de vol de marché (mkt) : mêmes conclusions — b2 (forte vol) : combo_cal PIT<.05 0.0534 h5 /
0.0528 h20 contre 0.0395 / 0.0300 en b0 ; cond_t3_mkt y dégrade la queue (0.0611 / 0.0570) et la
couverture (cov90 0.8786 / 0.8825).

- Le défaut prédit par W2a est présent (queues sous-couvertes en forte vol : PIT<.05 ≈ 0.053 vs
  0.030–0.045 en faible vol, PIT>.95 ≈ 0.051–0.058 vs 0.046–0.051) mais **la calibration
  conditionnelle ne le corrige pas** : le (ν_b, s_b) retenu par CRPS pour le tercile haut est une
  scale **plus petite** que la globale (s_b < s_global : 7/10 ans h5, 6/10 h20 pour rv ; 10/10 et
  8/10 pour mkt) et un ν plus grand (rv : 8/10 ans dans les deux horizons) → le CRPS préfère
  *moins* de dispersion en forte vol, l'inverse de l'hypothèse.
- `cond_log` : θ retenu ∈ {−0.1, 0, +0.1} (0 dans 6/10 ans aux deux horizons), jamais |θ| > 0.1.
- Q strictement croissant en niveau pour les 4 modèles (`monotone.*.strictly_increasing_in_level =
  true`) ; par fold, aucun fold ne voit un modèle conditionnel gagner de façon stable (|Δ| ≤ 1e-4).
- Interprétation : σ_combo (HAR × GJR) porte déjà la dépendance au régime de vol ; le résidu de
  queue en forte vol n'est pas un effet de **scale** (θ ≈ 0) mais de **forme** (les deux queues),
  comme W2a l'avait montré. Piste restante : ν dynamique par queue / mélange, ou PIT non uniforme
  assumé. Limites : terciles poolés (mélange actifs), grille θ grossière, 500 lignes mini/bucket.

## Verdict

- **Négatif** : aucune des trois calibrations conditionnelles n'améliore CRPS, couverture ou PIT ;
  toutes sont strictement pires que `combo_cal` (DM significatif ; seule cond_log h5 est à p=0.063).
  B2 — t(ν)·s·σ_combo, ν et s globaux annuels roll-forward — reste la distribution retenue.

Commande : `python scripts/exp_distrib_v3c.py --root D:/SKULD --horizons 5 20` (≈ 8,5 min).
