# W2a — forme de la distribution du rendement : skew-t et quantiles empiriques des z (wt/w2-dist)

Branche `wt/w2-dist` (depuis phase2 `7c71b29`), mergée. Code : `scripts/exp_distrib_v3b.py`.
Rapport : `reports/exp_distrib_v3b.json`. **N=191** (aucun essai de portefeuille ajouté).

## Dispositif

Même pipeline σ_combo que B2 (`exp_distrib_v3._forecast_fold`), mêmes folds, mêmes lignes
(n = 215 231 à h5 / 213 941 à h20). Trois formes concurrentes de la t(ν) symétrique de B2, toutes
en **roll-forward** (paramètres estimés sur l'année civile Y−1, appliqués à Y) :

- `emp_z_pool` : quantiles empiriques des z = r_h/σ_combo (année Y−1, tous actifs), niveaux
  [0.05, 0.25, 0.5, 0.75, 0.95] → Q = σ_combo × q_emp ;
- `emp_z_cls` : idem **par classe** (`cls`), repli sur le poolé si < 500 obs ;
- `skew_t` : t asymétrique de Fernandez–Steel (grille ν, ξ ; s par `scale_calibrator`), choisi par
  CRPS sur l'année de calib.

## Résultats (CRPS 5 niveaux, couv. 90 %, PIT KS p)

| h | modèle | CRPS | cov90 | PIT KS p |
|---|---|---:|---:|---:|
| 5 | tête qz×scale | 0.014266 | 0.8880 | ~0 |
| 5 | **combo_cal (t symétrique, B2)** | **0.012915** | **0.8997** | ~0 |
| 5 | emp_z_pool | 0.012929 | 0.8970 | ~0 |
| 5 | emp_z_cls | 0.012979 | 0.8942 | ~0 |
| 5 | skew_t | 0.012933 | 0.8968 | ~0 |
| 20 | tête qz×scale | 0.028875 | 0.8846 | 0 |
| 20 | **combo_cal (B2)** | **0.026024** | **0.9019** | 0 |
| 20 | emp_z_pool | 0.026068 | 0.8951 | ~0 |
| 20 | emp_z_cls | 0.026410 | 0.8866 | ~0 |
| 20 | skew_t | 0.026097 | 0.8958 | ~0 |

DM contre `combo_cal` : emp_z_pool +1.35e-5 (p 4.6e-4, h5) / +4.4e-5 (p 0.14, h20) ;
emp_z_cls +6.4e-5 (p 3e-12) / +3.9e-4 (p 3e-9) ; skew_t +1.7e-5 (p 4.4e-3) / +7.3e-5 (p 0.05).
→ Toutes **strictement pires ou égales** à la t symétrique recalibrée. Les paramètres skew_t
retenus ont ξ ≈ 1 (pas d'asymétrie détectée de façon stable d'une année à l'autre).

## Verdict

- **Négatif** : aucune des trois formes n'améliore B2 ; la t(ν) symétrique à échelle σ_combo reste la
  distribution retenue.
- Le **PIT reste non uniforme** pour tous les modèles (KS p ≈ 0) : le défaut n'est pas la forme
  marginale mais la **dépendance queue-volatilité** (les queues sont plus lourdes dans les
  régimes à forte vol — la loi conditionnelle à σ_combo reste sous-dispersée dans ces périodes).
  Piste future : modéliser ν ou la scale comme fonction de l'état de vol (ν dynamique), pas une
  forme globale.
- Limites : les quantiles empiriques poolés par année ne sont pas conditionnés par h au-delà de σ ;
  grille skew_t grossière.

Commande : `python scripts/exp_distrib_v3b.py --root D:/SKULD --horizons 5 20` (≈ 7 min).
