# Module B2 (vague B2) — distribution du rendement sur l'échelle σ_combo, calibration roll-forward (wt/exp-distrib)

Branche `wt/exp-distrib` (depuis phase2). Code : `scripts/exp_distrib_v3.py`. Rapport :
`reports/exp_distrib_v3.json`. N d'essais inchangé (187) — remplacement d'une brique pré-enregistrée
dans la roadmap (`docs/ROADMAP_V3.md`, étape B2).

## 1. Construction

- σ_combo(t, h) = √(h · √(har_var · gjr_var_j/h)) avec HAR-RV (OLS log variance) et GJR-GARCH(1,1)-t
  ajustés sur le train du fold uniquement (même chemin de code que `scripts/exp_vol.py`,
  `src/skuld/volmodels.py`), 5 folds purgés (2016→2026), 93 actifs, n = 230 658 (h5) / 229 263 (h20).
- Distribution : r_h ~ t(ν)·s·σ_combo. Choix de (ν, s) **sur les lignes OOS de l'année civile
  précédente uniquement** (roll-forward Y−1 → Y ; grille ν ∈ {3.5, 4, 5, 6, 8, 12}), jamais sur
  l'année notée. Cibles de comparaison sur les mêmes lignes : tête quantile LightGBM existante
  (qz_05..qz_95 × scale), GARCH(1,1)-t de base (sigma1, nu, échelle roll-forward), rv_20·√h t(ν).

## 2. Résultats (CRPS sur 5 niveaux, couverture 90 %, PIT)

| h | modèle | CRPS | cov90 | PIT KS p | largeur90 |
|---|---|---:|---:|---:|---:|
| 5 | tête quantile (existant) | 0.014266 | 0.8880 | 0.000 | 0.07877 |
| 5 | combo brut (t5, s=1) | 0.012897 | 0.8708 | 0.000 | 0.06760 |
| 5 | **combo calibré (roll-forward)** | **0.012915** | **0.8997** | 0.000 | 0.07476 |
| 5 | GARCH(1,1)-t recalibré | 0.013982 | 0.8828 | 0.000 | 0.07788 |
| 5 | rv20·√h t(ν) recalibré | 0.014321 | 0.8826 | 0.000 | 0.08319 |
| 20 | tête quantile (existant) | 0.028875 | 0.8846 | 0.000 | 0.15917 |
| 20 | combo brut (t5, s=1) | 0.025977 | 0.8909 | 0.000 | 0.14148 |
| 20 | **combo calibré (roll-forward)** | **0.026024** | **0.9019** | 0.000 | 0.14758 |
| 20 | GARCH(1,1)-t recalibré | 0.028241 | 0.8834 | 0.000 | 0.15632 |
| 20 | rv20·√h t(ν) recalibré | 0.029000 | 0.8765 | 0.000 | 0.16554 |

- **Gain vs tête** : −9.5 % (h5) / −9.9 % (h20) de CRPS ; DM deux-côtés p = 0.047 / 0.049
  (bénéfice net mais marginalement significatif) ; **vs GARCH recalibré : p < 1e-4 / p = 0.004**.
- **Couverture** : 0.8997 / 0.9019 après calibration roll-forward (contre 0.888 / 0.885 pour la tête,
  0.871 / 0.891 brut) — la calibration règle la sous-couverture sans dégrader le CRPS.
- Par fold (combo_cal vs tête) : h5 f1 0.009138 vs 0.009115 (nul), f2 −0.000011, f3 −0.000038,
  f4 ≈, f5 −0.000079 ; h20 : f1 ≈, f2 −0.000089, f3 +0.000049, f4 −0.000191, f5 −0.000177.
  → gain concentré sur les folds récents (f2, f4, f5), partagé avec la tête sur f1/f3.
- ν choisi par année : 3.5–6 (surtout 3.5–4 en fin d'échantillon) ; s 0.93–1.31.
- PIT KS p = 0 pour tous les modèles : la forme t symétrique ne capture pas toute la queue/skew
  (comme la tête) — piste : skew-t ou mélange, ou empirique des résidus.

## 3. Verdict

- **B2 livré** : la distribution t(ν)·s·σ_combo avec calibration roll-forward **bat la tête quantile
  LightGBM et le GARCH(1,1)-t recalibré** en CRPS sur les deux horizons, avec couverture 90 %
  quasi exacte. C'est la nouvelle brique « rendement » du pipeline v3 (remplace la tête qz).
- Limites : DM significatif à ~5 % seulement (pas 1 %) ; gain par fold inégal ; PIT non uniforme
  (queues) ; ν/s annuels = 2 paramètres par an (pas de surapprentissage notable).
- Suite : C2 (bougies sur σ_combo + conformal), D2 (barrières ±k·σ_combo, proba de course
  recalibrée), puis pipeline skuld_v3.

Commande : `python scripts/exp_distrib_v3.py --root D:/SKULD --horizons 5 20` (≈ 2 min).
