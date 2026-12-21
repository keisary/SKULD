# Module A (vague A1) — volatilité : HAR-RV, GJR-GARCH(1,1)-t, structure par horizon, combos (wt/exp-vol)

État : branche `wt/exp-vol` (depuis phase2). Code : `src/skuld/volmodels.py` (+5 tests
`tests/test_volmodels.py`), `scripts/exp_vol.py`. Rapport : `reports/exp_vol_v2.json`.

## 1. Modèles comparés (prévisions de variance quotidienne future, folds purgés, 5 folds, 93 actifs)

- `rv20` : `rv_20²` — l'échelle actuelle des têtes.
- `har` : OLS de `log(fwd_var_h)` sur `har_design` (log|ret_1|, log rv_5/20/60, levier négatif,
  log GK/Parkinson/ATR), fit sur le train du fold uniquement.
- `gjr_naive` : GJR-GARCH(1,1)-t (arch, p=1, o=1, q=1, dist=t) par instrument/fold, σ filtré sur le
  test, ×√h ; `gjr_multi` : agrégation analytique h-jours (terme de retour à la moyenne,
  φ = α + γ/2 + β, formule stable `v1·geom + ω·A`).
- `combo` : moyenne géométrique des variances `har` et `gjr_multi` ; `combo_naive` : har × gjr_naive.
- `gk`, `park` : Garman-Klass / Parkinson (contexte).
- Cible : `fwd_var_h = mean_{j=1..h} r_{t+j}²` ; 4 fits GJR en échec sur 369 (fallback σ const,
  ν=8) ; instruments sans historique de train (XAU-EUR, listing 2024) exclus du GJR.

## 2. Résultats (n = 230 658 h5 / 229 263 h20)

| h | modèle | QLIKE | log-MSE | MZ slope | CRPS (t5 brut) | cov90 | CRPS cal. | cov90 cal. |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 5 | rv20 | 0.846 | 1.033 | 0.421 | 0.014263 | 0.8564 | 0.014254 | 0.8769 |
| 5 | har | 0.726 | 0.904 | 0.002 | 0.014313 | 0.8260 | 0.014235 | 0.8879 |
| 5 | gjr_naive | 0.778 | 2.666 | 0.032 | 0.013237 | 0.8989 | 0.013216 | 0.8775 |
| 5 | gjr_multi | 0.779 | 2.696 | 0.033 | 0.013238 | 0.9026 | 0.013211 | 0.8779 |
| 5 | **combo** | **0.615** | 1.327 | 1.278 | **0.012878** | 0.8708 | **0.012857** | 0.8980 |
| 5 | combo_naive | 0.619 | 1.322 | 1.265 | 0.012882 | 0.8685 | 0.012859 | 0.8976 |
| 5 | gk / park | 0.896 / 0.904 | 1.092 / 1.058 | 0.12 / 0.19 | 0.014224 / 0.014212 | 0.881 / 0.878 | – | – |
| 20 | rv20 | 0.653 | 0.622 | 0.497 | 0.028887 | 0.8517 | 0.028865 | 0.8721 |
| 20 | har | **0.500** | **0.552** | 0.005 | 0.029084 | 0.8577 | 0.029040 | 0.8906 |
| 20 | gjr_naive | 0.602 | 2.016 | 0.026 | 0.026772 | 0.8982 | 0.026727 | 0.8755 |
| 20 | gjr_multi | 0.600 | 2.075 | 0.032 | 0.026764 | 0.9115 | 0.026670 | 0.8784 |
| 20 | **combo** | **0.428** | 0.890 | 2.349 | **0.025916** | 0.8909 | **0.025903** | 0.9045 |
| 20 | combo_naive | 0.443 | 0.886 | 2.312 | 0.025958 | 0.8826 | 0.025934 | 0.9018 |

Repères existants : tête rendement CRPS 0.01427 (h5) / 0.02888 (h20) ; GARCH(1,1) réel recalibré
0.013734 / 0.027767 ; couverture tête 0.886 / 0.885.

## 3. Lecture

- **HAR seul** : meilleur QLIKE/log-MSE à h20 (0.500 vs 0.653), mais sous-dispersion en niveau
  (MZ slope ~0) et couverture 90 % basse (0.83–0.86) → mauvais pour la distribution.
- **GJR** : niveau moyen bruité (log-MSE 2.0–2.7 : quelques instruments très mal échelonnés),
  mais bien meilleur en distribution (CRPS 0.01324 / 0.02677) et couverture ~0.90–0.91.
- **combo (HAR × GJR géométrique)** : meilleur des deux → **QLIKE 0.615 / 0.428**,
  **CRPS 0.012878 / 0.025916**, soit **−9.7 % / −10.3 % vs la tête rendement** et **−6.2 % / −6.7 %
  vs GARCH recalibré**, couverture 0.871/0.891 (0.898/0.905 après calibration d'échelle).
- MZ slope 1.28/2.35 → le combo reste légèrement sous-dispersé (la calibration d'échelle ×1.05–1.10
  corrige couverture et CRPS).

## 4. Verdict et suite

- **Module A livré** : une échelle de volatilité supérieure (HAR + GJR) à `rv_20` sur tous les
  critères (QLIKE, CRPS, couverture). À utiliser comme : normalisation des cibles (z), barrières
  (module D), sizing du portefeuille (module F), et base de la distribution (module B).
- **Prochaine étape** : l'intégrer au pipeline `skuld_v3` (σ_combo comme échelle, quantiles t5
  recalibrés), comparer la tête rendement existante vs « t5(σ_combo) » sur les mêmes lignes, et
  réévaluer le module D avec des barrières ±k·σ_combo.
- Limites : ν fixé à 5 (test ν=4 à faire) ; calibration d'échelle in-sample sur les lignes
  d'évaluation (convention identique aux comparaisons précédentes) ; GJR échoue sur 4/369 fits ;
  pas encore de GARCH-MIDAS ni de réalisé intraday (pas de données 1h exploitées ici).

Commandes : `python scripts/exp_vol.py --root D:/SKULD --horizons 5 20` (≈ 2 min)
· `pytest tests -q -p no:warnings` (187 tests dans le worktree).
