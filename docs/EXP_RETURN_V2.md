# Expérience rendement v2 — PIT-map (calibrable) et tête σ_GARCH à 7 niveaux (wt/exp-return)

État : branche `wt/exp-return` (depuis phase2). Code livré : `src/skuld/calib.py`
(`pit_map_calibrator`, `apply_pit_map`), `src/skuld/metrics.py` (`crps_from_quantiles`), branchement
roll-forward dans `scripts/eval_heads.py` (`reports/eval_calib_roll_1d.json`), expérience
`scripts/exp_return_v2.py` (`reports/exp_return_v2.json`). Seed 0, 5 folds, prédictions phase 1.

## 1. Calibration PIT-map déployable (approche 1 — succès)

Protocole : année Y calibrée sur l'année Y−1 OOS (variante `expanding` en second), 5 niveaux,
évaluation sur 2017-2026 (n ≈ 213k / 213k / 212k).

| h | méthode | CRPS_r brut → calibré | Δ CRPS | cov90 brut → calibré | PIT dev |
|---|---|---|---|---|---|
| 1 | Y−1 | 0.006429 → 0.006439 | +0.15 % | 0.8860 → **0.8986** | 0.048 → 0.059 |
| 1 | expanding | → 0.006435 | +0.09 % | 0.8860 → 0.8969 | 0.048 → 0.057 |
| 5 | Y−1 | 0.014545 → 0.014578 | +0.23 % | 0.8893 → **0.8986** | 0.053 → 0.060 |
| 5 | expanding | → 0.014560 | +0.11 % | 0.8893 → 0.9052 | 0.053 → 0.065 |
| 20 | Y−1 | 0.029585 → 0.029770 | +0.63 % | 0.8839 → **0.8907** | 0.047 → 0.054 |
| 20 | expanding | → 0.029655 | +0.24 % | 0.8839 → 0.8955 | 0.047 → 0.056 |

DM par date : le CRPS calibré est significativement un peu moins bon que le brut (p 0.0002 / 0.02 /
0.0008 en Y−1) — c'est le prix de la couverture. La PIT ne s'améliore pas (la carte n'agit que sur
5 nœuds marginaux). **Verdict : la couverture 90 % devient tenable pour +0.1–0.6 % de CRPS.**

## 2. Re-cible σ_GARCH + 7 niveaux [0.025, 0.05, 0.25, 0.5, 0.75, 0.95, 0.975] (approche 4 — échec)

GARCH(1,1)-t refit par (fold, instrument) sur le train du fold, sigma filtré sur train+test
(cache `out/garch_v2/garch_sigma1_1d.parquet`), cible `z_garch = r_h/(σ_garch·√h)`, mêmes features /
folds / hyperparamètres que la tête phase 1 ; n = 230 470 / 230 098 / 228 703 lignes communes.

| h | CRPS phase 1 | CRPS v2 | Δ | DM v2 vs phase 1 | cov90 p1 → v2 | cov50 p1 → v2 | PIT dev p1 → v2 |
|---|---|---|---|---|---|---|---|
| 1 | 0.006303 | 0.006329 | **+0.42 %** | stat +4.49, p 7e-6 | 0.887 → 0.895 | 0.492 → 0.511 | 0.048 → 0.060 |
| 5 | 0.014266 | 0.014269 | +0.02 % | +0.23, p 0.82 | 0.888 → 0.895 | 0.502 → 0.512 | 0.052 → 0.061 |
| 20 | 0.028875 | 0.028868 | −0.02 % | −0.81, p 0.42 | 0.885 → 0.904 | 0.492 → 0.511 | 0.049 → 0.067 |

— c.-à-d. **aucun gain de CRPS** (perte significative à h1, égalité ailleurs), couverture améliorée
mais cœur et PIT dégradés (cov50 0.51, PIT dev 0.06).

Référence GARCH réel recalibré à 90 % (mêmes lignes, facteur d'échelle global ~0.96) : CRPS
0.006104 / 0.013734 / 0.027767, cov90 0.891 / 0.892 / 0.894.
- phase 1 vs GARCH recal : h1 **bat** le GARCH (DM −2.92, p 0.0035), h5 égalité (p 0.97), h20
  **perd** (DM +1.89, p 0.059).
- v2 vs GARCH recal : perd à h5 (p 0.030) et h20 (p 0.007), égalité à h1 (p 0.056).
  → La tête phase 1 reste le meilleur modèle de rendement ; v2 ne l'améliore pas.

## 3. Verdict et limites

- **Calibration** : acquise (PIT-map, `calib.py` + `eval_heads.py`), coût CRPS +0.1–0.6 %.
- **CRPS** : pas de levier trouvé ; la tête ≈ GARCH(1,1)-t recalibré (avantage h1 0.5 %, égalité h5,
  retard h20). Le rapport `docs/research/return_vol.md` le prévoyait (cible σ_garch p ≈ 0.5) : essai
  fait, résultat négatif propre.
- Limites : un seul seed ; GARCH recalibré sur la même fenêtre d'évaluation (facteur global) ;
  pas de comparaison à un GARCH multi-pas (h5/h20) qui pourrait changer le verdict h20 ; PIT
  toujours non uniforme (structure conditionnelle non captée).
- Prochaine étape utile : intégrer le PIT-map au rapport de production (fait dans eval_heads) ;
  ne pas réinvestir dans σ_garch/7 niveaux ; si l'on veut battre le GARCH à h20, tester un GARCH
  multi-horizon (terme de retour à la moyenne) ou une tête de variance conditionnelle par horizon.

Commandes : `D:/SKULD/.venv/Scripts/python.exe scripts/exp_return_v2.py --eval-only`
(garch/train : `--horizons 1 5 20 --workers 3 --n-jobs 5`) ; `eval_heads.py --tf 1d --horizons 1 5 20` ;
`pytest tests -q` (127 tests).
