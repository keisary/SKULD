# Brief recherche — Rendement / volatilité : améliorer la distribution (SKULD phase 2)

## Ton rôle
Chercheur quant. Pas de code de production. Livrable unique : `D:/SKULD/docs/research/return_vol.md`
(≤ 160 lignes, en français). Scripts jetables dans `D:/SKULD/_scratch/research_ret/`.

## Contexte
Projet SKULD (`D:/SKULD`, branche `phase2`) : prévoir la distribution du rendement `r_h` à T+h depuis
OHLCV. Phase 1 : la tête de rendement (LightGBM Huber pour μ_z + 5 quantiles de z_h, z_h = r_h/(σ_t√h))
bat GARCH(1,1)-t en CRPS à h=1/5/20 (0.00630 vs 0.00681 ; 0.01427 vs 0.01525 ; 0.02888 vs 0.03063),
mais **la calibration est mauvaise** : couverture 90 % = 0.885–0.888 (au lieu de 0.90), PIT non
uniforme (KS p≈0), queues trop étroites ; le 50 % est proche du nominal. Diagnostic : `reports/calibration_diag_1d.md`,
module `src/skuld/calib.py` (scale_calibrator, conformal_interval). Résultats : `docs/RESULTS.md`.
Code : `src/skuld/{features,features_cs,labels,metrics,calib}.py`, `scripts/run_heads.py`,
`scripts/eval_heads.py`, `scripts/calib_diag.py`, `src/skuld/models/baselines.py`.
Données : `D:/SKULD/data/panel/1d/{code}.parquet` ; prédictions : `D:/SKULD/out/preds/1d/h{1,5,20}/f{1..5}_s0.parquet`
(colonnes `mu_z`, `qz_05..qz_95`, `qz_cs_*`, `scale`, labels `r_h`, `z_h`, `M_h`, `m_h`).

## Ce que tu dois faire
1. **Mesurer la faiblesse exactement** : décompose l'écart CRPS/pinball par horizon, par classe
   d'actif, par an, par niveau de volatilité ; regarde la queue gauche/droite séparément (asymétrie ?
   kurtosis ? biais de médiane ?) ; compare au GARCH-t (paramètres μ, ν ?) ; vérifie si les quantiles
   LightGBM sont monotones, si la médiane `qz_50` est meilleure que μ_z, si `scale = σ_t√h` est le bon
   dénominateur (σ_t = std 20 jours — biais de mesure ?).
2. **Littérature & méthodes** : scoring rules (CRPS, pinball, log-score, energy score), calibration
   d'intervalles (conformal, split conformal, CQR — conformalized quantile regression), recalibration
   (isotonic, scaling), distributions paramétriques (Student-t, skewed-t, GED), heavy-tail handling.
   Que se fait-il en prévision de volatilité (HAR, GARCH, Realized GARCH) et en distributional
   forecasting (quantile regression forests, NGBoost, Gaussian Process, décomposition μ/σ/ν) ?
3. **Proposer et classer 4–6 approches concrètes** pour améliorer la distribution (CRPS + calibration),
   chacune avec : hypothèse, spec d'implémentation (fichier(s), fonction(s), hyperparamètres), métrique,
   coût de calcul, probabilité de succès. Idées à examiner (liste ouverte) :
   - branchage de la calibration par horizon/classe via validation interne (`inner_val_split`) ;
   - CQR/split conformal sur les quantiles ;
   - tête paramétrique Student-t : prédire μ, σ (et ν) puis quantiles analytiques ;
   - ajouter des features GARCH/HAR (σ_garch, σ_rv, σ²_horizon) ;
   - pondération d'échantillon, cible winsorisée vs quantile objective ;
   - normalisation par une vol exogène (EWMA) ;
   - ensemble de quantiles (seed, folds) ;
   - log-score à la place du CRPS par quantiles (CRPS exact sur grille de quantiles = 2·pinball intégré) ;
   - comparaison à HAR + Student-t et à `scipy.stats.t` fit.
4. **Verdict** : qu'est-ce qui est réaliste d'atteindre (CRPS, couverture, PIT), et quelle est la
   prochaine expérience la plus rentable ?

## Contraintes
- Python : `D:/SKULD/.venv/Scripts/python.exe` ; **interdit** `python -c` et heredocs ; scripts `.py` only.
- Ne modifie rien hors `docs/research/return_vol.md` et `_scratch/research_ret/`.
- Chaque chiffre cité doit venir d'une commande exécutée (cite-la).
