# v3_diag — STATUS (vague diagnostic SKULD v3)

- **En cours** : D0 (calibration / sous-apprentissage).
- **Fait** : lecture du brief et des docs (EXP_V3_APPROACH1, EXP_V3_RANK, EXP_V3_PANEL_TF_TORCH,
  TRIALS_V3, PHASE0, METHODOLOGIE), inspection du panel (tb_h20, r_h5, rv_20 présents) et du
  store de barres (drivers : USA500, USATECH, XAU-USD, LIGHT, BRENT, USTBOND 2018-12+,
  BUND 2016-05+, UKGILT 2017-12+, VOL.IDX 2022-10+).
- **Prochain** : écrire `scripts/v3diag_common.py` + `scripts/exp_v3_diag_d0.py`, lancer D0
  (18 configs : 2 objectifs × 3 n_estimators × 3 lr, 600 arbres max prédits à 100/300/600,
  courbe val IC vs n_estimators à lr 0.05), évaluer sur le harnais, commit.
- **Reprise** : `cd D:/SKULD_wt/v3-diag && D:/SKULD/.venv/Scripts/python.exe scripts/exp_v3_diag_d0.py`
  (les prédictions par fold sont persistées dans `out/preds_v3_diag_d0/h20/` ; `--skip-train`
  réutilise les prédictions).
- **Comptage** : N de départ = 23 ; D0 = 18 essais (chaque config évaluée) → N = 41.
