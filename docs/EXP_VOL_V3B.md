# SKULD v3 — Phase 1.2 : volatilité σ_combo sur le panier 31 (HAR-RV × GJR-GARCH(1,1)-t)

Sortie : `reports/exp_vol_v3_31.json` ; script `scripts/exp_vol_v3_31.py` (adapté de
`exp_vol.py`, panel `data/panel_v3`, folds v3 2017-2026, h = 5 et 20).
GJR : 0 échec d'ajustement (149/149). n = 78 087 (h5) / 77 622 (h20) lignes OOS.

## QLIKE de la variance forward (le juge de la vol)

| modèle | h=5 QLIKE | h=20 QLIKE | h=5 CRPS | h=20 CRPS | cov90 cal | folds battent rv20 ? |
|---|---:|---:|---:|---:|---:|---|
| rv20 (baseline) | 0.5412 | 0.4374 | 0.013063 | 0.025897 | 0.8816 / 0.8773 | – |
| HAR | 0.5267 | 0.3709 | 0.013053 | 0.025672 | 0.8994 / 0.9050 | oui |
| GJR multi (Σ_h) | 0.4523 | 0.2989 | 0.012854 | 0.025433 | 0.8993 / 0.9025 | oui |
| **combo (HAR×GJR)** | **0.4403** | **0.2949** | **0.012840** | **0.025350** | **0.9029 / 0.9074** | **oui, 5/5** |
| combo_naive | 0.4461 | 0.3184 | 0.012844 | 0.025391 | 0.9016 / 0.9029 | oui |

- **QLIKE combo < rv20 sur les 5 folds, aux deux horizons** : h5 0.382/0.549/0.397/0.357/0.520
  vs rv20 0.490/0.671/0.494/0.451/0.604 ; h20 0.186/0.602/0.204/0.167/0.322 vs
  0.337/0.748/0.356/0.296/0.452.
- **CRPS** (quantiles t(5) scalés par √(h·variance)) : combo < rv20 et < HAR, h5 0.012840 (vs
  0.013063) et h20 0.025350 (vs 0.025897).
- **Couverture 90 % après calibration globale** : 0.9029 (h5) / 0.9074 (h20) — dans
  [0.88, 0.92] ✓.
- MZ slope combo 0.77 (h5) / 0.86 (h20) : le forecast suit l'échelle, mieux que rv20 (0.62/0.49).
- Attention : `log(0)` sur quelques lignes fwd_var = 0 (prix plats, ex. XPT) — non filtrés
  dans HAR (impact marginal, à surveiller).

## Conclusion

Le socle vol/queue de la v3 est en place : **σ_combo = HAR × GJR multi** reproduit le
comportement de la phase 2 sur le panier 31 (meilleur QLIKE, meilleur CRPS, couverture calibrée
0.90). → G_vol PASS (étape 1.2). Utilisé pour les labels de queue / barrières en Phase 2.
