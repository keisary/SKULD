# SKULD v3 — Phase 1.1 : baselines naïves à battre (h=20, panier 31, folds v3)

Sortie : `reports/baselines_v3.json` ; script `scripts/baselines_v3.py`. Coûts :
`data/spreads_v3.csv` (proxy Dukascopy pré-2017). Rebalancement h=20, folds v3 (2017-2026),
303-308 périodes. `evalp.FOLD_BOUNDS` = bornes v3.

## Tableau (coûts ×1)

| baseline | Sharpe | t_hac | α t vs EW | turnover | DSR15 | folds (f1..f5) | ×2 | ×3 |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| **ew_long** (passif) | **0.494** | **2.62** | – | 0.00 | 0.715 | 0.19 / 0.61 / 0.52 / 1.32 / 1.23 | 0.494 | 0.494 |
| ew_voltarget (10 % vol) | 0.348 | 1.88 | – | 0.00 | 0.480 | 0.43 / −0.17 / 0.37 / 1.46 / 1.03 | – | – |
| mom_12_1 (12-1, long/short) | 0.124 | 0.70 | +0.35 | 0.74 | 0.121 | −0.94 / −0.54 / 0.54 / −0.76 / 0.12 | 0.102 | 0.080 |
| meanrev_5 (−ret_5) | 0.083 | 0.34 | +0.50 | 1.73 | 0.085 | 0.60 / 1.29 / −0.51 / 1.02 / 1.04 | 0.019 | −0.046 |
| trend_20_60 (SMA20/60) | −0.142 | −1.08 | −0.70 | 1.38 | 0.006 | −0.53 / 0.31 / −0.24 / −0.78 / 0.16 | −0.188 | −0.233 |
| lowvol (−rv_20) | −0.512 | −2.90 | −1.41 | 0.77 | 0.000 | −0.31 / −0.48 / −0.91 / −0.98 / −0.42 | −0.541 | −0.569 |

## Lecture

- **Le seul seuil qui gagne est le passif** : EW long 31 = Sharpe 0.49 (t 2.62, 3.4 %/an, vol
  7.4 %, maxDD −19.2 %), β au marché par construction → c'est le **benchmark** que toute stratégie
  long/short doit battre en **alpha** (α t vs EW), pas en Sharpe brut.
- **Les 4 baselines cross-sectionnelles naïves sont nulles ou négatives** : momentum 12-1 +0.12
  (t 0.70), mean-reversion 5j +0.08 (t 0.34), trend 20/60 −0.14, low-vol −0.51. Elles ne battent
  **ni** EW **ni** zéro. En particulier : momentum 12-1 négatif sur f1/f2/f4 ; lowvol est un
  perdant structurel sur ce panier (les actifs à forte vol ont porté les rendements).
- **Coûts** : tous les baselines au-delà de ×1 dégradent, mean-reversion passe négatif à ×3
  (−0.046) ; l'EW est insensible (turnover ~0).
- **Conclusion pour le seuil** : une approche IA (A1/A2) devra faire **α t > 2 vs EW** et un
  Sharpe net > 0.49 (EW) rapportera. Les baselines sont en place dans `reports/baselines_v3.json`.
