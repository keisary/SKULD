# W5a — construction de portefeuille : hystérésis, vol-targeting, score/σ (wt/w5-portfolio)

Branche `wt/w5-portfolio` (depuis phase2 `20cd525`), mergée. Code : `scripts/exp_portfolio_w5.py`.
Rapport : `reports/exp_portfolio_w5.json`. **N=195** (192 + 3 essais pré-enregistrés h5 :
V1 hystérésis, V2 vol-target, V3 score/σ — `docs/TRIALS.md`).

## Dispositif

P1 seed 0 (score `mu_z_cs` composite rang h5+h20, EMA_5, `proj_beta_cls` q=0.15, univers 59,
coûts ×1) répliqué exactement (Sharpe **1.676169** = référence 1.676, écart 0). Trois variantes
sur les mêmes poids/dates/coûts :

- **V1 — hystérésis** : on garde un nom dans la jambe tant que son rang reste dans la bande élargie
  `q_hold = 0.20` ; sortie seulement hors de cette bande ; mêmes jambes inv-vol + projection
  `{1, β, classe}`.
- **V2 — vol-targeting** : échelle par date = `min(1.5, 2.0 % / vol réalisée nette de P1 sur 60
  périodes passées)` appliquée aux poids P1 (turnover/coûts recalculés).
- **V3 — score/σ_combo** : `0.5·(rang(cs5/σ5) + rang(cs20/σ20))` par date, EMA_5, même q=0.15
  (σ_combo = HAR×GJR du module A, par fold).

## Résultats (Δ vs P1)

| h | variante | Sharpe | Δ | t_hac | α t | couvert | DSR@195 | turnover | folds + |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | P1 (réf.) | 1.676 | – | 4.73 | 4.64 | 1.692 | 0.999 | 0.50 | 5/5 |
| 5 | **V1 hystérésis** | **1.711** | **+0.035** | 4.81 | 4.77 | 1.775 | 0.999 | **0.42** | 5/5 |
| 5 | V2 vol-target | 1.673 | −0.003 | 4.78 | 4.69 | 1.688 | 0.999 | 0.52 | 5/5 |
| 5 | V3 score/σ | 1.575 | −0.101 | 4.72 | 4.52 | 1.656 | 0.996 | 0.48 | 5/5 |
| 20 | P1 (réf.) | 1.374 | – | 6.48 | 5.92 | 1.771 | 0.980 | 0.93 | 5/5 |
| 20 | **V1 hystérésis** | **1.521** | **+0.147** | 6.52 | 5.82 | 1.875 | 0.996 | **0.82** | 5/5 |
| 20 | V2 vol-target | 1.330 | −0.044 | 7.03 | 6.17 | 1.758 | 0.971 | 0.82 | 5/5 |
| 20 | V3 score/σ | **1.725** | **+0.351** | 6.01 | 4.89 | 1.807 | 0.999 | 0.89 | 5/5 |

## Verdict

- **V1 hystérésis** : seul gain cohérent — Sharpe +0.035 (h5) / +0.147 (h20), t et couvert en
  hausse, **turnover −16 %** (0.42 vs 0.50 ; 0.82 vs 0.93), folds 5/5, DSR 0.999 / 0.996.
  Modeste mais robuste (deux horizons, même signe). **Candidat retenu** pour le P1 v3 (paramètre
  q_hold=0.20 fixé a priori).
- **V2 vol-targeting** : neutre à h5, négatif à h20 → rejeté.
- **V3 score/σ_combo** : négatif au critère compté h5 (−0.10), fort à h20 (+0.35) → incohérent
  entre horizons, **rejeté** (pas de sélection sur h20 après coup).
- Limite : un seul seed, coûts ×1 (pas de re-test ×2/×3 de V1 à faire — prochaine étape).

Commande : `python scripts/exp_portfolio_w5.py --root D:/SKULD` (≈ 1 min + cache σ_combo).
