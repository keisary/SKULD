# SKULD — clôture de la phase 2 (22/12/2026)

Branche `phase2`, pipeline final `scripts/skuld_v3.py` (`--head rank` par défaut), N=203 essais
comptés (`docs/TRIALS.md`), 197 tests verts. Ce document est le point d'entrée « close » :
ce qui est adopté, ce qui est rejeté, ce qui reste ouvert, où tout est stocké.

## 1. Système adopté (pipeline A→F, 1d, 93 actifs, OHLCV seul)

| module | brique | chiffres (h5 / h20) | gate |
|---|---|---|---:|
| A | volatilité **σ_combo** = HAR-RV × GJR-GARCH(1,1)-t (train-only) | QLIKE 0.615 / 0.428 vs rv20 0.846 / 0.653 | – |
| B | distribution `r_h ~ t(ν)·s·σ_combo` roll-forward | CRPS 0.012915 / 0.026024 (GARCH recal 0.013982 / 0.028241) ; cov90 0.8997 / 0.9019 ; PIT KS p≈0 ⚠ | **G1 PASS** |
| C | enveloppe M/σ, A/σ (quantiles empiriques roll-forward) | pinball M 0.003761 / 0.007951 vs ATR-14 0.004200 / 0.008866 ; joint 90/90 0.8211 / 0.8140 | **G2 PASS** |
| D | barrières ±k·σ_combo : labels, τ, P(course) Platt | Brier skill +0.0015 / −0.0150 | **G3 FAIL (h20)** |
| E | score CS **lambdarank** (quantiles K=5/date, ndcg@10, rang composite h5+h20, EMA_5) → poids `proj_beta_cls` q=0.15, univers 59 | **P1_rank SR 2.288** (t 6.44, α t 6.26, couvert 2.291, DSR@203 1.000, turnover 0.31, folds 5/5) ; h20 1.658 | **G4 PASS** |
| F | coûts ×2 / ×3, HAC, SPA, null, sensibilité | ×2 **2.078**, ×3 **1.868** ; null max −0.279 (0/100) ; sensibilité 2.286–2.515 (une 1.997) ; SPA vs 0 p=0.0005 | **G5, G6 PASS** |

Robustesse P1_rank : seed 1 2.038 ; ensemble {0,1} 2.220 ; h20 seed 1 1.746. SPA vs EW long-only :
non rejeté (dominance **risque-ajustée** seulement : SR 2.29 vs EW 0.93, excès moyen négatif).

## 2. Décisions closes (rejetées ou non retenues)

- direction binaire absolue : AUC ~0.53 → abandonnée ; cible = rang cross-sectionnel.
- conformal pour l'enveloppe C2 : dégrade les métriques → rejeté.
- V2 vol-targeting, V3 score/σ, V1 hystérésis sur le score rank : aucun gain → rejetés.
- sortie barrière comme sortie de portefeuille : SR inférieur au close-à-close → rejeté.
- skew-t / quantiles empiriques des z (W2a), calibration conditionnelle au régime de vol (W2b :
  terciles rv / vol marché / scale continue log) : strictement pire que B2 → rejetés.
- ridge linéaire (W1a) : IC 0.0005 vs GBM 0.0397 → la non-linéarité est justifiée.
- cible σ_GARCH 7 niveaux, V1 division par β, méta-labeling, TSMOM/SMA200 : culs-de-sac connus.

## 3. Ce qui reste ouvert (backlog, non fait)

1. **1h** : panel construit (5,33 M lignes) mais aucune tête entraînée/évaluée.
2. **PIT** non uniforme sur B (dépendance queue-volatilité) — 4 tentatives négatives.
3. **G3 barrières** h20 : P(course) sans skill (AUC 0.50-0.52).
4. **Capacité / impact / slippage réel** : P&L = close + demi-spread (stress ×2/×3 seulement).
5. **SPA vs EW** non rejeté ; dominance risque-ajustée uniquement.
6. **Preuve en réel** : aucun paper trading, aucun broker — le système n'est pas « prêt à
   brancher » (voir la revue du 22/12).

## 4. Carte des fichiers

- Rapport unifié : `docs/SKULD_V3_1D.md` + `reports/skuld_v3_1d.json` (générateur : `scripts/skuld_v3.py`).
- État final résumé : bloc FINAL en tête de `docs/RESULTS.md`.
- Plan/vagues : `docs/PHASE2_PLAN.md` (§1–§20) ; feuille de route : `docs/ROADMAP_V3.md`.
- Registre des essais : `docs/TRIALS.md` (N=203).
- Docs d'expériences : `docs/EXP_*.md` (A, B, B2, B3, C, D, D2, E, W5, W1b/c/d, SPA, econ, return,
  candles, direction, vol…).
- Code : `src/skuld/{evalp,eval_candles,calib,metrics,barriers,volmodels,multiple_testing}.py`,
  `scripts/{skuld_v3,exp_rank_cs,exp_rank_consol,exp_rank_validate,exp_distrib_v3,exp_envelope_v3,
  exp_barrier2,exp_vol,exp_portfolio_w5,exp_spa,…}.py`.
- KB : `C:/Users/user/hermes-kb/projects/skuld.md`, index : `hermes-kb/INDEX.md`.

## 5. Commandes de reproduction

```bash
cd D:/SKULD
D:/SKULD/.venv/Scripts/python.exe scripts/skuld_v3.py --root D:/SKULD --horizons 5 20 --out reports/skuld_v3_1d.json
D:/SKULD/.venv/Scripts/python.exe -m pytest tests -q -p no:warnings
```

(`skuld_v3.py` entraîne `out/preds_rank_s0` si absent, ~90 s ; l'ancien score CS se reproduit avec
`--head cs`.)
