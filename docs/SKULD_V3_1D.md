# SKULD v3 — rapport unifié du pipeline 1d (A→B→C→D→E→F), gates PASS/FAIL

Script : `scripts/skuld_v3.py` — `--root D:/SKULD --horizons 5 20 --out reports/skuld_v3_1d.json`
(≈ 4,5 min). Sortie réelle : `reports/skuld_v3_1d.json`. N d'essais : **191** (pipeline = aucun
nouvel essai). Branche `wt/w6-pipeline` (depuis `7c71b29`), mergée.

## Carte du système

| module | brique | sortie | doc |
|---|---|---|---|
| A | volatilité : HAR-RV × GJR-GARCH(1,1)-t → **σ_combo** (h-jours, train-only) | σ_combo(t, code, h) | `EXP_VOL_V2.md` |
| B | distribution : r_h ~ t(ν)·s·σ_combo, (ν, s) roll-forward annuelle | 5 quantiles r_h | `EXP_DISTRIB_V3.md` |
| C | enveloppe : quantiles empiriques roll-forward des ratios M/σ, A/σ | 5 quantiles M + A | `EXP_ENVELOPE_V3.md` |
| D | barrières ±k·σ_combo : labels (side, τ, payoffs) + P(course) Platt roll-forward | P(haut premier), τ | `EXP_BARRIER2_V3.md` |
| E | score cross-sectionnel : mu_z_cs (h5+h20) → rang par date + EMA_5 → poids `proj_beta_cls` q=0.15, univers 59 | P1/P3 | `EXP_PORTFOLIO_V2.md`, `EXP_CS_SEED1.md` |
| F | portefeuille net de coûts (spread pré-2016), stress ×2/×3, HAC, DSR@N, SPA, null permutation | P&L, gates | `EXP_SPA.md` |

## Gates (h5 / h20, P1 seed 0, N=191, 571 périodes h5)

| gate | critère | h5 | h20 | PASS |
|---|---|---|---|---:|
| G1 distribution | CRPS < GARCH recal ; cov90 ∈ [0.88, 0.92] | CRPS **0.012915** < 0.013982 ; cov **0.8997** | CRPS **0.026024** < 0.028241 ; cov **0.9019** | **oui** |
| G2 enveloppe | pinball M < ATR-14 ; joint 90/90 ∈ [0.78, 0.84] | pinM **0.003761** < 0.004200 ; joint **0.8211** | pinM **0.007951** < 0.008866 ; joint **0.8140** | **oui** |
| G3 barrières | Brier skill (Platt roll-forward) > 0 | **+0.0015** | **−0.0150** | **non** |
| G4 portefeuille | α t_hac > 2 ET Sharpe couvert roulant > 0.5 ET DSR@N ≥ 0.95 ET folds 5/5 > 0 | SR **1.676** ; α t **4.64** ; couvert **1.69** ; DSR **0.9987** ; folds 0.62/0.27/2.46/2.20/2.42 | SR 1.374 ; α t 5.92 ; couvert 1.77 | **oui** |
| G5 coûts ×2 | α t > 2 ET couvert > 0.5 (P1 h5) | SR **1.401** ; α t **3.88** ; couvert **1.416** ; DSR 0.980 | – | **oui** |
| G6 coûts ×3 | idem coûts ×3 | SR **1.125** ; α t **3.13** ; couvert **1.140** ; DSR 0.858 | – | **oui** |

Références citées sans relance : null permutation vague C → max **−0.45** (100 tirages, h5) ;
SPA/RC (h5) : vs 0 p≤0.001 ; vs EW long-only p=0.93 (excès moyen négatif −1.9 bp/période, la
dominance est risque-ajustée) — `reports/exp_spa.json`.

## Écarts de réplication (documentés)

- C enveloppe : pinball M 0.003761 (h5) / 0.007951 (h20) ici contre 0.003700 / 0.007780 dans
  `exp_envelope_v3` — n = 198 869 vs 215 231 : le pipeline restreint aux lignes où tête + base sont
  présentes ; l'écart (+1.6 % / +2.2 %) est un effet du sous-ensemble, pas un changement de modèle.
- B distribution : réplication exacte (0.012915 / 0.026024, cov 0.8997 / 0.9019).
- D barrières : n valides 180 041 / 179 066, décidées 0.609 / 0.560, τ moyen 2.93 / 10.76.
- E portefeuille : réplication exacte (SR 1.6762, t 4.7265, α t 4.6365, couvert 1.6917, DSR 0.9987).

## Ce qui reste ouvert

1. **G3 (barrières)** échoue à h20 — la proba de course reste au plafond directionnel (AUC ~0.53).
   Piste : reformuler en P(toucher) × P(côté|touché) (voir `EXP_BARRIER_V2.md`).
2. **PIT** non uniforme (KS p ≈ 0) sur B : dépendance queue-volatilité, pas la forme marginale.
3. **Rendement net modeste** (~3 %/an, Sharpe 1.4–1.7) — leviers d'amélioration continue : objectif
   ranking pour le score CS (W1b), couche portefeuille/coûts (W5), 1h (W7).

Commande : `python scripts/skuld_v3.py --root D:/SKULD --horizons 5 20 --out reports/skuld_v3_1d.json`.
