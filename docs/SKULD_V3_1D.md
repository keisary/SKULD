# SKULD v3 — rapport unifié du pipeline 1d (A→B→C→D→E→F), gates PASS/FAIL

**Tête finale adoptée : lambdarank (P1_rank)** — N=203 (`docs/TRIALS.md`). Sortie réelle :
`reports/skuld_v3_1d.json`.

Script : `scripts/skuld_v3.py` — `--root D:/SKULD --horizons 5 20 --out reports/skuld_v3_1d.json`
(≈ 2 min si `out/preds_rank_s0` existe, + ~90 s pour l'entraîner sinon). Par défaut `--head rank` ;
`--head cs` reproduit la table historique (score mu_z_cs, SR 1.676, N=191).

## Carte du système

| module | brique | sortie | doc |
|---|---|---|---|
| A | volatilité : HAR-RV × GJR-GARCH(1,1)-t → **σ_combo** (h-jours, train-only) | σ_combo(t, code, h) | `EXP_VOL_V2.md` |
| B | distribution : r_h ~ t(ν)·s·σ_combo, (ν, s) roll-forward annuelle | 5 quantiles r_h | `EXP_DISTRIB_V3.md` |
| C | enveloppe : quantiles empiriques roll-forward des ratios M/σ, A/σ | 5 quantiles M + A | `EXP_ENVELOPE_V3.md` |
| D | barrières ±k·σ_combo : labels (side, τ, payoffs) + P(course) Platt roll-forward | P(haut premier), τ | `EXP_BARRIER2_V3.md` |
| E | score cross-sectionnel **lambdarank** : quantiles K=5 de z_h_cs par date, LGBMRanker (group=dates, ndcg@10), rang du composite h5+h20 par date → EMA_5 → poids `proj_beta_cls` q=0.15, univers 59 | P1_rank | `EXP_RANK_CS.md`, `EXP_RANK_CONSOL.md`, `EXP_RANK_VALIDATE.md` |
| F | portefeuille net de coûts (spread pré-2016), stress ×2/×3, HAC, DSR@N, SPA, null permutation | P&L, gates | `EXP_RANK_CONSOL.md`, `EXP_SPA.md` |

## Gates (h5 / h20, P1_rank seed 0, N=203, 571 périodes h5)

| gate | critère | h5 | h20 | PASS |
|---|---|---|---|---:|
| G1 distribution | CRPS < GARCH recal ; cov90 ∈ [0.88, 0.92] | CRPS **0.012915** < 0.013982 ; cov **0.8997** | CRPS **0.026024** < 0.028241 ; cov **0.9019** | **oui** |
| G2 enveloppe | pinball M < ATR-14 ; joint 90/90 ∈ [0.78, 0.84] | pinM **0.003761** < 0.004200 ; joint **0.8211** | pinM **0.007951** < 0.008866 ; joint **0.8140** | **oui** |
| G3 barrières | Brier skill (Platt roll-forward) > 0 | **+0.0015** | **−0.0150** | **non** |
| G4 portefeuille | α t_hac > 2 ET Sharpe couvert roulant > 0.5 ET DSR@N ≥ 0.95 ET folds 5/5 > 0 | SR **2.288** ; t 6.44 ; α t **6.26** ; couvert **2.291** ; DSR **1.000** ; folds 0.90/1.23/2.73/3.34/2.94 | SR 1.658 ; t 6.82 ; α t 6.35 ; couvert 1.584 | **oui** |
| G5 coûts ×2 | α t > 2 ET couvert > 0.5 (P1_rank h5) | SR **2.078** ; α t **5.68** ; couvert **2.08** ; DSR 1.000 | – | **oui** |
| G6 coûts ×3 | idem coûts ×3 | SR **1.868** ; α t **5.10** ; couvert **1.87** ; DSR 1.000 | – | **oui** |

Robustesse de P1_rank (h5) : seed 1 SR 2.038 ; ensemble {0,1} 2.220 ; null permutation 100 tirages
max **−0.279** vs obs 2.288 (0/100) ; sensibilité q=0.10 2.515, q=0.20 1.997, hl=3 2.286, hl=10
2.380 ; **SPA/RC vs 0 p=0.0005** ; vs EW long-only non rejeté (dominance risque-ajustée seulement).
Sources : `reports/exp_rank_consol.json`, `reports/exp_rank_validate.json`.

## Écarts de réplication (documentés)

- B distribution : réplication exacte (0.012915 / 0.026024, cov 0.8997 / 0.9019).
- C enveloppe : pinball M 0.003761 (h5) / 0.007951 (h20) ici contre 0.003700 / 0.007780 dans
  `exp_envelope_v3` — n = 198 869 vs 215 231 : le pipeline restreint aux lignes où tête + base sont
  présentes ; l'écart (+1.6 % / +2.2 %) est un effet du sous-ensemble, pas un changement de modèle.
- D barrières : n valides 180 041 / 179 066, décidées 0.609 / 0.560, τ moyen 2.93 / 10.76.
- E portefeuille : réplication exacte de P1_rank (SR 2.2877 vs 2.288 publié ; t 6.44, α t 6.26,
  couvert 2.291, DSR@203 1.000). L'ancien score CS (`--head cs`) réplique 1.6762 / 4.7265 / 4.6365.

## Ce qui reste ouvert (backlog V3, non bloquant)

1. **G3 (barrières)** échoue à h20 — proba de course au plafond directionnel (AUC ~0.50–0.52).
2. **PIT** non uniforme (KS p ≈ 0) sur B — dépendance queue-volatilité, pas la forme marginale
   (4 tentatives de correction négatives : W2a, W2b).
3. **1h** : panel construit (5,33 M lignes), têtes jamais entraînées.
4. **Capacité / impact** : le P&L suppose l'exécution au close + demi-spread ; pas de modèle
   d'impact ni de slippage réaliste au-delà du stress ×2/×3.
5. **SPA vs EW** : dominant en risque-ajusté (SR 2.29 vs 0.93), pas en P&L moyen brut.

Commande : `D:/SKULD/.venv/Scripts/python.exe scripts/skuld_v3.py --root D:/SKULD --horizons 5 20 --out reports/skuld_v3_1d.json`.
