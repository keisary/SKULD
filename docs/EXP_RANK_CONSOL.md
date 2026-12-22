# W1c — consolidation de P1_rank (tête CS lambdarank) avant adoption (wt/w1c-consol)

Branche `wt/w1c-consol` (depuis phase2), non mergée. Code : `scripts/exp_rank_consol.py` ; rapport : `reports/exp_rank_consol.json`. **N=199** (196 + 3 essais h5 : seed 1, ensemble {0,1}, V1 hystérésis sur le score rank — `docs/TRIALS.md`).

## Dispositif

- **Réentraînement intégral** seed 0 (79 s) et seed 1 (94 s) par sous-processus `exp_rank_cs.py --seed S --out-preds out/preds_rank_sS --skip-portfolio` (prédictions W1b perdues). Réplication seed 0 : **Sharpe 2.287682** vs 2.288 publié (écart 1.8e-5 = arrondi), **0** vs `CS1.Harness.run`. best_iteration : s0 h5 148/108/37/5/24, h20 27/6/49/11/2 ; s1 h5 28/71/49/26/22, h20 76/19/81/5/78 → early stopping très tôt sur certains folds (2, 5), stable entre seeds.
- Harnais `exp_cs_seed1.Harness` inchangé (univers 59, `proj_beta_cls`, q=0.15, EMA_5, coûts ×1) ; h5 compté, h20 rapporté (non recompté, convention W5a).
- **Ensemble {0,1}** : `raw_ens = 0.5·(raw_rank_s0 + raw_rank_s1)` sur les 230 563 lignes (ts, code) communes, puis EMA_5. Accord des seeds : Spearman moyen par date du score brut **0.786** (p05 0.487 ; global 0.827) → têtes distinctes, l'ensemble a du sens.
- **V1 hystérésis** (`weights_projected_hyst`, W5a) sur le score rank seed 0, q_hold=0.20 ; rétention moyenne 0.915 (h5) / 0.777 (h20).

## Résultats (h5 compté, h20 secondaire)

| h | run | Sharpe | t_hac | α t | couvert | DSR@199 | turnover | folds + | ann% | maxDD% |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | P1_rank seed 0 (réf.) | 2.288 | 6.44 | 6.26 | 2.291 | – | 0.31 | 5/5 | +3.55 | −1.45 |
| 5 | **P1_rank seed 1** | **2.038** | 6.03 | 5.60 | 2.026 | 1.000 | 0.29 | 5/5 | +3.28 | −1.57 |
| 5 | **P1_rank ensemble {0,1}** | **2.220** | 6.15 | 5.78 | 2.261 | 1.000 | 0.29 | 5/5 | +3.49 | −1.39 |
| 5 | **V1 hystérésis (rang s0)** | **2.261** | 6.21 | 6.06 | 2.299 | 1.000 | 0.25 | 5/5 | +3.29 | −1.62 |
| 20 | P1_rank seed 0 (réf.) | 1.658 | 6.82 | 6.35 | 1.584 | – | 0.59 | 5/5 | +3.89 | −1.01 |
| 20 | P1_rank seed 1 | 1.746 | 7.99 | 6.42 | 1.660 | – | 0.59 | 5/5 | +3.51 | −0.87 |
| 20 | P1_rank ensemble {0,1} | 1.598 | 6.75 | 5.79 | 1.623 | – | 0.56 | 5/5 | +3.71 | −0.97 |
| 20 | V1 hystérésis (rang s0) | 1.694 | 6.80 | 6.14 | 1.642 | – | 0.53 | 5/5 | +3.86 | −0.88 |

Folds h5 : s1 1.06/1.05/2.51/2.52/2.62 · ensemble 0.85/1.01/2.90/3.03/2.86 · V1 0.83/1.18/2.89/3.37/2.80.
Critère (α t > 2 et couvert > 0.5) : **passe** pour les 3 essais (et pour la réf.).

## Stress coûts ×2 / ×3 (P1_rank seed 0, `cost_mult` du harnais)

| h | coûts ×1 | ×2 | ×3 |
|---:|---:|---:|---:|
| 5 | 2.288 (t 6.44, α t 6.26, ann +3.55 %) | **2.078** (t 5.86, α t 5.68, +3.22 %) | **1.868** (t 5.28, α t 5.10, +2.88 %) |
| 20 | 1.658 (t 6.82, α t 6.35, +3.89 %) | 1.589 (t 6.57, α t 6.10, +3.73 %) | 1.521 (t 6.31, α t 5.85, +3.56 %) |

Folds 5/5 et couvert > 1.86 à ×3 dans les deux horizons ; coût par période 6.4e-5 → 1.9e-4 (h5).

## SPA / Reality Check (P&L net P1_rank h5, 571 périodes, B=2000, bloc 13, seed 0)

| benchmark | stat RC | p RC | stat SPA | p_consistent | p_upper | p_lower |
|---|---:|---:|---:|---:|---:|---:|
| zéro | +0.0166 | **0.0005** | 7.700 | **0.0005** | 0.0005 | 0.0005 |
| EW passif | −0.0033 | 0.7251 | 0.000 | 1.0000 | 1.0000 | 1.0000 |

- **vs zéro** : H0 « max E[d] ≤ 0 » rejetée à p = 1/(B+1) = 0.0005 (RC et SPA, tous seuils).
- **vs EW passif** : l'EW long-only gagne 0.0834 %/période (Sharpe 0.929, t 3.36, ann +4.18 %) contre 0.0694 %/période pour le portefeuille (excès moyen −0.0139 %, t naïf −0.51) → RC/SPA non rejetés, attendu : un portefeuille somme-nulle/bêta-neutre ne bat pas un long-only en rendement moyen ; le benchmark pertinent pour ce test est zéro (non-rejet ici ≠ rejet du portefeuille).

## Lecture

- **Seed 1** : 2.038 h5 (−0.25 vs s0), 1.746 h20 (+0.09) ; α t 5.60, couvert 2.026, folds 5/5, DSR 1.000 → l'effet n'est pas un artefact d'un seed.
- **Ensemble** : 2.220 h5 (entre s1 et s0 ; α t 5.78, couvert 2.261, turnover 0.29), 1.598 h20 (< s1) → aucune dégradation ; pas de gain net sur s0 à h5.
- **V1 hystérésis sur score rank** : −0.027 h5 (2.261) / +0.036 h20 (1.694), couvert 2.299 (+), turnover 0.25 (−19 %). Le gain W5a sur le score CS (+0.035 / +0.147) **ne se transpose pas** au score rank (déjà peu étalé) → non retenue comme amélioration ; option si l'on valorise le turnover.
- **Coûts ×3** : 1.868 h5 reste au-dessus du P1 CS ×1 (1.676) → indépendant du régime de coûts.
- Limites : early stopping instable (best_it 2..148), un seul univers (59), spreads pré-2016.

## Verdict

- **Oui, P1_rank résiste** : seed 1 (2.038), ensemble (2.220), folds 5/5 partout, DSR 1.000, α t ≥ 5.6, SPA/RC vs zéro p=0.0005, coûts ×3 1.868 h5 → **P1_rank confirmé comme P1 retenu** (h5 et h20). V1 hystérésis sur score rank : neutre → non retenue.

Commande : `D:/SKULD/.venv/Scripts/python.exe scripts/exp_rank_consol.py --root D:/SKULD`
(≈ 3,5 min, entraînement compris) puis `--skip-train` (≈ 45 s).
