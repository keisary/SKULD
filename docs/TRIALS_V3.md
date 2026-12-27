# SKULD v3 — registre des essais (N compté)

Règle : 1 essai = 1 variante pré-enregistrée évaluée (y compris les ajustements de
paramètres choisis sur le train/validation). Le DSR ne doit jamais être rapporté avec un N
inférieur au nombre d'essais réellement évalués. Les **baselines** (EW, momentum 12-1,
mean-reversion 5j, trend, low-vol, vol-target) et le socle vol (σ_combo) sont des
**références** : ils ne comptent pas comme essais.

La refonte v3 repart de **N = 0** (l'historique de la phase 2 est dans `docs/TRIALS.md`,
N=203 — il reste la référence de la phase 2, pas de la v3).

| vague | contenu | essais | cumul N |
|---|---|---:|---:|
| Phase 0 (23/12) | panel 31, features, labels, folds, spreads, harness check | 0 (références) | **0** |
| Phase 1 (23/12) | baselines naïves + σ_combo (HAR×GJR) — références | 0 (références) | **0** |
| Phase 2 (wt/v3-a1, 23-24/12) | `docs/EXP_V3_APPROACH1.md` §10 — lambdarank, MSE control, fix300, spécialisés fx/index/metal, pooled, comb_eq, NNLS, ridge rejeté, directionnel, dist (13 essais) | 13 | **13** |
| Phase 3 (wt/v3-a2, 23-24/12) | `docs/EXP_V3_APPROACH2.md` — 3 variantes panel_ctx (+ablations) + 3 pré-sélections + 1 panel_tf (7 essais) | 7 | **20** |
| Phase 3bis (wt/v3-a2g, 24/12) | `docs/EXP_V3_PANEL_TF_TORCH.md` — port torch GPU ListNet, éval bêta-neutre ListNet, variante torch MSE (3 essais : SR 1.015 α t 3.39 DSR@22 0.917 sur la 3e) | 3 | **23** |
| Diagnostic (wt/v3-diag, 24/12) | `docs/EXP_V3_DIAG.md` — D0 grille 18 configs (n_estimators × lr × objectif), D1 features cross-asset (1), D2 labels alternatifs (2), D3 ablation obligations (1) | 22 | **45** |
| Audit (wt/v3-audit, 24/12) | `reports/DIAG_SKULD_2026-12.md` — combo D1+D2 (1), grille q 0,10/0,20/0,25 (3), ListNet τ=0,5 (1) | 5 | **50** |
| Nuit 25/12 (wt/v3-night) | `reports/NIGHT_2026-12-25.md` — Exp 1a lr 1e-3, Exp 1b lr 3e-4 (MSE, arrêt val IC, drop 0,1, cosine), Exp 2 ListNet τ=0,5 arrêt val IC | 3 | **53** |
| Nuit 2 (25-26/12) | `reports/NIGHT2_SKULD_2026-12-25.md` — Exp A1/A3 (arrêt MSE), A2/A4 (arrêt val IC min_epochs=5) ; Exp B d1exog ; Exp C loss IC ; Exp D hybride 50/50, 70/30, 30/70 ; Exp E FiLM — 5 seeds chacun | 10 | **63** |
| Chantiers 1-2 (26/12) | `reports/SKULD_V3_4CHANTIERS_REPORT.md` — T64 A1_clean37, T65 specialists l31, T66 specialists l15, T67 D70_clean, T68 A1_do01_cos, T69 A1_h2, T70 A1_L2, T71 D70_best (= D70, meilleur inchangé) | 8 | **71** |
| Exness + audit (27/12) | `reports/SKULD_V3_EXNESS_AND_AUDIT_REPORT.md` — T72 = clean37 ×√2 (15 cols) ; coûts Exness déc. 2026 (8 priorités) ; audit beta_neutral 20 phases | 1 | **72** |
| **Total compté au 27/12/2026** | | | **72** |

## À venir (à compléter vague par vague)

- Phase 2 (approche A1 : tabulaire + lambdarank) — chaque variante d'entraînement / de cible /
  d'hyperparamètre testée sur le harnais s'ajoute ici.
- Phase 3 (approche A2 : réseau panel) — idem.
- Phase 4 (validation finale).
