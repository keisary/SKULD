# SKULD — Phase 2 : audit de l'évaluation et progression

Décision de Jovanny (2026-12-20, après phase 1) : les résultats de phase 1 ne sont **pas concluants**.
Objectif phase 2 : (1) auditer ce qui a été construit, surtout la manière de tester/évaluer
(métriques, indicateurs, splits, coûts), (2) investiguer les points faibles — direction binaire,
rendement, bougies — et choisir les approches qui peuvent les corriger, (3) expérimenter en parallèle
sous git propre (branches, worktrees, commits atomiques).

## 1. Défaut d'évaluation découvert immédiatement (à corriger avant tout chiffre)

`scripts/final_strategy.py` (et les scripts d'éco de la phase 1) sélectionnent les dates de rebalance
par `dates[::5]` sur le **calendrier civil fusionné** (24 % de dates = week-end, crypto seulement).
Mesure (`_scratch/audit_overlap.py`) : l'écart en barres entre deux dates de rebalance est de 5
seulement dans 11–14 % des cas pour FX/indices ; 55 % < 5, 32 % > 5 (max 15) → les `r_h5` se
**chevauchent ou se trouent** ; le Sharpe 1.12 de la phase 1 n'est pas fiable.

Correction à construire (worktree `wt/eval-fix`) :
- calendrier de référence = **jours ouvrés (lun–ven)** communs, rebalance toutes les `h` dates de ce
  calendrier ;
- rendement de période = log(C_{next rebalance}/C_{rebalance}) calculé sur les **clôtures réelles**
  (panneau), par instrument, avec dernière clôture ≤ date si jour férié → périodes disjointes ;
- portefeuille en **rendements simples** pondérés (pas somme de log-rendements) ;
- coûts = demi-spread par mouvement, stress tests ×1/×2/×3 ;
- inférence : bootstrap par blocs, HAC, DSR avec comptage d'essais, null par permutation ;
- tests unitaires (disjonction des périodes par instrument, conservation du turnover, P&L exact sur
  un exemple jouet).

## 2. Autres points d'audit (wave A)

| # | point | statut |
|---|---|---|
| E1 | grille de rebalance / chevauchement des périodes | **BUG confirmé** → wt/eval-fix |
| E2 | rendements simples vs somme de log-rendements | à corriger (même worktree) |
| E3 | filtre de spread `≤ 15 bps` mesuré sur 2023-2026 (inclut la période de test) | look-ahead léger → recalculer le filtre sur données pré-test seulement |
| E4 | DSR / multiplicité (≈ 40-60 variantes), pas de FDR/SPA/PBO | audit → protocole |
| E5 | IC quotidiens chevauchants (h>1) : t HAC h−1 utilisé, à vérifier | audit |
| E6 | stat de direction : log-loss/accuracy vs base sans skill-score/AUC/calibration fine | audit |
| E7 | labels de direction : `r_h>0` contient la dérive ; pas de seuil de coût | redesign labels |
| E8 | CRPS calculé par pseudo-échantillons de quantiles (approximation) | comparer au pinball seul |
| E9 | évaluation des bougies : M et m séparés, pas d'enveloppe OHLC composée, pas de score conjoint | chantier bougies |
| E10 | pas de slippage ; spread mesuré sur clôtures 1d | stress tests |
| E11 | pas de calibration dans le run de production | chantier rendement |
| E12 | les 1h ne sont pas entraînées (panneau prêt) | chantier phase 2 |

## 3. Organisation git

- `main` = phase 1 gelée (commit `3ec3156`).
- `phase2` = branche d'intégration (docs, synthèses, merges).
- Un **worktree par agent d'implémentation** : `D:/SKULD_wt/<nom>` sur branche `wt/<nom>` ; l'agent
  commit dans son worktree (commits atomiques), l'orchestrateur relit, teste et merge dans `phase2`.
- Un sous-agent de recherche n'écrit QUE son fichier `docs/research/<sujet>.md` (pas de commit).
- Données et prédictions restent dans `D:/SKULD/data` et `D:/SKULD/out` (gitignored) ; les worktrees
  y accèdent par chemin absolu (les scripts acceptent `SKULD_SHARED_ROOT=D:/SKULD`).

## 4. Vague A (lancée)

- `wt/eval-fix` — harnais d'évaluation corrigé + tests (`src/skuld/evalp.py`, `scripts/eval_clean.py`).
  **Mergé dans phase2** (e63cfdf). Chiffres corrigés (seed 0) : Sharpe 0.907 (vs 1.124), ensemble 0.933.
  E3 corrigé (filtre spread pré-2016, `scripts/build_spread_table_pretest.py` → 0.820, 069d6fd).
  Stress coûts ×2 : 0.848 (f2a0a17). DSR30 0.73–0.81.
- recherche `eval_audit` — audit indépendant de la méthodologie d'évaluation (`docs/research/eval_audit.md`).
- recherche `direction` — pourquoi la direction échoue, quoi essayer (`docs/research/direction.md`).
- recherche `return_vol` — distribution du rendement : améliorer CRPS/calibration (`docs/research/return_vol.md`).
- recherche `candles` — bougies T+H : enveloppe OHLC, score conjoint (`docs/research/candles.md`).

### État au 2026-12-21 (reprise de session)
- Les 4 recherches avaient des résultats bruts dans `_scratch/research_*` (scripts + sorties) mais
  aucun livrable écrit : relancées en parallèle pour terminer `docs/research/*.md`.
- Worktrees vague B créés sur `phase2` : `D:/SKULD_wt/exp-direction`, `exp-return`, `exp-candles`,
  `exp-econ` (branches `wt/exp-*`), avec jonction `data` → `D:/SKULD/data` et `out/base` copié
  (les prédictions d'expérience restent locales au worktree ; les prédictions phase 1 restent dans
  `D:/SKULD/out/preds`, lues par chemin absolu).

## 5. Vague B (après rapports, à décider)

- expériences d'implémentation en worktrees (`wt/exp-direction`, `wt/exp-return`, `wt/exp-candles`),
  chacune avec tests + résultat mesuré sur le harnais corrigé.

## 6. Vague A — résultats (2026-12-21)

Les 4 rapports sont dans `docs/research/`. Verdicts :
- `eval_audit.md` : harnais propre fiable en comptabilité (réplication 0.9055) ; le résultat économique
  est un pari de bêta (bêta 1.149 t 9.49 vs EW passif Sharpe 0.999 ; alpha t 0.78 ; Sharpe couvert
  0.245 ; DSR 0.62 à N=173). Correctifs : benchmark EW + alpha/bêta obligatoires, essais comptés,
  classes figées pré-2016, purge fit/val, labels sans circularité, CRPS non tronqué.
- `direction.md` : `1{r>0}` dominé par la dérive par instrument (prior π par code, k=1000, bat la tête
  à h5/h20) ; AUC plafonnée ~0.53 ; la feature `code` = surapprentissage ; rediriger vers le rang
  cross-sectionnel (IC 0.036–0.061) et la vol.
- `return_vol.md` : le GARCH(1,1)-t livré était un fallback constant (nu=8) ; refit réel → la tête ne
  bat le GARCH que de 0.3–0.7 % (mesure eval_heads corrigée : égalité h1/h5, défaite h20 p=0.011) ;
  recalibrage PIT-map → cov90 0.90 pour +0.1–0.25 % CRPS ; seul levier CRPS = cible σ_GARCH + 7 niveaux.
- `candles.md` : couverture jointe 90/90 = 0.78 vs 0.81 ; M et |m| anti-dépendants (Spearman −0.6) ;
  largeur R pilotée par la vol (R² 0.80) ; baseline ATR-14 bat la tête à h5/h20 ; conformal par
  (h, classe) ~0.90 sans ré-entraînement.

Changement de code immédiat : bug `garch_sigma_path` corrigé (test régression), `out/base` reconstruit
(01:05), `scripts/refresh_garch_baseline.py` réinjecte sigma1/nu réels dans `out/preds`, `eval_heads`
relancé → `reports/eval_1d.json` : tête 0.00607/0.01374/0.02787 vs GARCH 0.00609/0.01370/0.02770
(DM p 0.075/0.32/0.011), cov90 GARCH 0.902 vs tête 0.885–0.888 → **G2 FAIL (égalité h1/5, perte h20)**.

## 7. Vague B (lancée le 2026-12-21, briefs `docs/briefs/p2_exp_*.md`)

| worktree | branche | approches (chiffres mesurés en vague A) | statut |
|---|---|---|---|
| `wt/exp-return` | `wt/exp-return` | PIT-map déployable (p 0.95) + re-cible σ_GARCH 7 niveaux (p 0.50) | **mergé** (c48d12c) : PIT-map OK (cov90 0.886→0.899, +0.15 % CRPS) ; σ_GARCH null (h1 +0.42 % p 7e-6, h5/h20 égalité) |
| `wt/exp-candles` | `wt/exp-candles` | éval jointe/ES/cohérence + baseline ATR-14 (p 0.85) + conformal (h, classe) | **mergé** (3f5e337) : ATR-14 bat la tête à h5/h20 ; conformal joint 95/95 0.88→0.898, 90/90 0.78→0.818, CRPS(R) +1–2 % |
| `wt/exp-econ` | `wt/exp-econ` | benchmark EW, alpha/bêta/Sharpe couvert, DSR N compté, variante beta-neutralisée V1 unique pré-enregistrée | **mergé** (1a4dc9d) : V0 0.820 (alpha t 0.79, couvert roulant 0.086, DSR@173 0.51) ; V1 −0.330 (alpha t −1.05) **échoue** ; EW 0.874 bat V0 |
| `wt/exp-direction` | `wt/exp-direction` | prior π (A1), régularisation sans `code` (A2), cibles CS tous folds (A6) | **mergé + résultats** (57813f8) : prior π bat la tête h5 (−0.0010 nat) h20 (−0.0031) ; reg h1 +0.0003 (AUC 0.534) ; IC CS 0.036 (t 5.7) h5, 0.052 (t 4.4) h20, tous folds > 0 |

## 8. Vague C (nuit du 21/12) — portefeuilles neutralisés bêta + classes (`docs/EXP_PORTFOLIO_V2.md`)

- Idée : le signal cross-sectionnel (IC 0.036–0.052) est masqué par le bêta marché et les paris de
  classe ; neutraliser par **projection de norme minimale** hors de {1, β, dummies de classe}
  (`evalp.project_weights`, `run_weight_portfolio`), au lieu de diviser par β (V1, échec).
- 8 variantes pré-enregistrées (N = 175 + 8 = 183), univers pré-2016 ≤ 15 bps (59 noms, toutes
  classes), grille jours ouvrés h=5, coûts spreads pré-2016, critère alpha t>2 & Sharpe couvert>0.5.
- **P1** (score CS, proj β+classes) : Sharpe **1.676** (t 4.73), bêta −0.005, **alpha t 4.64**,
  Sharpe couvert **1.692**, DSR@183 0.999, maxDD −2.5 %, vol 1.9 %, 11/11 années positives.
- **P3** (score v0, proj β+classes) : Sharpe **1.665** (t 5.15), alpha t **5.37**, couvert 1.740 ;
  seed 1 : 1.813 ; **ensemble seeds 0+1 : 1.978** (alpha t 6.30). Le levier est la neutralité de
  classe (proj β seul : 0.78–1.18 pour v0/cs).
- Robustesse : null permutation max −0.45 (obs 1.68), coûts ×2 1.40 / ×3 1.13, sensibilité
  q/h/hl/lookback/clip 1.05–1.92, attribution fx_cross ~75 %, index ~20 %.
- Limites : score CS seed 0 seulement ; P1/P3 scores corrélés ; concentration fx_cross ; pas de
  SPA ; pas de slippage ; DSR empirique non recalculé pour cette famille.
- Commits : `aead7fc`, `aa4e896`, `3725e6e`, `86d71e8`, `268ce02` (mergés dans phase2, 178 tests).

## 9. Vague D (module D v1) — course de barrières & temps de touche (`docs/EXP_BARRIER_V2.md`)

- `src/skuld/barriers.py` : labels `side` (+1/−1/0/−2), `tau` (temps de touche), payoffs de sortie
  barrière ; cohérence avec `tb_h{h}` 99.92 %. Tests : `tests/test_barriers.py`.
- Probabilité de course (P haut avant bas | décidée) depuis les probas TB existantes : AUC 0.534 (h5) /
  0.530 (h20), Brier skill −0.0035 / −0.0047, ECE 0.032 / 0.030 (surconfiant) → **à recalibrer**.
- Temps de touche : moyenne 2.82 (h5) / 9.86 (h20) ; modèle Huber MAE +3.5 % / +2.5 % vs constante.
- Décision : sortie barrière SR 0.79 (t 2.85) h5 vs close-à-close 0.28 ; h20 : 0.57 vs 1.08 ; règle
  TS θ=0.1 : 0.51 / 0.02. Aucun passage de critère ; score TB < score CS vague C.
- N compté : **187** (`docs/TRIALS.md`). Commits `fe5c573`, `a3cec1c`, `9d476c3` (184 tests).

## 10. Vague A1 (module A) — volatilité (`docs/EXP_VOL_V2.md`, merge `22c3b2d`)

- `src/skuld/volmodels.py` : `har_design` (HAR-RV+levier+range), `forward_variance`, `fit_ols`,
  `gjr_sigma_path` (GJR-GARCH(1,1)-t, arch p=1 o=1 q=1), `gjr_horizon_sigma` (agrégation h-jours
  stable) ; 5 tests.
- `scripts/exp_vol.py` (2 min) : tête rendement 0.01427/0.02888 ; GARCH recal 0.01373/0.02777 ;
  **combo HAR×GJR 0.012878/0.025916** (QLIKE 0.615/0.428 vs rv20 0.846/0.653), couv 0.871/0.891
  → 0.898/0.905 après calibrage. HAR seul : meilleur QLIKE h20 (0.500) mais sous-dispersé.
- Prochaine étape : intégrer σ_combo dans le pipeline v3 (échelle des quantiles t5, barrières,
  sizing) et réévaluer les modules B/D sur cette échelle.

## 11. Vague B2 — distribution sur σ_combo (`docs/EXP_DISTRIB_V3.md`, merge `67c7fdb`)

- `scripts/exp_distrib_v3.py` : r_h ~ t(ν)·s·σ_combo, (ν, s) choisis sur l'année civile précédente.
- h5 : CRPS 0.012915 (vs tête 0.014266, GARCH recal 0.013982, rv20 0.014321 ; DM p 0.047 / <1e-4),
  cov90 0.8997 ; h20 : 0.026024 (vs 0.028875 / 0.028241 / 0.029000 ; DM p 0.049 / 0.004), cov90 0.9019.
- PIT KS p = 0 (queues symétriques incomplètes) → piste skew-t / résidus empiriques.

## 12. Vague C2 — enveloppe de bougies sur σ_combo (`docs/EXP_ENVELOPE_V3.md`, merge `14f5c71`)

- `scripts/exp_envelope_v3.py` : quantiles empiriques roll-forward des ratios M/σ et A/σ.
- pinball M : 0.003700 (h5) / 0.007780 (h20) vs tête 0.004102/0.008730, ATR-14 0.004200/0.008866
  (5/5 folds gagnent) ; joint 90/90 0.8210/0.8148 (nom. 0.81), 95/95 0.9001/0.8929 (nom. 0.9025) ;
  conformal testé → dégrade → non retenu.

## 13. Vague 2 — CS seed 1, SPA/slippage, régime (merges `1030bfb`, `5810dc6`, `b4ec1a4`, N=189)

- CS seed 1 : P1 h5 SR 1.397 (t 4.09, alpha t 4.10, couvert 1.486, DSR@189 0.980) ; ensemble {0,1}
  SR 1.540 (t 4.41, alpha t 4.46, couvert 1.601, DSR 0.995) ; h20 seed 1 1.168 / ensemble 1.257.
- SPA/RC : vs 0 p≤0.001 ; vs EW excès moyen négatif (RC p 0.928, SPA 1.0) → dominance risquée-ajustée
  seulement. Slippage 2 bps/côté : P1 1.411 (DSR 0.982), P3 1.364 (DSR 0.973).
- Régime : P&L indépendant du régime ; IC plus fort en vol/dispersion haute ; aucune porte retenue.

## 15. Vague 1 (amélioration continue) — résultats (N=192)

- **W1a ridge CS** (`docs/EXP_RIDGE_CS.md`) : baseline linéaire nulle — IC 0.0005/0.0059 vs GBM
  0.0397/0.0507, P1_ridge SR −0.04/0.23 vs 1.68/1.37 → le GBM capte bien du non-linéaire.
- **W2a forme distribution** (`docs/EXP_DISTRIB_V3B.md`) : skew-t, emp_z poolé et par classe
  **ne battent pas** la t symétrique de B2 (CRPS +1.4e-5 à +3.9e-4, DM significatifs contre eux) ;
  PIT toujours KS p≈0 (dépendance queue-vol).
- **W3a vol** (`docs/EXP_VOL_V3.md`) : poids estimés du combo **perdent** contre le 50/50
  (QLIKE 0.720/0.472 vs 0.615/0.428) ; smearing de Duan inutilisable (explose) ; HARQ neutre
  → module A inchangé.
- **W6a pipeline `skuld_v3.py`** (`docs/SKULD_V3_1D.md`, `reports/skuld_v3_1d.json`) : A→F en un
  seul passage (~4,5 min) ; gates : G1 PASS, G2 PASS, **G3 FAIL** (barrières h20), G4 PASS,
  G5 (coûts ×2) PASS, G6 (coûts ×3) PASS ; robustesse : ×2 SR 1.401/α t 3.88/DSR 0.980,
  ×3 SR 1.125/α t 3.13/DSR 0.858.
- Leçons : les améliorations « de forme » (distribution, combo vol) ne donnent rien ; le levier
  reste **le score CS** (objectif ranking W1b) et **la couche portefeuille/coûts** (W5).

## 16. W5a — construction de portefeuille (`docs/EXP_PORTFOLIO_W5.md`, merge, N=195)

- P1 répliqué exactement (1.676169). V1 **hystérésis** (q_hold=0.20) : SR 1.711 h5 (+0.035) /
  1.521 h20 (+0.147), turnover 0.42 / 0.82 (vs 0.50 / 0.93), α t 4.77 / 5.82, DSR 0.999 / 0.996,
  folds 5/5 → **retenu**. V2 vol-targeting neutre/négatif ; V3 score/σ mixte (h5 −0.10, h20 +0.35)
  → rejeté. Prochaine étape : V1 sous coûts ×2/×3.

## 17. W1b — tête CS lambdarank (`docs/EXP_RANK_CS.md`, merge, N=196)

- Cible de ranking : z_h_cs discrétisé en K=5 quantiles par date, LightGBM LGBMRanker (group=dates,
  ndcg@10, early stopping), mêmes features/folds purgés que la tête CS.
- **P1_rank** : SR **2.288** h5 (t 6.44, α t 6.26, couvert 2.291, DSR 1.000 @193, turnover 0.31,
  maxDD −1.45 %, folds 0.90/1.23/2.73/3.34/2.94) vs P1 CS 1.676 ; h20 1.658 vs 1.374.
- IC tête : 0.0387 (t 6.93) h5 / 0.0492 h20 (≈ GBM MSE) ; IC du composite plus bas mais Sharpe
  bien meilleur → le ranking optimise les rangs extrêmes sélectionnés par q=0.15.
- À consolider : coûts ×2/×3, SPA, seed 1 + ensemble, V1 hystérésis sur ce score.

## 18. W1c — consolidation de P1_rank (`docs/EXP_RANK_CONSOL.md`, merge, N=199)

- Seed 0 réentraîné : SR 2.288 (réplique) ; **seed 1 2.038** (α t 5.60, couvert 2.026) ; **ensemble
  {0,1} 2.220** (α t 5.78, couvert 2.261) ; accord seeds Spearman 0.786 ; DSR@199 1.000.
- Coûts ×2 : 2.078 ; ×3 : 1.868 ; folds 5/5 ; **SPA/RC vs 0 : p = 0.0005** ; vs EW non rejeté
  (attendu, portefeuille somme-nulle) ; h20 : s0 1.658 / s1 1.746 / ens 1.598.
- **V1 hystérésis sur le score rank : neutre** (2.261, −0.027) → non retenue.
- Reste avant déclaration « passe » : null permutation + sensibilité (q, hl) sur P1_rank.

## 19. W2b — calibration conditionnelle au régime de vol (`docs/EXP_DISTRIB_V3C.md`, merge, N=196)

- cond_t3 (terciles rv_20) : CRPS 0.012921/0.026034 (vs 0.012915/0.026024) ; cond_t3_mkt pire ;
  cond_log +5e-6 (p 0.06) / +2.9e-5 (p 0.005). PIT KS p≈0 partout (global et par tercile).
- σ_combo porte déjà la dépendance au régime ; le résidu de queue est de forme, pas de scale.
  → B2 inchangé.

## 20. W1d — validation finale de P1_rank (`docs/EXP_RANK_VALIDATE.md`, merge, N=203)

- Null permutation (100 tirages, score mélangé par date, même méthode que la vague C) : moyenne
  −1.061, p95 −0.572, **max −0.279** vs observé 2.288 (0/100 ≥ obs) → hors null.
- Sensibilité (4 essais comptés) : q=0.10 → **2.515** ; q=0.20 → 1.997 ; hl=3 → 2.286 ;
  hl=10 → 2.380 ; folds 5/5 partout, DSR@203 1.000.
- **P1_rank satisfait le critère pré-enregistré** : α t_hac 6.26 > 2, couvert 2.291 > 0.5, DSR
  1.000, folds 5/5, coûts ×2 2.078 / ×3 1.868, seeds 0/1 + ensemble, SPA vs 0 p=0.0005, null max
  −0.279. Limites documentées : PIT KS p≈0 (distribution), G3 barrières h20 (Brier skill < 0),
  SPA vs EW non rejeté (dominance risque-ajustée seulement), pas de modèle d'impact.
