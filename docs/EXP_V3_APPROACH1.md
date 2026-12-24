# SKULD v3 — Phase 2, approche A1 (tabulaire + lambdarank) : rapport et verdict

Worktree `wt/v3-a1` (branche `wt/v3-a1`, issue de main `4c91fcb`), 23/12/2026.
Scripts : `scripts/{v3a1_common,exp_v3_rank,exp_v3_specialists,exp_v3_dir,exp_v3_dist,v3_pipeline_a1}.py`.
Rapports : `reports/{exp_v3_rank,exp_v3_specialists,exp_v3_dir,exp_v3_dist,v3_pipeline_a1}.json`.
Doc détaillée 2.1 : `docs/EXP_V3_RANK.md`.

## 1. Verdict (en tête)

- **2.1 (cœur, tête de rang lambdarank h=20) : ÉCHEC.** IC journalier −0.012 (t −0.66), Sharpe
  −0.250, α t −0.07, folds 2/5 positifs, DSR@13 0.008, null p 0.71. Le contrôle MSE a un IC
  positif (0.0455, t 2.58, 5/5 folds) mais **pas d'alpha** (α t −0.12, Sharpe 0.226 contre EW
  0.646 sur la même période) → **G_rank FAIL** pour les trois têtes.
- **2.2 (spécialisés + combinaison) : la meilleure brique de l'approche A1.** La « moyenne
  d'experts » (chaque actif noté par le modèle de sa classe, `specialists_pooled`) donne
  **Sharpe 0.760 (t 5.90), IC 0.0789 (t 3.30), 5/5 folds positifs, null p 0.010, DSR@13 0.715,
  α t 1.67** ; `combination_eq` (rang global + rang spécialiste intra-classe) : Sharpe 0.573,
  IC 0.0589 (t 3.67), α t 0.61. Les deux battent le global seul (0.226 / 0.0455) et le meilleur
  spécialisé seul (Sharpe 0.282) → **G_spec PASS**, mais le meilleur résultat reste sous les
  seuils de stratégie (α t < 2, DSR 0.715 < 0.95) et le stacking appris (NNLS) est instable.
- **2.3 (directionnel) : pass marginal, économiquement nul.** AUC 0.5289 calibré (0.5204 brut),
  Brier skill +0.0031, ECE 0.0168 → seuils G_dir PASS, mais AUC par fold 0.484–0.578 et règle
  portefeuille `p_cal−0.5` : Sharpe 0.392, α t 0.12, DSR 0.328.
- **2.4 (distribution / queue) : PASS.** CRPS t(ν)·s·σ_combo 0.025425 < GARCH recal 0.025602 <
  rv20 0.025994, **5/5 folds**, DM −9.79 (p 1e-22) vs GARCH recal ; couv90 0.9005 ; PIT rejeté
  (KS p ≈ 0, échec documenté) ; enveloppe M pinball 0.006872 < ATR-14 0.006894 (4/5 folds),
  joint 90/90 0.8055 ∈ [0.78, 0.84].
- **Verdict global A1** : sur le panel v3 (31 actifs, 2017-2026, h=20, 128 périodes), la tête de
  rang tabulaire **ne produit pas de stratégie retenue** : le seul candidat crédible
  (`specialists_pooled`, Sharpe 0.760) dépasse l'EW même période (0.646) et le null, avec 5/5
  folds positifs, mais son alpha vs EW n'est pas significatif (t 1.67) et son DSR est 0.715
  (< 0.95). Le socle vol/queue (2.4) reste valide et réutilisable. Référence pour l'approche A2 :
  EW même période 0.646 (t 2.74), ou 0.494 (t 2.62) sur 307 périodes (2003-2026).

## 2. Dispositif commun

- Panel `data/panel_v3/1d` : 31 codes, 140 583 lignes, 6 163 dates, 54 features (finies 0.99996
  après warmup), dow ≤ 4 ; spreads `data/spreads_v3.csv` (proxy Dukascopy pré-2017, sans
  financement).
- Folds `FOLDS_1D_V3` (f1 2017-18, f2 2019-20, f3 2021-22, f4 2023-24, f5 2025-26), purge h=20
  (`split_panel`) ; 129 dates de rebalancement dans 2017-2026 (26/26/26/26/25), 128 périodes
  évaluées.
- Harnais : `evalp.FOLD_BOUNDS = FOLD_BOUNDS_V3` ; `run_cs_portfolio(q=0.15, weight_mode='invvol',
  scale = rv_20·√20, spreads_v3, min_names=10)` ; `summarize(h=20)` ; `regression_diagnostics`
  vs EW ; IC journalier Spearman HAC lag 19 ; coûts ×2/×3 ; null permutation 100 tirages (score
  mélangé par date, même méthode que `robustness_portfolio_v2`).
- Référence EW long **sur la même période** (128 périodes) : Sharpe **0.646**, t 2.74
  (`bench_same_period`). Le seuil historique 0.494 (t 2.62) porte sur 307 périodes.
- IC max des baselines naïves aux mêmes dates (diagnostic pipeline) : momentum 12-1 **0.0425**
  (t 1.92), meanrev5 −0.0158, trend 20/60 −0.0149, lowvol −0.0913.

## 3. Étape 2.1 — tête de rang lambdarank (+ contrôle MSE)

| tête | Sharpe | t_hac | α t | β | IC (t) | DSR@13 | null p | turnover | folds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| lambdarank ES ndcg@10 | −0.250 | −0.65 | −0.07 | −0.18 | −0.0120 (−0.66) | 0.008 | 0.713 | 1.28 | +0.93/+0.19/−2.24/+0.62/−1.14 |
| contrôle MSE | +0.226 | +1.13 | −0.12 | +0.29 | +0.0455 (+2.58) | 0.185 | 0.168 | 1.36 | +1.30/−0.02/+0.44/+0.67/−0.55 |
| variante fix300 | +0.318 | +0.93 | +1.37 | −0.35 | +0.0143 (+0.48) | 0.204 | 0.119 | 1.43 | +0.97/+0.69/−1.59/+1.65/−0.37 |

- Le ranker s'arrête à 31/34/20/4/2 arbres (early stopping ndcg@10) ; le ndcg@10 de validation est
  plat (0.43–0.48) ; l'IC de validation croît avec les itérations (0.02 → 0.05) mais l'IC test
  reste nul (−0.012). La variante fix300 (300 arbres, sans early stopping, essai compté) améliore
  le portefeuille (α t 1.37) sans rendre l'IC significatif.
- Coûts : MSE ×2 0.178 / ×3 0.130 ; lambdarank ×2 −0.326 / ×3 −0.403 ; fix300 ×2 0.257 / ×3 0.196.
- Détail et diagnostic : `docs/EXP_V3_RANK.md`.

## 4. Étape 2.2 — spécialisés par classe, global, combinaisons

Tête retenue de 2.1 = régression MSE (seule à IC > 0). Modèles : 1 global (prédictions `mu_mse`
de 2.1) + 3 spécialisés `LGBMRegressor` par classe (fx 12, index 12, metal 7 noms ; même X,
même cible, mêmes folds) + 3 façons de combiner : moyenne d'experts (`spec` brut par actif,
31 noms), `G + S_cls` (rangs égaux), NNLS sur OOF des rangs `(G, S_cls)` (4 blocs chronologiques
dans le train purgé, purge h=20 avant chaque bloc).

| score | Sharpe | t_hac | α t | IC jour. (t) | DSR@13 | null p | turnover | folds |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| global MSE | +0.226 | +1.13 | −0.12 | +0.0455 (+2.58) | 0.185 | 0.168 | 1.36 | +1.30/−0.02/+0.44/+0.67/−0.55 |
| spécialisé fx (12 noms) | +0.146 | +0.41 | +0.33 | +0.0146 (+0.35) | 0.108 | 0.158 | 1.56 | −1.00/−0.22/+1.05/+1.12/−0.23 |
| spécialisé index (12 noms) | +0.282 | +1.16 | +0.92 | +0.0853 (+3.14) | 0.210 | 0.238 | 1.61 | +0.29/+0.92/+0.06/+0.38/−0.36 |
| spécialisé metal (7 noms) | −0.032 | −0.15 | −0.40 | +0.0661 (+1.72) | 0.035 | 0.337 | 1.28 | +0.45/−0.89/−0.32/+0.30/+0.46 |
| **spécialistes poolés (moyenne d'experts)** | **+0.760** | **+5.90** | **+1.67** | **+0.0789 (+3.30)** | **0.715** | **0.010** | 1.22 | **+0.61/+0.35/+0.91/+1.44/+1.54** |
| combinaison eq (G + S_cls) | +0.573 | +3.13 | +0.61 | +0.0589 (+3.67) | 0.536 | 0.020 | 1.52 | +1.49/+0.09/+1.73/+1.56/−0.03 |
| combinaison NNLS (OOF) | +0.180 | +0.69 | −0.12 | +0.0455 (+2.85) | 0.145 | 0.228 | 1.50 | +0.33/−0.46/+0.61/+1.15/−0.18 |

- Les spécialisés seuls sont évalués sur leur univers de classe (12/12/7 noms, `min_names=5`,
  k=1 nom par jambe) ; les 3 autres scores sur les 31 noms (`min_names=10`).
- **Critère G_spec** (la combinaison bat le global seul ET le meilleur spécialisé seul en IC et
  Sharpe) : `specialists_pooled` et `combination_eq` le remplissent (IC 0.0789 / 0.0589 >
  0.0455 ; Sharpe 0.760 / 0.573 > 0.226 et > 0.282). En IC « like-for-like » (même classe, mêmes
  lignes) : le poolé est supérieur au global dans les 3 classes ; `combination_eq` bat le
  spécialiste en index (0.098 vs 0.086) mais pas en fx (−0.009 vs 0.015) ni en metal (0.044 vs
  0.067).
- **Stabilité des poids** : NNLS → part du spécialiste 1.000 / 1.000 / 1.000 / 0.286 / 1.000
  (moyenne 0.857, écart/borne ÷ moyenne = 0.83 > 0.50) → **instable** ; et le NNLS dégrade
  (Sharpe 0.180). L'IC de l'OOF (fenêtre pré-2017) est ≈ 0 pour les deux têtes (g −0.026..+0.041,
  s −0.018..+0.043 selon le fold) → le méta-modèle n'a rien à apprendre sur cette fenêtre. La
  combinaison à poids fixes égaux (rang global + rang spécialiste intra-classe) est stable par
  construction.
- **Lecture** : le signal des modèles de classe est surtout *intra-classe* (index IC 0.085,
  metal 0.066) et *inter-classes par le niveau* : le score brut du spécialiste (prédiction en
  unités de z, comparable entre classes) est le meilleur score de l'approche (IC 0.0789,
  t 3.30). Le classement intra-classe (`S_cls`) jette cette information de niveau ; d'où un
  `combination_eq` moins bon que le poolé.

## 5. Étape 2.3 — tête directionnelle h=20

`LGBMClassifier` binaire sur `1{r_h20 > 0}` (mêmes X, mêmes folds, early stopping logloss),
calibration de Platt ajustée sur la validation interne (a, b par fold), 78 242 lignes OOS,
2 599 dates.

| mesure | brut | calibré |
|---|---:|---:|
| AUC poolée | 0.5204 | **0.5289** |
| AUC journalière moyenne | 0.5233 | 0.5233 |
| Brier | 0.24757 | 0.24726 |
| Brier skill vs base d'entraînement | +0.0018 | **+0.0031** |
| Brier skill vs 0.5 | +0.0097 | +0.0110 |
| ECE (10 bins) | 0.0147 | 0.0168 |
| hit rate (p > 0.5) | 0.5437 | 0.5404 |

AUC par fold : f1 0.484, f2 0.525, f3 0.518, f4 0.578, f5 0.509 ; par classe : fx 0.511,
index 0.535, metal 0.503. Critère G_dir (AUC > 0.52, Brier skill > 0, ECE < 0.05) : **PASS
marginal** — mais signal fragile (2 folds sous 0.52, AUC poolée à ~2.6 SE de 0.5 avec chevauchement
h=20) et sans valeur économique : règle simple `score = p_cal − 0.5` → Sharpe 0.392, t 2.21,
α t 0.12, DSR 0.328, null p 0.089.

## 6. Étape 2.4 — distribution / queue h=20 (+ GARCH recal)

t(ν)·s·σ_combo, (ν, s) calibrés sur l'année civile précédente (roll-forward) ; comparateurs :
GARCH(1,1)-t recalibré (σ1·√h, ν par code, un scale par an) et rv20·√h. 77 622 lignes OOS,
76 344 lignes communes aux 4 modèles.

| modèle | CRPS | cov90 | PIT KS p | width90 |
|---|---:|---:|---:|---:|
| combo_raw (t5·σ_combo, s=1) | 0.025390 | 0.8987 | ~0 | 0.14235 |
| **combo_cal** | **0.025425** | **0.9005** | ~0 | 0.14365 |
| garch_recal | 0.025602 | 0.8909 | ~0 | 0.14598 |
| rv20_cal | 0.025994 | 0.8774 | ~0 | 0.14831 |

- CRPS par fold (combo / garch / rv20) : f1 0.019642/0.019779/0.019783, f2 0.029808/0.030115/
  0.030520, f3 0.027433/0.027624/0.027639, f4 0.022757/0.022901/0.022897, f5 0.027364/0.027474/
  0.027814 → **combo < garch < rv20 sur les 5 folds**. DM combo vs garch −9.79 (p 1.3e-22),
  vs rv20 −11.12 (p 9.8e-29). cov90 par fold 0.889–0.919. PIT : KS p ≈ 0 pour tous (échec
  documenté, accepté en 2.4).
- Enveloppe M/A sur l'échelle σ_combo (quantiles empiriques M/σ, A/σ de l'année précédente) :
  pinball M 0.006872 vs ATR-14 0.006894 (4/5 folds), pinball A 0.008700 vs 0.008850, joint 90/90
  **0.8055** (ATR-14 0.8106) ∈ [0.78, 0.84], joint 95/95 0.8839, r_h dans l'intervalle 90 %
  0.542.
- **G_dist PASS** (CRPS < GARCH recal, pinball M < ATR-14, joint 90/90 dans la bande) ; PIT
  rouvert comme échec mesuré.

## 7. Étape 2.5 — pipeline et gates

Commande unique (A→F) : `D:/SKULD/.venv/Scripts/python.exe scripts/v3_pipeline_a1.py`
(entraîne tout ~20 min) ; `--skip-train` réutilise `out/preds_v3_{rank,spec,dir}_s0` (évaluations
seules, ~10 min). Le run de référence a été fait avec `--skip-train` : les prédictions ont été
produites par les mêmes scripts, même seed. Sortie : `reports/v3_pipeline_a1.json`
(`meta.trials`, `gates`, `gates_summary`, `summary_table`, `diagnostics`).

| gate | critère | résultat | statut |
|---|---|---|---|
| G_data | 31 codes, dow ≤ 4, features finies ≥ 0.99 | 31 codes, 140 583 lignes, 0.99996, dow max 4 | PASS |
| G_rank | IC > baseline, IC t > 2, Sharpe > EW, α t > 2, folds 5/5, DSR ≥ 0.95, null p ≤ 0.05, ×2/×3 > 0 | lambdarank : 0/9 critères ; MSE : 4/9 (IC, IC t, ×2, ×3) ; fix300 : 2/9 | **FAIL** |
| G_spec | combinaison > global seul et > meilleur spécialisé seul (IC, Sharpe) ; poids stables | `specialists_pooled` et `combination_eq` PASS ; NNLS instable (0.83 > 0.50) | PASS (poids appris : non) |
| G_dir | AUC > 0.52, Brier skill > 0, ECE < 0.05 | 0.5289, +0.0031, 0.0168 | PASS marginal |
| G_dist | CRPS < GARCH recal, pinball M < ATR-14, joint 90/90 ∈ [0.78, 0.84] | 0.025425 < 0.025602 ; 0.006872 < 0.006894 ; 0.8055 | PASS |

Table unique de tous les scores évalués : `reports/v3_pipeline_a1.json` → `summary_table`
(colonne `dsr_counted` à N=13).

## 8. Critique systématique (grille METHODOLOGIE §5.2)

1. **Fuite ?** Non : features ≤ t (test de causalité phase 0), purge h=20 par actif sur chaque
   fold, early stopping sur les 15 % finaux **de dates** du train purgé (découpe disjointe en
   dates), calibration ν/s et enveloppe sur l'année **précédente** uniquement, seuils de
   combinaison appris sur blocs internes purgés. Le score `p_cal` de 2.3 utilise le fit Platt sur
   la validation interne (hors tranche fit) ; il n'y a pas de recalage sur le test.
2. **Évaluation ?** Coûts réels ? Non — proxy Dukascopy pré-2017 sans financement (limite connue,
   étape 4.2). Oui pour : benchmark EW même période, bêta/alpha HAC, DSR à N=13, null 100 tirages,
   stress ×2/×3, folds v3, IC HAC.
3. **Donnée ?** 31 codes, 140 583 lignes, 0 doublon, dow ≤ 4, couverture ≥ 0.968 (phase 0) ;
   attention : avant 2012 le cross-section est réduit (FX + métaux), CHI 2017-07, US2000 2018,
   XPT 2021 → les fenêtres d'entraînement sont dominées par un panel incomplet (explique en
   partie l'IC OOF ≈ 0 avant 2017).
4. **Cible ?** `z_h20_cs` (rang CS de rendement z-standardisé h=20, close→close) ; le portefeuille
   trade le rendement simple de période (corrélation 0.9999 avec `r_h20`). Le label est global
   (toutes classes) en 2.1 et 2.2 ; les spécialisés apprennent la même cible sur un sous-panel.
5. **Modèle ?** Hyperparamètres hérités de la phase 2 (`run_heads.py`), non retunés ;
   un seul seed ; early stopping très tôt (2–34 arbres) sur le ranker ; `min_child_samples=200`
   et `code` catégoriel ; pas de recherche d'hyperparamètres (donc pas d'essais cachés).
6. **Économie ?** Le meilleur score (`specialists_pooled`) : Sharpe 0.760 (IC95 bootstrap
   0.363–1.395), rendement annuel 6.1 %, vol 8.3 %, maxDD −15.0 %, turnover 1.22, coûts ×2 0.710 /
   ×3 0.660, bêta 0.447, α t 1.67 (non significatif à 5 %), Sharpe couvert roulant 0.222, DSR 0.715
   < 0.95, null p 0.010 → **pas retenu** comme stratégie ; les autres scores ne battent pas l'EW.

## 9. Limites

- 128 périodes seulement, 4 noms par jambe (q=0.15 sur 31) → forte variance ; DSR à N=13 ; un
  seul seed ; pas de SPA/RC ni de sensibilité q/hl (étape 4.1).
- Coûts optimistes (spread proxy, financement 0) ; exécution au close supposée.
- Le stacking OOF est estimé sur 2003-2016 où l'IC est ≈ 0 (panel incomplet avant 2012) : les
  poids appris ne sont pas identifiables. Un stacking sur fenêtre glissante 2017+ serait à
  tester (hors brief).
- La variante fix300 et l'évaluation du poolé ont été ajoutées après diagnostic (défini sur la
  validation pour fix300 ; suggéré par l'IC diagnostique par classe pour le poolé) : comptées.
- Un design de combinaison (ridge non contraint sur z, OOF) a été évalué sur f1 seul, trouvé
  instable (poids global négatif) et écarté avant l'évaluation complète : compté par prudence ;
  transcription dans `reports/exp_v3_specialists_rejected_ridge_z_f1.json`.

## 10. Essais comptés (à reporter dans `docs/TRIALS_V3.md`)

N = 13 essais pour l'approche A1 (références non comptées : baselines naïves, σ_combo, EW, GARCH
recal, rv20).

| # | id | étape | description | résultat clé |
|---:|---|---|---|---|
| 1 | `rank/lambdarank_h20` | 2.1 | LGBMRanker lambdarank K=5 ndcg@10 early stop, h=20 | SR −0.250, IC −0.012 |
| 2 | `rank/mse_control_h20` | 2.1 | LGBMRegressor MSE sur z_h20_cs | SR 0.226, IC +0.0455 |
| 3 | `rank/lambdarank_h20_fix300` | 2.1 | même ranker, 300 arbres fixes, sans early stopping | SR 0.318, IC +0.0143 |
| 4 | `spec/fx_h20` | 2.2 | LGBMRegressor sur les lignes fx (12 noms) | SR 0.146, IC 0.0146 |
| 5 | `spec/index_h20` | 2.2 | LGBMRegressor sur les lignes index (12 noms) | SR 0.282, IC 0.0853 |
| 6 | `spec/metal_h20` | 2.2 | LGBMRegressor sur les lignes metal (7 noms) | SR −0.032, IC 0.0661 |
| 7 | `spec/pooled_h20` | 2.2 | moyenne d'experts : chaque actif noté par son spécialiste | SR 0.760, IC 0.0789 |
| 8 | `spec/combination_eq_h20` | 2.2 | G + S_cls (rangs égaux) | SR 0.573, IC 0.0589 |
| 9 | `spec/combination_nnls_h20` | 2.2 | NNLS sur OOF des rangs (G, S_cls) | SR 0.180, IC 0.0455 |
| 10 | `spec/combination_ridge_z_f1_smoke` | 2.2 | ridge non contraint sur z, OOF, évalué sur f1 seul puis écarté | instable (poids global négatif) |
| 11 | `dir/binary_h20` | 2.3 | LGBMClassifier signe(r_h20), Platt, règle p−0.5 | AUC 0.5289, Brier skill +0.0031, SR 0.392 |
| 12 | `dist/t_nu_s_sigma_combo_rf_h20` | 2.4 | t(ν)·s·σ_combo roll-forward | CRPS 0.025425 vs garch 0.025602 |
| 13 | `dist/envelope_M_A_sigma_combo_rf_h20` | 2.4 | quantiles empiriques M/σ, A/σ roll-forward | pinball M 0.006872 vs ATR-14 0.006894 |

Cumul proposé : N_v3 = 13 (après validation par l'orchestrateur). Tous les DSR de ce rapport
sont calculés à N=13 (`dsr_counted`).

## 11. Fichiers

- `scripts/v3a1_common.py` — panneau v3, X, labels, split par dates, harnais (portefeuille, IC,
  coûts ×2/×3, null 100).
- `scripts/exp_v3_rank.py`, `scripts/exp_v3_specialists.py`, `scripts/exp_v3_dir.py`,
  `scripts/exp_v3_dist.py`, `scripts/v3_pipeline_a1.py`.
- `reports/exp_v3_rank.json`, `reports/exp_v3_specialists.json`, `reports/exp_v3_dir.json`,
  `reports/exp_v3_dist.json`, `reports/v3_pipeline_a1.json`.
- `docs/EXP_V3_RANK.md`, ce document, `docs/briefs/v3_a1_STATUS.md`.
- Prédictions (gitignorées) : `out/preds_v3_rank_s0/h20/*.parquet`,
  `out/preds_v3_spec_s0/h20/*.parquet`, `out/preds_v3_dir_s0/h20/*.parquet`.
