# SKULD v3 — Phase 2.1 : tête de rang h=20 (LightGBM lambdarank + contrôle MSE)

Code : `scripts/exp_v3_rank.py` (+ helpers `scripts/v3a1_common.py`) — sortie :
`reports/exp_v3_rank.json` — prédictions : `out/preds_v3_rank_s0/h20/f{1..5}_s0.parquet`
(colonnes `mu_rank`, `mu_rank300`, `mu_mse`). Travail dans le worktree `wt/v3-a1` (branche
`wt/v3-a1`, issue de main `4c91fcb`). DSR rapporté à **N = 13** (comptage final de l'approche A1,
voir `docs/EXP_V3_APPROACH1.md` § Essais comptés ; le JSON de 2.1 porte ce N).

## Dispositif

- Panel `data/panel_v3/1d` (31 codes, 140 583 lignes, 6 163 dates), `ix = groupby(code).cumcount()`,
  folds `FOLDS_1D_V3` (f1 2017-18 … f5 2025-26), purge h=20 via `skuld.splits.split_panel`
  (129 dates de rebalancement dans 2017-2026 : 26/26/26/26/25).
- **Cible** : quantiles K=5 par date de `z_h20_cs = z_h20 − moyenne par date` → labels entiers 0..4
  (plus haut = meilleur), `rank(method='first')`.
- **X** : 54 `FEATURES_V3` (float32) + `code`, `cls` catégoriels (catégories fixées `CODES_V3`,
  `CLASSES_V3`).
- **Modèle** : `LGBMRanker(objective='lambdarank')`, hyperparamètres de la tête CS phase 2
  (`num_leaves=63, lr=0.05, n_estimators=600, min_child_samples=200, subsample=0.8/freq=1,
  colsample_bytree=0.8, reg_lambda=1`), `group` = effectifs par date (lignes triées (ts, code)),
  early stopping 50 tours sur `ndcg@10` dans les 15 % finaux de dates du train purgé (découpe
  fit/val disjointe en dates).
- **Contrôle** : `LGBMRegressor` MSE sur `z_h20_cs`, même X / mêmes folds / même early stopping (l2).
- **Variante diagnostique** (`fix300`) : même ranker, 300 arbres fixes, **sans** early stopping.
  Choix fondé sur la validation interne uniquement : l'IC journalier de validation du ranker croît
  avec le nombre d'itérations (0.02 → 0.05) alors que l'early stopping ndcg@10 sélectionne 2..34
  arbres (ndcg@10 plat 0.43–0.48). Essai compté.
- **Harnais** : `evalp.FOLD_BOUNDS = FOLD_BOUNDS_V3`, score = prédiction brute, `scale =
  rv_20·√20`, `run_cs_portfolio(q=0.15, invvol, spreads_v3, min_names=10)`, `summarize(h=20)`,
  `regression_diagnostics` vs EW, IC journalier (Spearman, HAC lag 19), coûts ×2/×3, null
  permutation 100 tirages (score mélangé par date, mêmes poids/coûts).

## Fits (reports/exp_v3_rank.json → `fits`)

| fold | it. ranker | ndcg@10 val | it. MSE | l2 val | n train | n test |
|---|---:|---:|---:|---:|---:|---:|
| f1 | 31 | 0.4676 | 3 | 1.161 | 61 075 | 14 963 |
| f2 | 34 | 0.4803 | 8 | 1.083 | 75 958 | 15 600 |
| f3 | 20 | 0.4515 | 1 | 1.180 | 91 558 | 15 825 |
| f4 | 4 | 0.4410 | 1 | 1.223 | 107 343 | 16 097 |
| f5 | 2 | 0.4320 | 15 | 1.031 | 123 440 | 15 757 |

## Résultats sur le harnais (128 périodes, 2017-2026)

| tête | Sharpe | t_hac | α t vs EW | β | IC jour. (t) | DSR@13 | null p | turnover | folds (f1..f5) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| lambdarank (ES ndcg@10) | −0.250 | −0.65 | −0.07 | −0.18 | −0.0120 (−0.66) | 0.008 | 0.713 | 1.28 | +0.93/+0.19/−2.24/+0.62/−1.14 |
| **contrôle MSE** | **+0.226** | **+1.13** | **−0.12** | +0.29 | **+0.0455 (+2.58)** | 0.185 | 0.168 | 1.36 | +1.30/−0.02/+0.44/+0.67/−0.55 |
| variante fix300 | +0.318 | +0.93 | +1.37 | −0.35 | +0.0143 (+0.48) | 0.204 | 0.119 | 1.43 | +0.97/+0.69/−1.59/+1.65/−0.37 |

Référence EW long **sur la même période** (128 périodes, 2017-2026) : **Sharpe 0.646, t 2.74**
(`bench_same_period` dans le JSON) — le seuil EW 0.494 (t 2.62) de `baselines_v3.json` porte sur
307 périodes (2003-2026) et n'est pas la bonne comparaison pour un score disponible seulement
2017+.

Coûts : MSE ×2 0.178 / ×3 0.130 ; lambdarank ×2 −0.326 / ×3 −0.403 ; fix300 ×2/×3 positifs
(détail `eval.*.costs`).

IC par fold (lambdarank) : f1 +0.020, f2 +0.028, f3 −0.087, f4 +0.031, f5 −0.054 ; (MSE) :
f1 +0.061, f2 +0.044, f3 +0.011, f4 +0.082, f5 +0.028 (5/5 folds positifs). IC max des baselines
naïves aux mêmes dates (`reports/v3_pipeline_a1.json` → `diagnostics.baseline_ic_same_dates`) :
momentum 12-1 0.0425 (t 1.92), meanrev5 −0.0158, trend −0.0149, lowvol −0.0913.

## Diagnostic de l'échec du lambdarank

1. **Early stopping sur ndcg@10 instable** : 2 à 34 arbres retenus sur 600. Le ndcg@10 de
   validation est plat (0.43–0.48) ; les écarts entre itérations sont du bruit.
2. **IC de validation positif mais faible** (0.01–0.05 selon les itérations, mesure sur la tranche
   de validation interne) et **ne se transporte pas** hors échantillon : IC test −0.012 en moyenne,
   avec deux folds très négatifs (f3 −0.087, f5 −0.054).
3. **La variante fix300** (300 arbres, sans early stopping) améliore le portefeuille
   (SR 0.318, α t 1.37) mais l'IC reste ~0 (0.014, t 0.48) → l'objectif de ranking ne produit pas
   de signal cross-sectionnel exploitable sur ce panel, contrairement à la régression MSE.
4. Cause probable : 31 noms par date, K=5 → ~6 noms par classe de label ; les paires
   lambdarank sur 31 noms sont bruitées, et `code` catégoriel + `min_child_samples=200` laissent
   peu de marge ; le protocole (early stopping ndcg@10 sur 15 % de dates) amplifie l'instabilité.
   (En phase 2, le ranker était utilisé dans un score composite h5+h20 lissé EMA, pas seul en h20.)

## Verdict 2.1

- **Critère G_rank : FAIL pour les trois têtes.** Aucune ne passe α t > 2, DSR ≥ 0.95, folds 5/5,
  null p ≤ 0.05 ni Sharpe > EW même période.
  - lambdarank : échec net (tous les critères faux).
  - MSE : remplit IC > baseline (0.0455 > 0.0425), IC t > 2, coûts ×2/×3 > 0 ; échoue Sharpe
    (0.226 < 0.646), α t (−0.12), folds (3/5), DSR (0.185), null (p 0.168).
  - fix300 : remplit coûts ×2/×3 > 0 ; échoue le reste.
- **Lecture** : l'IC positif du contrôle MSE (0.0455, t 2.58, 5/5 folds positifs) ne se convertit
  pas en P&L à q=0.15/invvol sur 31 noms (4 noms par jambe) en 128 périodes ; le portefeuille
  a un bêta 0.29 au panier et pas d'alpha. La tête de rang lambdarank, cœur prescrit de
  l'approche A1, **échoue** sur le panel v3 (2017-2026, h=20).

## Limites

- 128 périodes seulement (2017-2026), 31 noms, 4 noms par jambe → forte variance du Sharpe ;
  DSR à N=13 ; un seul seed (0).
- Coûts = proxy Dukascopy pré-2017, sans financement overnight (optimistes, cf. revue P0/P1).
- Un seul horizon (h=20), pas de score composite h5+h20 ni de lissage EMA (hors brief 2.1).
- IC calculé sur le label `r_h20` aux dates de rebalancement (identique au rendement de période
  `period_returns` à 0.9999 près).
