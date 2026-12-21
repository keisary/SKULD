# Expérience direction v2 — prior de dérive, variante régularisée, cibles cross-sectionnelles (wt/exp-direction)

État : branche `wt/exp-direction` mergée dans `phase2` (4b582b6). Code : `scripts/run_heads.py`
(`--dir-variant {prod,reg,prior,offset}`, `--only-dir`, `--out-dir`, colonnes `p_dir_prior`,
`p_dir_offset`), `src/skuld/models/common.py` (prior π, offset logit, `drop_code`), `src/skuld/metrics.py`
(`roc_auc`), `scripts/eval_heads.py` (bloc direction : AUC, BSS, ECE, DM vs base ET vs prior ; bloc
`cs` : IC de rang quotidien HAC lag h−1), `scripts/exp_direction_v2.py` (agrégateur →
`reports/exp_direction_v2.json`). Runs : `out/preds_v2` (prod h1/5/20, reg h1, prior/offset h5/20),
seed 0, 5 folds.

## 1. Tableau des variantes (pooled 5 folds, OOS)

| h | variante | log-loss | Δ vs base | Δ vs prior | AUC | AUC base | AUC prior |
|---|---|---|---|---|---|---|---|
| 1 | ref (phase 1) | 0.69112 | +0.00187 | – | 0.5324 | 0.4990 | – |
| 1 | prod | 0.69112 | +0.00187 | +0.00151 | 0.5324 | 0.4990 | 0.5147 |
| 1 | **reg** (sans `code`, feuilles 15) | **0.69083** | **+0.00216** | +0.00180 | **0.5342** | 0.4990 | 0.5147 |
| 5 | ref | 0.69221 | +0.00039 | – | 0.5181 | 0.4979 | – |
| 5 | prod | 0.69221 | +0.00039 | −0.00103 | 0.5181 | 0.4979 | 0.5269 |
| 5 | **prior π** | **0.69118** | **+0.00142** | 0.00000 | **0.5269** | 0.4979 | 0.5269 |
| 5 | offset (w 0.5) | 0.69206 | +0.00054 | −0.00088 | 0.5231 | 0.4979 | 0.5269 |
| 20 | ref | 0.69206 | −0.00008 | – | 0.5224 | 0.4921 | – |
| 20 | prod | 0.69206 | −0.00008 | −0.00310 | 0.5224 | 0.4921 | 0.5354 |
| 20 | **prior π** | **0.68896** | **+0.00302** | 0.00000 | **0.5354** | 0.4921 | 0.5354 |
| 20 | offset (w 0.5) | 0.69088 | +0.00111 | −0.00191 | 0.5339 | 0.4921 | 0.5354 |

Lecture :
- **h=1** : la variante `reg` (LightGBM 15 feuilles, min_child 1000, lr 0.03, sans `code`) fait
  mieux que la tête prod de +0.00029 nat (log-loss 0.69083 vs 0.69112 ; AUC 0.5342 vs 0.5324) —
  confirme la recherche (le `code` était de la capacité brûlée). Petit gain, même ordre de grandeur.
- **h=5 et h=20** : le **prior de dérive par instrument** (π = taux de base du code lissé vers le
  global, k=1000, calculé sur le train purgé) **bat la tête conditionnelle** : −0.00103 nat à h5
  (0.69118 vs 0.69221) et −0.00310 à h20 (0.68896 vs 0.69206). L'offset (logit prod + 0.5·(logit π −
  logit base)) reste entre les deux : le conditionnel de la tête dégrade le prior.
- Le 🔺 `auc_base` ~0.49–0.50 est l'AUC du taux de base scalaire (constant par fold) : la comparaison
  pertinente est contre `auc_prior` (0.527/0.535).

## 2. Cibles cross-sectionnelles (prod, 5 folds, IC de rang quotidien vs z_h_cs, HAC lag h−1)

| h | score | IC pooled | t_hac | n | folds (IC) |
|---|---|---|---|---|---|
| 5 | mu_z_cs | +0.0362 | +5.71 | 3431 | +0.042 / +0.025 / +0.041 / +0.014 / +0.051 |
| 5 | p_dir_cs | +0.0377 | +5.53 | 3431 | +0.032 / +0.034 / +0.031 / +0.035 / +0.048 |
| 20 | mu_z_cs | +0.0476 | +4.59 | 3416 | +0.063 / +0.013 / +0.070 / +0.008 / +0.072 |
| 20 | p_dir_cs | +0.0518 | +4.41 | 3416 | +0.083 / +0.041 / +0.038 / +0.035 / +0.061 |

Tous les folds sont positifs ; l'information directionnelle exploitable est **relative** (rang),
pas absolue. Cohérent avec la recherche (IC 0.036–0.061) et avec le protocole économique CS.

## 3. Verdict

- **Direction absolue** : pas d'edge au-delà du prior de dérive. À h ≥ 5, la « tête » binaire doit
  céder la place au prior π (ou à un modèle qui ne fait que l'ajuster, ex. offset — mais il reste
  sous le prior). À h=1, garder la variante `reg` (gain marginal mais stable) ou la prod.
- **Direction relative (cross-sectionnelle)** : signal réel et stable (IC 0.036–0.052, t 4.4–5.7),
  c'est la seule formulation directionnelle qui porte de l'information.
- Limites : 1 seed, pas de correction de multiplicité sur ces variantes (à ajouter au comptage
  global) ; AUC 0.53 = plafond realistic (cf. `docs/research/direction.md`).

Commandes :
`run_heads.py --tf 1d --horizons 1 --dir-variant reg --only-dir --out-dir out/preds_v2/reg`
· `run_heads.py --tf 1d --horizons 5 20 --out-dir out/preds_v2` (prod, cibles CS)
· `run_heads.py --tf 1d --horizons 5 20 --dir-variant prior --only-dir --out-dir out/preds_v2/prior`
· `run_heads.py --tf 1d --horizons 5 20 --dir-variant offset --only-dir --out-dir out/preds_v2/offset`
· `exp_direction_v2.py --root out/preds_v2 --ref-dir D:/SKULD/out/preds` → `reports/exp_direction_v2.json`
· `pytest tests -q` (173 tests).
