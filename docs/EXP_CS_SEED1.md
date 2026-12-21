# Réplication CS seed 1 + ensemble {0,1} (wt/exp-cs-seed1)

État : branche `wt/exp-cs-seed1`. Code : `scripts/exp_cs_seed1.py` (harnais `src/skuld/evalp.py`
réutilisé tel quel, poids via `exp_portfolio_v2.weights_projected`), `scripts/run_heads.py --only-cs`.
Rapport : `reports/exp_cs_seed1.json`. Preds CS seed 1 : `out/preds_v2_s1/1d/h{5,20}/f*_s1.parquet`
(5 folds, mêmes clés de lignes que le seed 0 — 230 563 lignes/seed ; entraînement ≈ 25 s/tâche).

## 1. Hypothèse

La vague C a fait passer P1 (score `cs` = ½(rang `mu_z_cs` h5 + h20), EMA 5 j, poids `proj_beta_cls`
q = 0.15) en seed 0 : Sharpe 1.676, alpha t 4.64, Sharpe couvert 1.692, DSR@183 0.999. Le score CS
n'existait qu'en seed 0. Question : **survit-il au seed 1, et l'ensemble {0,1} améliore-t-il ?**

## 2. Construction (strictement identique à `scripts/exp_portfolio_v2.py`)

- Têtes CS seed 1 : `run_heads.py --tf 1d --horizons 5 20 --seeds 1 --only-cs --workers 2 --n-jobs 4
  --out-dir out/preds_v2_s1` — mêmes cibles (`z_h{h}_cs` huber + quantiles, `dir_cs_h{h}` binaire),
  mêmes folds et hyperparamètres LightGBM ; seul le RNG change (le flag `--only-cs` est le seul
  changement de code, comportement par défaut inchangé, 189 tests OK).
- Score : `cs` = ½(rang `mu_z_cs` h5 + rang `mu_z_cs` h20) par date, EMA halflife 5 par code.
- **Ensemble {0,1}** : `raw_ens = ½(raw_s0 + raw_s1)` sur les rangs par date, puis EMA 5 (définition
  identique à l'ensemble v0 de `scripts/robustness_portfolio_v2.py`).
- Harnais : univers 59 noms (spread ≤ 15 bps, toutes classes), rendements de période disjoints,
  coûts demi-spread ×1, HAC lag h−1, bêta OLS 250 j, projection [1, β, classes], exposition brute 1.
- **2 essais comptés (N = 187 + 2 = 189)** : P1 seed 1 (h5), P1 ensemble (h5). h = 20, le seed 0
  (contrôle de réplication) et les contrôles v0 (P3 seed 1 / ensemble, déjà publiés dans
  `robustness_portfolio_v2.json`) ne sont pas recomptés.

## 3. Résultats (`reports/exp_cs_seed1.json`, coûts ×1, 571 périodes h5 / 142 h20)

| run | h | Sharpe | t_hac | bêta (t) | alpha t | Sh. couvert | DSR@189 | turn | IC | ann % | maxDD % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| P1_cs seed 0 (réplication, non compté) | 5 | +1.676 | +4.73 | −0.005 (−0.18) | +4.64 | +1.692 | 0.999@183 | 0.50 | +0.062 | +3.28 | −2.5 |
| **P1_cs seed 1** (essai 1) | 5 | **+1.397** | +4.09 | −0.010 (−0.40) | **+4.10** | +1.486 | **0.980** | 0.52 | +0.053 | +2.82 | −2.2 |
| **P1_cs ensemble {0,1}** (essai 2) | 5 | **+1.540** | +4.41 | −0.022 (−0.82) | **+4.46** | **+1.601** | **0.995** | 0.48 | +0.060 | +3.08 | −2.5 |
| P1_cs seed 0 (réplication) | 20 | +1.374 | +6.48 | −0.095 (−2.01) | +5.92 | +1.771 | – | 0.93 | +0.096 | +3.37 | −2.1 |
| P1_cs seed 1 | 20 | +1.168 | +5.91 | +0.025 (+0.47) | +5.19 | +1.245 | – | 0.97 | +0.074 | +3.29 | −2.2 |
| P1_cs ensemble {0,1} | 20 | +1.257 | +4.92 | −0.065 (−1.43) | +4.38 | +1.596 | – | 0.90 | +0.089 | +3.13 | −2.6 |
| P3_v0 seed 1 (contrôle) | 5 | +1.813 | +6.17 | +0.004 (+0.20) | +6.02 | +1.822 | – | 0.57 | +0.064 | +3.16 | −1.8 |
| P3_v0 ensemble {0,1} (contrôle) | 5 | +1.978 | +6.34 | −0.014 (−0.70) | +6.30 | +1.968 | – | 0.50 | +0.063 | +3.39 | −1.4 |

- Contrôle de réplication : le nouveau script redonne **exactement** les chiffres publiés — P1 seed 0
  (1.676 / 4.73 / 4.64 / couvert 1.692 / IC 0.062 / turn 0.50), P3 v0 seed 1 (1.813, t 6.17, alpha
  t 6.02) et ensemble v0 (1.978, t 6.34, alpha t 6.30, couvert 1.968) vs `robustness_portfolio_v2.json`.
- **P1 seed 1 passe le critère pré-enregistré** (alpha t 4.10 > 2, Sharpe couvert 1.486 > 0.5) ;
  l'ensemble {0,1} remonte (Sharpe 1.540, couvert 1.601) avec le turnover le plus bas (0.48).
- Folds h5 : seed 1 — 0.71 / 0.54 / 2.11 / 0.89 / 2.42 (5/5 positifs) ; ensemble — 0.35 / 0.28 /
  2.39 / 1.50 / 2.57 (5/5). Années : seed 1 positive 11/11 ; ensemble 10/11 (2017 −0.08 %).
- Accord inter-seeds (Spearman moyen par date des scores bruts, `seed_agreement` du JSON) : `cs` 0.71
  (p05 0.34), `v0` 0.66 — mêmes features/folds, seeds non indépendants.

## 4. Limites

- 2 seeds seulement, très corrélés (accord 0.66–0.71) : l'ensemble est un averaging de modèles
  similaires, pas une décorrélation réelle.
- h = 20 : l'ensemble (1.257) ne bat pas le seed 0 (1.374) — l'apport du seed 1 est surtout en h5.
- Null de permutation non rejoué pour seed 1 / ensemble (chiffre seed 0 : max −0.42 sur 100 tirages) ;
  pas de SPA/Reality Check. v0 (P3) reste le meilleur score (1.81–1.98) et reste corrélé à `cs`.

## 5. Verdict

**Le résultat P1 de la vague C se réplique en seed 1** (Sharpe 1.397, t_hac 4.09, alpha t 4.10,
Sharpe couvert 1.486, DSR@189 0.980, 5/5 folds positifs) et **l'ensemble seeds {0,1} consolide**
(Sharpe 1.540, alpha t 4.46, couvert 1.601, DSR 0.995, turnover 0.48). Le signal cross-sectionnel
n'est donc pas un artefact du RNG du seed 0 ; le score v0 reste supérieur en valeur absolue (1.813
seed 1, 1.978 ensemble — répliqués à l'identique).

Commandes :
`D:/SKULD/.venv/Scripts/python.exe scripts/run_heads.py --tf 1d --horizons 5 20 --seeds 1 --only-cs --workers 2 --n-jobs 4 --out-dir out/preds_v2_s1`
`D:/SKULD/.venv/Scripts/python.exe scripts/exp_cs_seed1.py` · `pytest tests -p no:warnings` (189 OK).
