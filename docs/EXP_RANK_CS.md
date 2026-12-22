# W1b — objectif de ranking (LightGBM lambdarank) pour le score cross-sectionnel CS (wt/w1b-rank)

Branche `wt/w1b-rank` (depuis phase2 `20cd525`), mergée. Code : `scripts/exp_rank_cs.py`.
Rapport : `reports/exp_rank_cs.json`. **N=196** (essai P1_rank h5 compté après W5a — `docs/TRIALS.md` ; le JSON a été calculé avec N=193, DSR 1.000).

## Dispositif

- Même panel, mêmes folds purgés, mêmes features (`make_X` : FEATURE_COLS + CS_FEATURES +
  catégorielles code/cls) que la tête CS de `run_heads.py --only-cs`, h5 et h20.
- **Cible de ranking** : pour chaque date, `z_h{h}_cs` discrétisé en K=5 quantiles cross-sectionnels
  (entiers 0..4, higher = meilleur) ; **LightGBM LGBMRanker, objective `lambdarank`, `group` =
  effectifs par date** ; mêmes hyperparamètres que la tête CS ; early stopping ndcg@10 sur la
  validation interne (15 % fin du train) ; fit sur la tranche fit seulement.
- Évaluation : IC journalier vs le GBM de régression (même lignes) ; portefeuille P1 (score composite
  0.5·(rang préd h5 + rang préd h20) par date + EMA_5 par code, `proj_beta_cls`, q=0.15, univers 59,
  coûts ×1) via le Harness de `exp_cs_seed1.py`. Réplication P1 CS de référence : 1.676 ✓ (dans le
  JSON).

## Résultats

| mesure | P1_rank h5 | P1 CS (réf.) h5 | P1_rank h20 | P1 CS (réf.) h20 |
|---|---:|---:|---:|---:|
| IC journalier (score composite) | 0.0409 | 0.0620 | 0.0591 | 0.0964 |
| IC journalier (tête brute) | 0.0387 (t 6.93) | 0.0397 (t 6.12) | 0.0492 (t 4.48) | 0.0507 (t 4.82) |
| **Sharpe** | **2.288** | 1.676 | **1.658** | 1.374 |
| t_hac | 6.44 | 4.73 | 6.82 | 6.48 |
| alpha t | **6.26** | 4.64 | 6.35 | 5.92 |
| Sharpe couvert roulant | **2.291** | 1.692 | 1.584 | 1.771 |
| turnover | **0.31** | 0.50 | 0.59 | 0.93 |
| rendement annuel | +3.55 % | +3.28 % | +3.89 % | +3.37 % |
| maxDD | −1.45 % | −2.48 % | −1.01 % | −2.06 % |
| DSR (N=193 dans le JSON ; 196 registre) | **1.000** | – | – | – |
| folds (5) | 0.90 / 1.23 / 2.73 / 3.34 / 2.94 | 0.62 / 0.27 / 2.46 / 2.20 / 2.42 | 1.44 / 1.67 / 1.86 / 1.90 / 1.90 | 0.33 / 1.16 / 1.41 / 1.93 / 2.00 |

## Lecture

- L'IC **moyen** du score composite est plus bas (0.0409 vs 0.0620) mais le portefeuille monte
  fortement : **Sharpe 2.288 (h5) et 1.658 (h20)** contre 1.676 / 1.374, avec **turnover −38 %**
  (0.31 vs 0.50) et un maxDD divisé par ~1.7. Les 5 folds progressent (0.90 / 1.23 / 2.73 / 3.34 /
  2.94). Interprétation : l'objectif ranking optimise l'ordre des rangs **extrêmes** (les noms
  sélectionnés à q=0.15), pendant que le MSE dilue l'effort sur tout le cross-section.
- alpha t 6.26, couvert 2.291, DSR 1.000 : **passe le critère** au sens pré-enregistré.
- **À consolider avant de le déclarer retenu** : coûts ×2/×3 (non faits ici), SPA, seed 1/ensemble,
  et vérification que le re-échantillonnage (early stopping ndcg@10 très tôt sur certains folds :
  best_it 2..148) ne rend pas le résultat fragile.

## Verdict

- **Positif** — tête CS entraînée au lambdarank = nouveau meilleur score CS (P1 2.288 h5).
  Le choix de l'objectif (ranking) est validé ; suite : V1 hystérésis sur ce score, coûts ×2/×3,
  seed 1 + ensemble.

Commande : `python scripts/exp_rank_cs.py --root D:/SKULD` (entraînement ~1,5 min) puis
`--skip-train` (évaluation ~1 min).
