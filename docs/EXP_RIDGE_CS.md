# W1a — baseline linéaire (ridge) pour le score cross-sectionnel CS (wt/w1-ridge)

Branche `wt/w1-ridge` (depuis phase2 `7c71b29`), mergée. Code : `scripts/exp_ridge_cs.py`.
Rapport : `reports/exp_ridge_cs.json`. **N=192** (191 + 1 essai : P1_ridge h5 — `docs/TRIALS.md`).

## Dispositif

- Cible identique à la tête CS du GBM : `z_h{h}_cs` (z-score forward démoyenné par date, définition
  de `run_heads.py --only-cs`), cible h5 et h20.
- X = 62 features (`FEATURE_COLS` + colonnes `cs_*`), sans `code` ni `cls` ; imputation médiane +
  standardisation ajustées sur le train ; ridge forme close ; alpha choisi sur la dernière tranche
  temporelle de 15 % du train purgé (grille log 1e-1 … 1e8), refit sur tout le train.
- Folds purgés `FOLDS['1d']`, prédictions OOS (non commitées : `out/preds_ridge/`), puis IC journalier
  et portefeuille P1 (score composite 0.5·(rang h5 + rang h20) par date + EMA_5, `proj_beta_cls`,
  q=0.15, univers 59 noms spread ≤15 bps) via le Harness de `exp_cs_seed1.py`.

## Résultats

| mesure | ridge h5 | GBM h5 | ridge h20 | GBM h20 |
|---|---:|---:|---:|---:|
| IC journalier moyen | **0.0005** | **0.0397** | **0.0059** | **0.0507** |
| t_hac de l'IC | 0.06 | 6.12 | 0.42 | 4.82 |
| dates où ridge bat GBM | 0.448 | – | 0.447 | – |
| Spearman préd. ridge vs GBM | 0.179 | – | 0.228 | – |

| portefeuille P1 | Sharpe | t_hac | alpha t | couvert roulant |
|---|---:|---:|---:|---:|
| P1_ridge h5 | **−0.044** | −0.15 | −0.32 | −0.148 |
| P1 ref CS (GBM) h5 | 1.676 | 4.73 | 4.64 | 1.692 |
| P1_ridge h20 | 0.234 | 1.06 | 1.51 | 0.404 |
| P1 ref CS (GBM) h20 | 1.374 | 6.48 | 5.92 | 1.771 |

## Verdict

- **Le ridge linéaire est nul** : IC ~0 (t 0.06 / 0.42), P1 Sharpe −0.04 (h5) / 0.23 (h20) contre
  1.68 / 1.37 pour le GBM. Le signal CS ne se laisse pas capter linéairement sur ces 62 features,
  et la corrélation des rangs ridge vs GBM est faible (0.18 / 0.23).
- Conséquence : **la tête GBM apporte un gain réel** (interactions/non-linéarités) ; la baseline
  linéaire ne remplace pas le GBM et ne sert qu'au contrôle. W1b (objectif ranking) garde tout son
  intérêt mais sans l'argument « le linéaire suffit ».

Commande : `python scripts/exp_ridge_cs.py --root D:/SKULD --horizons 5 20` (≈ 2,5 min).
