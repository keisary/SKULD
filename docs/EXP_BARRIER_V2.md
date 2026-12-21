# Module D (vague D1) — course de barrières, temps de touche, règle à sortie barrière (wt/exp-barrier)

État : branche `wt/exp-barrier` (depuis phase2). Code : `src/skuld/barriers.py` (+6 tests
`tests/test_barriers.py`), `scripts/exp_barrier.py`. Rapport : `reports/exp_barrier_v2.json`.
N compté après ce lot : **187** (183 + 4 nouveaux essais déclarés dans `docs/TRIALS.md`).

## 1. Labels (`skuld.barriers.barrier_race_labels`)

Barrières `upper/lower = close_t·exp(±b)`, `b = max(k·σ_t·√h, cost_floor)` avec σ_t = rv_20 causal
et `cost_floor` = demi-spread médian pré-2016 par instrument (log). Scan j=1..h : premier toucher
→ `side` ∈ {+1 haut, −1 bas, 0 aucun, −2 ambigu même barre}, `tau` = j (temps de touche, 0 si
aucun toucher), payoffs de sortie barrière `br_long`, `br_short` (sortie au premier toucher, sinon
clôture à T+h ; ambigu = barrière adverse, conservateur). **Cohérence avec les labels `tb_h{h}` de
la phase 1 : 99.92 %** (h5, différences = précision flottante des bornes).

## 2. Probabilité de course (P(haut touché avant bas) | course décidée) — depuis les probas TB existantes

P(up) = p_bull / (p_bull + p_bear), évaluée sur `side ∈ {±1}` (48.9 % des lignes h5, 49.4 % h20) :

| h | n décidé | base up | log-loss | base | AUC | Brier skill | ECE |
|---|---|---:|---:|---:|---:|---:|---:|
| 5 | 112 671 | 0.512 | 0.6948 | 0.6929 | 0.5338 | **−0.0035** | 0.032 |
| 20 | 113 895 | 0.521 | 0.6948 | 0.6923 | 0.5302 | **−0.0047** | 0.030 |

- Le classement est à peine informatif (AUC ~0.53, comme la direction absolue), et les probabilités
  sont **surconfiantes** (bin 6 : 0.63 prédit vs 0.57 réalisé ; bin 7 : 0.73 vs 0.57) → Brier
  légèrement négatif. Multiclasse : 1.0503 vs 1.0950 prior (h5) ; 1.0657 vs 1.0960 (h20).
- → **à recalibrer** (shrinkage vers la base / isotonic roll-forward) avant tout usage comme
  probabilité ; en l'état c'est un score de classement, pas une probabilité fiable.

## 3. Temps de touche τ

| h | moyenne τ | médiane | P(τ≤1) | P(τ≤2) | MAE modèle Huber | MAE const | skill |
|---|---:|---:|---:|---:|---:|---:|---:|
| 5 | 2.82 | 3 | 0.18 | 0.45 | 1.070 | 1.108 | **+3.5 %** |
| 20 | 9.86 | 9 | 0.015 | 0.05 | 4.283 | 4.393 | **+2.5 %** |

Modèle LightGBM Huber sur les lignes décidées, folds purgés, features 42+CS+cls. Signal faible mais
positif : τ est légèrement prévisible (le temps de touche n'est pas qu'un tirage uniforme 1..h).

## 4. Décision : règle à sortie barrière (score = p_bull − p_bear, poids projetés β+classes, coûts)

| h | P&L | Sharpe | t_hac | ann. | maxDD | turnover | DSR@187 | folds |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 5 | **sortie barrière** | **+0.79** | +2.85 | +1.62 % | −3.0 % | 1.14 | 0.47 | 0.41 / 0.45 / 0.75 / 1.40 / 0.96 |
| 5 | close-à-close (mêmes poids) | +0.28 | +0.99 | +0.48 % | −4.1 % | 1.14 | 0.03 | 0.69 / −0.20 / −0.11 / 0.71 / 0.23 |
| 20 | sortie barrière | +0.57 | +1.53 | +1.24 % | −4.8 % | 1.24 | 0.22 | −0.57 / 0.32 / 0.95 / 0.80 / 1.68 |
| 20 | close-à-close | **+1.08** | +4.76 | +1.92 % | −1.8 % | 1.23 | 0.82 | 1.24 / 0.12 / 1.52 / 1.24 / 1.10 |
| 5 | règle TS θ=0.1 (eq. poids) | +0.51 | – | – | – | – | – | – |
| 5 | règle TS θ=0.2 | +0.92 | – | – | – | – | – | – |
| 20 | règle TS θ=0.1 | +0.02 | – | – | – | – | – | – |

- La sortie barrière **améliore le P&L du score à h=5** (0.79 vs 0.28) mais **le dégrade à h=20**
  (0.57 vs 1.08) : à h=20 la position coupée au premier toucher perd la continuation favorable.
- Aucun passage du critère (alpha t>2 & Sharpe couvert>0.5) ; le score TB reste sous le score CS
  de la vague C (P1 1.68). La règle TS n'apporte rien.

## 5. Verdict et suite

- **Labels et payoffs barrière : opérationnels** (cohérents avec tb, testés).
- **Probabilité de course : non calibrée, AUC ~0.53** → à recalibrer (shrinkage/isotonic) ;
  n'améliore pas le plafond directionnel connu.
- **τ : faiblement prévisible** (+2.5–3.5 % MAE) — utilisable comme information secondaire.
- **Prochaine étape (backlog)** : (2) module A volatilité HAR-RV + GJR ; (3) CS heads seed 1 +
  ensemble ; (4) pipeline skuld_v3 ; (5) SPA/slippage ; puis re-test d'un score de course recalibré
  en score de portefeuille (à ce moment seulement, avec N mis à jour).

Commandes : `python scripts/exp_barrier.py --root D:/SKULD --horizons 5 20`
· `pytest tests -q -p no:warnings` (184 tests) · N=187 dans `docs/TRIALS.md`.
