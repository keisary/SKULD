# Brief — worktree wt/eval-fix : harnais d'évaluation corrigé (SKULD phase 2)

## Contexte
Projet SKULD (`D:/SKULD`, phase 1 gelée sur `main`, branche d'intégration `phase2`). Problème confirmé :
le portefeuille cross-sectionnel de phase 1 (`scripts/final_strategy.py`) tire ses dates de rebalance de
`dates[::5]` sur le calendrier civil fusionné (24 % de dates = week-end, crypto seulement) → l'écart en
barres entre deux rebalances n'est pas 5 (55 % < 5, 32 % > 5, max 15 pour FX/indices) → rendements
`r_h5` chevauchants/troués, Sharpe 1.12 non fiable (voir `docs/PHASE2_PLAN.md` §1 et
`scripts/audit_rebalance_grid.py` pour la mesure).

## Ta zone de travail (worktree)
`D:/SKULD_wt/eval-fix` (branche git `wt/eval-fix`). Tu travailles UNIQUEMENT ici, tu commites ici
(commits atomiques, messages clairs), tu ne pousses pas, tu ne touches pas `D:/SKULD` en écriture.
Lectures seules des données/prédictions partagées : `D:/SKULD/data`, `D:/SKULD/out/preds` (gitignored).

Environnement : Windows + bash (git-bash). Python = `D:/SKULD/.venv/Scripts/python.exe`. **Interdit**
`python -c` et heredocs (bloqués) : écris des scripts `.py` et lance-les par leur chemin.
Tests : `D:/SKULD/.venv/Scripts/python.exe -m pytest tests -q -o addopts="--import-mode=importlib"`.

## À livrer (dans le worktree, sur branche wt/eval-fix)

### 1. `src/skuld/evalp.py` — harnais d'évaluation propre, sans chevauchement
Fonctions (noms libres mais documentés) :
- `weekday_dates(ts_sorted) -> ndarray` : dates lun–ven uniques du calendrier (Timestamp UTC, triées).
- `rebalance_dates(dates, h) -> ndarray` : `dates[::h]` sur CE calendrier de jours ouvrés uniquement.
- `period_returns(panel_dir, codes, reb_dates) -> DataFrame[code, ts, next_ts, ret]` :
  pour chaque instrument et chaque date de rebalance `t`, `ret = log(C_{next}/C_t)` calculé sur les
  **clôtures réelles** (colonnes `close` du panneau `D:/SKULD/data/panel/1d/{code}.parquet`, colonnes
  `ts`,`close`), où `next` = date de rebalance suivante ; si l'instrument n'a pas de barre à `t`/`next`
  (férié, marché fermé), utiliser la dernière clôture ≤ cette date (reporting `asof`), jamais la
  suivante. Périodes **disjointes** : `next_ts` d'une période = `ts` de la suivante ; pas de recouvrement.
  Retourne aussi `ret_simple = expm1(ret)` pour le P&L.
- `rank_score(pred_df, col, h)` : score = rang percentile cross-sectionnel par `ts` − 0.5 ; EMA par
  instrument (halflife en jours) gérée par l'appelant.
- `run_cs_portfolio(scores, period_returns, ...)` : construit le portefeuille (top/bottom q, inv-vol via
  `scale`, dollar-neutre, poids somme 0), turnover = Σ|Δw| par instrument, coût = turnover × 0.5 ×
  spread_bps × 1e-4 (avec `cost_mult` pour stress tests), P&L période = Σ w_i · ret_simple_i − coût.
  Retourne Series de P&L par date de rebalance + stats : n_periods, Sharpe annualisé (ppy = 252/h),
  t-stat (HAC Newey-West lag h−1 conseillé), ann_ret (composé simple), ann_vol, maxDD, turnover moyen,
  PSR, DSR(n_trials), CI bootstrap par blocs (bloc = 13), sharpe par fold (f1..f5 : mapping date→fold :
  f1 2016-2017, f2 2018-2019, f3 2020-2021, f4 2022-2023, f5 2024-2026), rendement par année.
- `permutation_null(...)` : n permutations des scores dans chaque date (mêmes poids/frais) → distribution.
- `ic_daily(score, ret, dates=None)` : IC de rang quotidien moyen avec t-stat HAC (lag h−1).

### 2. `scripts/eval_clean.py` — application au protocole de phase 1
- CLI : `--seeds 0 1 --h 5 --q 0.15 --hl 5 --cost-mult 1.0 --spread-filter 15 --classes fx fx_cross index crypto`.
- Charge les prédictions phase 1 (`D:/SKULD/out/preds/1d/h{5,20}/f*_s{seed}.parquet`), calcule le score
  (moyenne des rangs cross-sectionnels de `mu_z` h=5 & h=20, EMA 5 jours), applique le harnais corrigé.
- Filtre spread : utilise `D:/SKULD/data/spreads.csv` (col `spread_bps_med`) — et prévois
  `--spread-file` pour un filtre pré-test (un fichier `spreads_pre2016.csv` sera fourni par l'orchestrateur).
- Écrit `reports/eval_clean_1d.json` + affiche un tableau lisible : Sharpe, t, ann, vol, maxDD,
  turnover, PSR, DSR15/30/50, folds, années, null.
- Compare explicitement, dans le JSON, l'ancien calcul (grille civile, `final_strategy.py`) et le
  calcul corrigé → mesurer l'ampleur du biais.

### 3. `tests/test_evalp.py`
Tests unitaires sur un panneau jouet (quelques instruments × 40 jours ouvrés + week-ends crypto) :
- périodes disjointes par instrument (next_ts(k) == ts(k+1), aucun recouvrement) ;
- ret recalculé = log(C_next/C_t) exact sur un exemple à la main ;
- asof : jour férié → dernière clôture ≤ date ;
- turnover/coût : portefeuille identique d'une période à l'autre → turnover 0 ;
- P&L = Σ w·ret_simple − coût sur un exemple jouet calculé à la main ;
- cost_mult=2 ⇒ coût doublé ;
- ranks : rang percentile exact ; IC d'une relation parfaite = 1.

### 4. Rapport `_scratch/agents/wt_evalfix_report.md`
≤ 300 mots : fichiers, commandes, sorties brutes (chiffres corrigés vs anciens), difficultés.

## Contraintes
- Ne modifie pas `scripts/final_strategy.py` (gardé pour comparaison) ; n'ajoute pas de dépendances.
- Style : pandas/numpy purs, docstrings, pas de `python -c`.
- Commits atomiques dans le worktree (ex. `feat(evalp): ...`, `test(evalp): ...`, `chore(eval): ...`),
  branche `wt/eval-fix`, ne pas merge toi-même.
- Si les prédictions ou données te manquent, écris-le dans le rapport.
