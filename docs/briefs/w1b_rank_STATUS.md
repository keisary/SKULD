# Brief — W1b : objectif ranking (lambdarank) pour le score cross-sectionnel CS

Branche/worktree : `wt/w1b-rank` (`D:/SKULD_wt/w1b-rank`), depuis phase2 `20cd525`.
Objet : entraîner la tête CS avec un OBJECTIF DE RANKING (LightGBM lambdarank, groupes = dates,
labels = quantiles par date de `z_h{h}_cs`, K=5) au lieu de la régression, et comparer sur
IC journalier + portefeuille P1 (`proj_beta_cls`, q=0.15, univers 59, EMA 5, h5/h20)
vs la tête GBM régression (IC 0.0397/0.0507, Sharpe P1 1.676 h5). 1 essai compté → N 192 → 193.

## État

| étape | état | détail |
|---|---|---|
| 0. lecture code/données | FAIT | `run_heads.py --only-cs`, `exp_cs_seed1.py` (Harness), `exp_ridge_cs.py` (schéma W1a), `features_cs.py`, `models/common.py` (make_X), `splits.py`, `docs/EXP_RIDGE_CS.md`, `docs/TRIALS.md` |
| 1. `scripts/exp_rank_cs.py` (lambdarank K=5, groupes dates, PARAMS run_heads, ES ndcg@10 sur inner_val_split) → preds `out/preds_rank/1d/h{h}/f{k}_s0.parquet` | FAIT (script écrit) — entraînement 5 folds × h∈{5,20} EN COURS | commande : `D:/SKULD/.venv/Scripts/python.exe scripts/exp_rank_cs.py --root D:/SKULD` (reprise fold par fold : `--folds f3 f4 f5 --horizons 5 20` puis `--skip-train`) |
| 2. évaluation : (a) IC journalier mu_rank vs r_h (evalp.ic_daily, HAC h-1) comparé au GBM ; (b) P1_rank via Harness exp_cs_seed1 (Sharpe, t_hac, alpha t, couvert roulant, DSR@193, folds, turnover) | EN COURS | `--skip-train` réévalue sans réentraîner |
| 3. `reports/exp_rank_cs.json`, `docs/EXP_RANK_CS.md` (≤60 lignes), `docs/TRIALS.md` (N 192→193) | À FAIRE | |
| 4. tests (`-m pytest tests -q -p no:warnings`) + commits atomiques | À FAIRE | |

## Commande pour reprendre

```bash
cd D:/SKULD_wt/w1b-rank
D:/SKULD/.venv/Scripts/python.exe scripts/exp_rank_cs.py --root D:/SKULD            # tout
D:/SKULD/.venv/Scripts/python.exe scripts/exp_rank_cs.py --root D:/SKULD --folds f2 f3 f4 f5 --horizons 5 20  # folds manquants
D:/SKULD/.venv/Scripts/python.exe scripts/exp_rank_cs.py --root D:/SKULD --skip-train  # ré-évaluer (IC + P1) sans réentraîner
D:/SKULD/.venv/Scripts/python.exe -m pytest tests -q -p no:warnings
```

Prédictons écrites dans `out/preds_rank/1d/h{h}/f{k}_s0.parquet` (ts, code, cls, ix, r_h, z_h_cs,
scale, mu_rank) — `out/` jamais commité.
