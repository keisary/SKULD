# Brief — W1a : baseline linéaire ridge pour le score cross-sectionnel CS

Branche/worktree : `wt/w1-ridge` (`D:/SKULD_wt/w1-ridge`), depuis `phase2` (7c71b29).
Objet : baseline LINÉAIRE de référence (ridge sur features numériques) pour la cible `z_h_cs`
(même cible que la tête GBM `mu_z_cs`), évaluée sur le harnais propre `evalp` : IC journalier vs
`r_h` et portefeuille P1 (`proj_beta_cls`, q=0.15, univers 59 noms spread pré-2016 ≤ 15 bps, EMA 5).
Point de comparaison au futur objectif ranking (W1b). 1 essai compté → N 191 → 192.

## État

| étape | état | détail |
|---|---|---|
| 0. lecture code/données | FAIT | docs vagues C/D, `run_heads.py --only-cs`, `exp_cs_seed1.py`, features CS, splits, evalp ; sonde `scripts/probe_w1a.py` (369 821 lignes, 93 codes ; NaN features ≤ 3.7 % en train) |
| 1. `scripts/exp_ridge_cs.py` : entraînement ridge (5 folds × h∈{5,20}) + preds `out/preds_ridge/1d/h{h}/f{k}_s0.parquet` | EN COURS | |
| 2. évaluation IC journalier ridge vs GBM + P1 Harness CS1 | EN COURS | |
| 3. `reports/exp_ridge_cs.json`, `docs/TRIALS.md` (N 191→192), `docs/EXP_RIDGE_CS.md` | À FAIRE | |
| 4. tests + commits atomiques | À FAIRE | |

## Commande pour reprendre

```bash
D:/SKULD/.venv/Scripts/python.exe scripts/exp_ridge_cs.py --root D:/SKULD
D:/SKULD/.venv/Scripts/python.exe scripts/exp_ridge_cs.py --root D:/SKULD --skip-train   # ré-évaluer sans réentraîner
D:/SKULD/.venv/Scripts/python.exe -m pytest tests -q -p no:warnings
```
