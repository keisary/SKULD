# Brief — exp-cs-seed1 : réplication seed 1 du score CS + ensemble {0,1}

Branche/worktree : `wt/exp-cs-seed1` (`D:/SKULD_wt/exp-cs-seed1`).
Objet : répliquer P1 (score `cs` = ½(rang `mu_z_cs` h5 + h20), EMA 5 j, poids
`weights_projected` mode `proj_beta_cls`, q=0.15, univers spread ≤ 15 bps) sur le seed 1, puis
tester l'ensemble des seeds {0,1}. Référence seed 0 : `docs/EXP_PORTFOLIO_V2.md` (Sharpe 1.676,
alpha t 4.64, Sharpe couvert 1.692, DSR@183 0.999).

## État

| étape | état | détail |
|---|---|---|
| 0. lecture code + sonde parquet | FAIT | `_scratch/probe_preds.py` : preds_v2 s0 = 5 folds × (h5, h20), 63 colonnes, `mu_z_cs`/`p_dir_cs` non nuls ; base seed 1 (`out/preds/1d`, s1) déjà présente → seul le CS seed 1 manquait |
| 1. `scripts/run_heads.py` : ajout du flag `--only-cs` | FAIT | n'entraîne que `p_dir_cs`, `mu_z_cs`, `qz_cs_*` (schéma preds_v2) ; comportement par défaut inchangé, 189 tests OK |
| 2. entraînement CS seed 1 (h5, h20, 5 folds) → `out/preds_v2_s1` | FAIT | 10/10 tâches ok (log `out/run_heads_cs_s1.log`), mêmes clés que le seed 0 |
| 3. `scripts/exp_cs_seed1.py` + `reports/exp_cs_seed1.json` | FAIT | réplication seed 0 exacte (1.676) ; P1 seed 1 SR 1.397 (alpha t 4.10, couvert 1.486, DSR@189 0.980) ; ensemble {0,1} SR 1.540 (alpha t 4.46, couvert 1.601, DSR 0.995) ; h5+h20, contrôles v0 répliqués (1.813 / 1.978) |
| 4. `docs/TRIALS.md` (N 187→189), `docs/EXP_CS_SEED1.md` | FAIT | commit final de la branche |

TERMINÉ — branche prête pour le merge par l'orchestrateur (pas de push, pas de merge).
Résultats détaillés : `docs/EXP_CS_SEED1.md`, `reports/exp_cs_seed1.json`.

## Commande pour reprendre

```bash
D:/SKULD/.venv/Scripts/python.exe scripts/run_heads.py --tf 1d --horizons 5 20 --seeds 1 \
  --only-cs --workers 2 --n-jobs 4 --out-dir out/preds_v2_s1
D:/SKULD/.venv/Scripts/python.exe scripts/exp_cs_seed1.py
D:/SKULD/.venv/Scripts/python.exe -m pytest tests -q -p no:warnings
```

Sortie attendue de l'entraînement : `out/preds_v2_s1/1d/h{5,20}/f{1..5}_s1.parquet`
(gitignoré). Les preds de référence `out/preds/1d/h{5,20}/f*_s1.parquet` (score v0, seed 1)
existent déjà dans `D:/SKULD/out/preds` et sont utilisées telles quelles.
