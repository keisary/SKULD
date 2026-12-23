# STATUS — SKULD v3 Phase 2, approche A1 (worktree `wt/v3-a1`)

Mise à jour : 23/12/2026 (en cours).

## Fait
- [x] Lecture brief + docs (briefs/v3_a1.md, ROADMAP_V3_WORK, METHODOLOGIE_V3, CADRAGE update,
      PHASE0, EXP_BASELINES, EXP_VOL_V3B, REVIEW, TRIALS_V3) et du code de référence
      (evalp, splits, exp_rank_cs, exp_vol_v3_31, exp_distrib_v3, baselines_v3).
- [x] `scripts/v3a1_common.py` — helpers A1 : panneau v3 (ix, z_h20_cs, scale), make_X,
      labels K=5, split interne par dates, harnais (run_cs_portfolio + EW bench + diagnostics +
      IC + coûts x2/x3 + null permutation 100).
- [x] **2.1** `scripts/exp_v3_rank.py` + `reports/exp_v3_rank.json` :
      lambdarank h=20 (early stopping ndcg@10) : SR −0.250, t −0.65, α t −0.07, IC −0.0120 (t −0.66),
      folds +0.93/+0.19/−2.24/+0.62/−1.14, DSR@3 0.055, null p 0.71 → **échec**.
      Contrôle MSE : SR +0.226, t 1.13, α t −0.12, IC +0.0455 (t 2.58), folds +1.30/−0.02/+0.44/+0.67/−0.55,
      DSR@3 0.451, null p 0.17 → IC > 0 mais pas d'alpha vs EW (EW même période 0.646, t 2.74).
      Variante fix300 (sans early stopping) : SR +0.318, t 0.93, α t +1.37, IC +0.0143, DSR@3 0.574.
      Diagnostic : IC de validation du ranker croît avec les itérations (0.02 → 0.05) alors que
      ndcg@10 early stopping choisit 2..34 arbres (ndcg@10 plat 0.43-0.48).

## En cours / reste
- [ ] 2.2 spécialisés fx/index/metal + global + combinaison (stacking ridge sur OOF) — `scripts/exp_v3_specialists.py`
- [ ] 2.3 directionnel (AUC) — `scripts/exp_v3_dir.py`
- [ ] 2.4 distribution/queue + GARCH recal — `scripts/exp_v3_dist.py`
- [ ] 2.5 pipeline + `docs/EXP_V3_APPROACH1.md` + `reports/v3_pipeline_a1.json`

## Reprise
```
cd /d/SKULD_wt/v3-a1
git status && git log --oneline -3
D:/SKULD/.venv/Scripts/python.exe -m pytest tests -q -p no:warnings
D:/SKULD/.venv/Scripts/python.exe scripts/exp_v3_rank.py --skip-train
```

## Notes
- `out/` : prédictions 2.1 dans `out/preds_v3_rank_s0/h20/f{1..5}_s0.parquet` (colonnes mu_rank,
  mu_rank300, mu_mse).
- Essais comptés jusqu'ici : rank/lambdarank_h20, rank/mse_control_h20, rank/lambdarank_h20_fix300 (3).
