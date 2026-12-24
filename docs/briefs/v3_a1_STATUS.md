# STATUS — SKULD v3 Phase 2, approche A1 (worktree `wt/v3-a1`)

Mise à jour : 23/12/2026 — **Phase 2 (A1) terminée**, tous les livrables commités.

## Fait
- [x] `scripts/v3a1_common.py` — helpers A1 (panneau v3, X, labels K=5, split, harnais).
- [x] **2.1** `scripts/exp_v3_rank.py` + `reports/exp_v3_rank.json` + `docs/EXP_V3_RANK.md` :
      lambdarank h=20 ES ndcg@10 : SR −0.250, IC −0.0120 (t −0.66), DSR@13 0.008 ;
      contrôle MSE : SR +0.226, IC +0.0455 (t 2.58), α t −0.12, DSR@13 0.185 ;
      variante fix300 : SR +0.318, α t 1.37, IC 0.0143 → G_rank FAIL (aucune tête).
- [x] **2.2** `scripts/exp_v3_specialists.py` + `reports/exp_v3_specialists.json` :
      spécialisés fx 0.146 / index 0.282 / metal −0.032 (Sharpe) ; poolé **0.760 (IC 0.0789, t 3.30,
      DSR 0.715, null p 0.010, 5/5 folds)** ; comb_eq 0.573 (IC 0.0589) ; NNLS 0.180 (poids instables
      0.83) → G_spec PASS (poolé & eq battent global et meilleur spécialisé).
- [x] **2.3** `scripts/exp_v3_dir.py` + `reports/exp_v3_dir.json` : AUC 0.5289 (cal) / 0.5204 (brut),
      Brier skill +0.0031, ECE 0.0168 ; portefeuille p−0.5 : SR 0.392, α t 0.12 → G_dir PASS marginal.
- [x] **2.4** `scripts/exp_v3_dist.py` + `reports/exp_v3_dist.json` : CRPS combo_cal 0.025425 <
      garch_recal 0.025602 < rv20 0.025994 (5/5 folds, DM −9.79), cov90 0.9005, PIT rejeté ;
      enveloppe pinball M 0.006872 < ATR-14 0.006894, joint 90/90 0.8055 → G_dist PASS.
- [x] **2.5** `scripts/v3_pipeline_a1.py` + `reports/v3_pipeline_a1.json` +
      `docs/EXP_V3_APPROACH1.md` (verdict, gates, limites, **essais comptés N=13**).
- [ ] Rien en cours.

## Reprise / re-exécution
```
cd /d/SKULD_wt/v3-a1
git status && git log --oneline -6
D:/SKULD/.venv/Scripts/python.exe -m pytest tests -q -p no:warnings
# évaluations seules (prédictions déjà dans out/, ~10 min) :
D:/SKULD/.venv/Scripts/python.exe scripts/v3_pipeline_a1.py --skip-train
# tout ré-entraîner (~20 min) :
D:/SKULD/.venv/Scripts/python.exe scripts/v3_pipeline_a1.py
```

## Notes
- `out/` (gitignoré) : `preds_v3_rank_s0/h20/f{1..5}_s0.parquet` (mu_rank, mu_rank300, mu_mse),
  `preds_v3_spec_s0/h20/` (mu_mse, spec, g_rank, s_rank, mu_combo_eq, mu_combo_nnls) + `fits.json`,
  `preds_v3_dir_s0/h20/` (p_raw, p_cal, y).
- Essais comptés : N = 13 (liste dans `docs/EXP_V3_APPROACH1.md` §10 ; `reports/v3_pipeline_a1.json`
  → `meta.trials`). DSR de tous les rapports calculés à N=13.
- Le run de référence du pipeline a été fait avec `--skip-train` (prédictions des mêmes scripts,
  même seed) ; la commande sans option ré-entraîne tout.
