# STATUS — Phase 3bis : A2 Transformer panel PyTorch GPU (wt/v3-a2g)

## Fait
- [x] Lecture brief / docs / références (`docs/briefs/v3_a2g.md`, `EXP_V3_APPROACH2.md`,
  `EXP_V3_PANEL_TF.md`, `panel_tf.py`, `exp_v3_panel_tf.py`, `exp_cs_seed1.py`).
- [x] `src/skuld/models_v3/panel_tf_torch.py` : port PyTorch GPU (nn.Module, embed patches 5 j,
  attention temporelle 1 tête, attention cross-actifs par date, tête d=16, ListNet listwise /
  quantile5 / pairwise / mse, AdamW, early stopping MSE validation, seeds déterministes).
- [x] `tests/test_panel_tf_torch_v3.py` : 6 tests verts (forward déterministe, pertes, cible
  quantile5, apprentissage toy, loss mse, forward CUDA == CPU).
- [x] `scripts/exp_v3_panel_tf_torch.py` : mêmes folds/cible/harnais que `exp_v3_panel_tf.py`,
  seeds 0/1/2, temps GPU par fold (CUDA events), évaluation standard + bêta-neutre proj_beta_cls,
  JSON `reports/exp_v3_panel_tf_torch.json`, preds `out/preds_v3_panel_tf_torch/h20/`.
- [x] Smoke test 2 epochs f1 s0 OK (pipeline + éval standard OK ; correction affichage None faite).

## En cours
- [ ] Run complet GPU seeds 0/1/2 × folds f1..f5 (un seul process, checkpoint par parquet).
- [ ] Vérifier éval bêta-neutre complète (null 100 tirages ensemble).
- [ ] `reports/exp_v3_panel_tf_torch.json` final + doc `docs/EXP_V3_PANEL_TF_TORCH.md`.

## Commande de reprise
```
cd D:/SKULD_wt/v3-a2g
D:/SKULD/.venv/Scripts/python.exe scripts/exp_v3_panel_tf_torch.py --skip-train
```
(si des parquets manquent : relancer sans `--skip-train`, les parquets existants sont réécrits ;
`--folds f1 f2 ... --seeds 0 1 2` pour cibler).
