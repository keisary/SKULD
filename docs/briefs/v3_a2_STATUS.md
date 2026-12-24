# STATUS — chantier wt/v3-a2 (Phase 3, approche A2 : réseau panel multi-actifs)

Branche : `wt/v3-a2` (depuis main `4c91fcb`). Worktree : `D:/SKULD_wt/v3-a2`.
Python : `D:/SKULD/.venv/Scripts/python.exe` uniquement. `data/` = jonction lecture seule -> `D:/SKULD/data`.

## Constate environnement (important)
- `torch` N'EST PAS installe dans `D:/SKULD/.venv` (verifie : `Lib/site-packages` sans torch,
  `import torch` -> ModuleNotFoundError). `pip` interdit -> modeles A2 implementes en **NumPy pur**
  (float32, backprop manuelle, Adam, gradient checks, seeds deterministes).
- `pytest tests -q -p no:warnings` : verts (201 + 10 nouveaux tests panel_mlp / panel_tf).

## Fait
- **3.1 Panel MLP / DeepSets + contexte** : `src/skuld/models_v3/panel_mlp.py`,
  `scripts/exp_v3_panel_mlp.py`, `reports/exp_v3_panel_mlp.json`, `docs/EXP_V3_PANEL_MLP.md`.
  Variantes `panel_ctx` (pooling mean + contexte date) et `panel_flat` (ablation), seeds 0/1,
  folds v3, h=20, meme harnais. Resultat cle (ensemble `panel_ctx`) : IC 0.0471 (t HAC 2.54,
  4/5 folds), SR 0.525, alpha t 1.92, DSR@5 0.704, null p95 0.560 > 0.525 ; EW long meme
  fenetre 2017-2026 = SR 0.663 (t 2.89) -> 3.1 ne bat pas l'EW ni les gates ; signal de rang
  reel mais economiquement marginal. **N compte A2 = 5** (2 variantes + 3 configs de
  pre-selection hyperparametres).
- Reference EW 2017-2026 : `reports/ew_test_window_v3.json` (`scripts/ew_test_window.py`).
- Modele 3.2 ecrit + teste (gradient check) : `src/skuld/models_v3/panel_tf.py`,
  `scripts/exp_v3_panel_tf.py`, `tests/test_panel_tf_v3.py`. 3.2 lance conditionnellement
  (IC > 0, t 2.54 : raison explicite dans EXP_V3_PANEL_MLP.md §6).

## En cours
- Run complet 3.2 (5 folds x 2 seeds, Transformer temporel 60 j patches 5 j + attention
  cross-actifs, ~3 min/fit -> ~30 min) : log `out/a2_tf_run.log`,
  sortie `reports/exp_v3_panel_tf.json` + `out/preds_v3_panel_tf/h20/`.

## Suite
- Attendre la fin du run 3.2 ; lire le JSON ; ecrire `docs/EXP_V3_PANEL_TF.md` (ou section
  dans APPROACH2) ; re-evaluer 3.1 avec le N final si necessaire ; ecrire
  `docs/EXP_V3_APPROACH2.md` (verdict comparatif + § Essais comptes) ; commits atomiques.

## Commande de reprise
```
cd /d/SKULD_wt/v3-a2 && git log --oneline -6 && git status
tail -20 out/a2_tf_run.log
D:/SKULD/.venv/Scripts/python.exe scripts/exp_v3_panel_tf.py --out reports/exp_v3_panel_tf.json
D:/SKULD/.venv/Scripts/python.exe scripts/exp_v3_panel_mlp.py --skip-train --out reports/exp_v3_panel_mlp.json
D:/SKULD/.venv/Scripts/python.exe -m pytest tests -q -p no:warnings
```
