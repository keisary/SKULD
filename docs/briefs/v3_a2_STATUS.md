# STATUS — chantier wt/v3-a2 (Phase 3, approche A2 : réseau panel multi-actifs)

Branche : `wt/v3-a2` (depuis main `4c91fcb`). Worktree : `D:/SKULD_wt/v3-a2`.
Python : `D:/SKULD/.venv/Scripts/python.exe` uniquement. `data/` = jonction lecture seule -> `D:/SKULD/data`.

## Constate environnement (important)
- `torch` N'EST PAS installe dans `D:/SKULD/.venv` (verifie : `Lib/site-packages` sans torch,
  `import torch` -> ModuleNotFoundError). `pip` interdit -> modeles A2 implementes en **NumPy pur**
  (float32, backprop manuelle, gradient checks, Adam, seeds deterministes).

## Fait (termine)
- **3.1 Panel MLP / DeepSets + contexte** : `src/skuld/models_v3/panel_mlp.py`,
  `scripts/exp_v3_panel_mlp.py`, `reports/exp_v3_panel_mlp.json`, `docs/EXP_V3_PANEL_MLP.md`.
  3 variantes (`panel_ctx`, `panel_flat`, `panel_ctx_skip`), seeds 0/1, folds v3, h=20.
  `panel_ctx` ens : IC 0.0471 (t 2.54 ; reb dates 0.0531 t 2.59), SR 0.525, alpha t 1.92,
  DSR@7 0.624, null p95 0.560 > 0.525 ; EW long meme fenetre 2017-26 = SR 0.663 (t 2.89).
  Audit : `panel_ctx` sort un score constant sur 36/129 (s0) / 21/129 (s1) dates de reb.
- **3.2 Transformer temporel (60 j, patches 5 j) + attention cross-actifs** (conditionnel,
  raison explicite) : `src/skuld/models_v3/panel_tf.py`, `scripts/exp_v3_panel_tf.py`,
  `reports/exp_v3_panel_tf.json`, `docs/EXP_V3_PANEL_TF.md`. Ensemble : IC 0.0630 (t 2.95 ;
  reb 0.0803 t 4.41), SR 0.737 (t 3.36) > EW 0.663, folds 5/5 +, null passe (max 0.485),
  x2/x3 0.674/0.610, MAIS beta +0.465 -> alpha t 1.53 < 2, hedge 0.318 < 0.5, DSR@7 0.807.
- **3.3 synthese** : `docs/EXP_V3_APPROACH2.md` (tableau comparatif A2 / EW meme fenetre /
  instantane A1 2.1 non final, verdict, essais comptes). **N compte A2 = 7.**
- Utilitaires : `scripts/ew_test_window.py` -> `reports/ew_test_window_v3.json` ;
  `scripts/eval_ic_reb.py` -> `reports/a2_ic_reb_dates.json`.
- Tests : `tests/test_panel_mlp_v3.py`, `tests/test_panel_tf_v3.py` ; suite complete verte.

## En cours
- Rien (chantier livre). Dernier commit a faire si non fait : docs + rapports + code skip.

## Commande de reprise / verification
```
cd /d/SKULD_wt/v3-a2 && git log --oneline -8 && git status
D:/SKULD/.venv/Scripts/python.exe -m pytest tests -q -p no:warnings
D:/SKULD/.venv/Scripts/python.exe scripts/exp_v3_panel_mlp.py --skip-train --n-trials-total 7 --out reports/exp_v3_panel_mlp.json
D:/SKULD/.venv/Scripts/python.exe scripts/exp_v3_panel_tf.py --skip-train --n-trials-total 7 --out reports/exp_v3_panel_tf.json
```
