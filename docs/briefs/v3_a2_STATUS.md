# STATUS — chantier wt/v3-a2 (Phase 3, approche A2 : réseau panel multi-actifs)

Branche : `wt/v3-a2` (depuis main `4c91fcb`). Worktree : `D:/SKULD_wt/v3-a2`.
Python : `D:/SKULD/.venv/Scripts/python.exe` uniquement. `data/` = jonction lecture seule -> `D:/SKULD/data`.

## Fait
- Lecture briefs/docs : `docs/briefs/v3_a2.md`, `ROADMAP_V3_WORK.md` (Phase 3),
  `METHODOLOGIE_V3.md`, `CADRAGE_V3_UPDATE_2026-12-23.md`, `PHASE0_V3_REPORT.md`,
  `EXP_BASELINES_V3.md`, `REVIEW_V3_P0_P1.md`, `TRIALS_V3.md`.
- Inspection panel : 31 codes, 82 colonnes (54 features `FEATURES_V3`, labels h=1/5/20/40,
  `z_h20`, `r_h20`, `rv_20`), 140 583 lignes ; tests `pytest tests -q -p no:warnings` verts (201).
- **Constat environnement** : `torch` N'EST PAS installé dans `D:/SKULD/.venv`
  (`Lib/site-packages` sans torch/torch-*.dist-info ; `import torch` -> ModuleNotFoundError).
  `pip` est interdit -> implémentation NumPy pure (float32, backprop manuelle, Adam, seeds
  déterministes) du Panel MLP / DeepSets. Math identique, aucun package ajouté.

## En cours
- 3.1 : `src/skuld/models_v3/panel_mlp.py` (Panel MLP/DeepSets + contexte, NumPy) +
  `scripts/exp_v3_panel_mlp.py` (walk-forward folds v3, h=20, cible rang CS continu, seeds 0/1,
  même harnais evalp).

## Suite
- Lancer 3.1, écrire `reports/exp_v3_panel_mlp.json` + `docs/EXP_V3_PANEL_MLP.md`.
- 3.2 Transformer temporel + attention cross-actifs SEULEMENT si 3.1 montre un signal réel.
- 3.3 `docs/EXP_V3_APPROACH2.md` (verdict comparatif + § Essais comptés).

## Commande de reprise
```
cd /d/SKULD_wt/v3-a2 && git log --oneline -5 && git status
D:/SKULD/.venv/Scripts/python.exe scripts/exp_v3_panel_mlp.py --out reports/exp_v3_panel_mlp.json
D:/SKULD/.venv/Scripts/python.exe -m pytest tests -q -p no:warnings
```
