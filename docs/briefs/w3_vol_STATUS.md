# STATUS — chantier wt/w3-vol (W3a : poids du combo, smearing de Duan, HARQ)

Branche : `wt/w3-vol` (depuis phase2, 7c71b29). Worktree : `D:/SKULD_wt/w3-vol`.
Python : `D:/SKULD/.venv/Scripts/python.exe` uniquement.

## Fait
- `src/skuld/volmodels.py` : ajout `gjr_sigma_path_full` (renvoie aussi le chemin σ filtré
  in-sample du train, pour estimer les poids sur le train du fold) ; `gjr_sigma_path` devient
  un wrapper ; test `tests/test_volmodels.py::test_gjr_sigma_path_full_train_alignment`.
- `scripts/exp_vol_v3.py` : boucle copiée de `exp_vol.py` ; modèles har, har_smear (diag),
  gjr_multi, combo50, combo_w, combo_w_smear, harq, combo_harq_w ; grille w 0..1 pas 0.05
  choisie par log-MSE sur le train purgé uniquement ; smearing de Duan sur HAR.
- En cours : run `reports/exp_vol_v3.json`, doc `docs/EXP_VOL_V3.md`, STATUS, commits.

## Commande de reprise
```
cd /d/SKULD_wt/w3-vol && git log --oneline -5 && git status
D:/SKULD/.venv/Scripts/python.exe -m pytest tests -q -p no:warnings
D:/SKULD/.venv/Scripts/python.exe scripts/exp_vol_v3.py --root D:/SKULD
```
