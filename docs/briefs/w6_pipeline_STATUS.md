# STATUS — chantier wt/w6-pipeline (pipeline unifié skuld_v3 A→F + gates)

Branche : `wt/w6-pipeline` (depuis phase2 `7c71b29`). Worktree : `D:/SKULD_wt/w6-pipeline`.
Python : `D:/SKULD/.venv/Scripts/python.exe` uniquement. `data/` = jonction lecture seule vers `D:/SKULD/data`.

## Fait
- Lecture des modules A–F existants (exp_distrib_v3, exp_envelope_v3, exp_barrier2, exp_cs_seed1,
  exp_portfolio_v2, skuld/barriers.py, skuld/evalp.py) ; cibles de réplication extraites des JSON.

## En cours
- Écriture de `scripts/skuld_v3.py` (A→B→C→D→E→F en un passage par h, import des scripts, gates G1–G6).

## Suite
- Lancer le script (~2-4 min), vérifier la réplication, écrire `reports/skuld_v3_1d.json` +
  `docs/SKULD_V3_1D.md` (≤90 lignes FR), ajouter la ligne TRIALS (N=191, aucun nouvel essai).
- Commits atomiques (script / rapport / doc), `pytest tests -q -p no:warnings`.

## Commande de reprise
```
cd /d/SKULD_wt/w6-pipeline && git log --oneline -5 && git status
D:/SKULD/.venv/Scripts/python.exe scripts/skuld_v3.py --root D:/SKULD --horizons 5 20 --out reports/skuld_v3_1d.json
D:/SKULD/.venv/Scripts/python.exe -m pytest tests -q -p no:warnings
```
