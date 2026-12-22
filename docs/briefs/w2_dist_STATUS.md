# Brief — W2a : forme de la distribution du rendement (skew-t + z empiriques)

Branche/worktree : `wt/w2-dist` (`D:/SKULD_wt/w2-dist`, depuis phase2 `7c71b29`).
Objet : améliorer la FORME de la distribution de r_h sur l'échelle σ_combo de B2
(`docs/EXP_DISTRIB_V3.md`), sans toucher au pipeline σ_combo, en roll-forward (paramètres
estimés sur l'année civile Y−1, appliqués à Y). Aucun nouvel essai de portefeuille (N reste 191).

## État

| étape | état | détail |
|---|---|---|
| 0. lecture code B2 + calib + metrics | FAIT | `scripts/exp_distrib_v3.py`, `src/skuld/calib.py`, `src/skuld/metrics.py` |
| 1. `scripts/exp_distrib_v3b.py` | EN COURS | emp_z poolé + par classe (`cls`), skew-t Fernandez–Steel, combo_cal B2 recalculé ; CRPS/cov90/PIT KS/DM vs combo_cal et vs tête qz×scale |
| 2. exécution + `reports/exp_distrib_v3b.json` | À FAIRE | mêmes folds/horizons 5 et 20, mêmes lignes que B2 |
| 3. `docs/EXP_DISTRIB_V3B.md` (≤70 lignes, FR) | À FAIRE | tableaux, verdict |
| 4. commits atomiques (script / rapport / doc) | À FAIRE | pas de push/merge |

## Commande pour reprendre

```bash
cd D:/SKULD_wt/w2-dist
D:/SKULD/.venv/Scripts/python.exe scripts/exp_distrib_v3b.py --root D:/SKULD --horizons 5 20
D:/SKULD/.venv/Scripts/python.exe -m pytest tests -q -p no:warnings
```
