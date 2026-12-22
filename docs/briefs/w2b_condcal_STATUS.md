# Brief — W2b : calibration conditionnelle au régime de volatilité (scale/ν par tercile de vol)

Branche/worktree : `wt/w2b-condcal` (`D:/SKULD_wt/w2b-condcal`, depuis phase2, arbre propre).
Objet : tester si la **scale s (et/ou ν) de la t(ν)·s·σ_combo de B2 dépend du régime de vol** —
calibration conditionnelle (terciles de vol ou scale continue en log(rv20)), en roll-forward
(paramètres estimés sur l'année civile Y−1, appliqués à Y). W2a (forme : skew-t, z empiriques)
a été négatif ; le PIT KS reste ≈ 0. **Aucun nouvel essai de portefeuille (N reste 196).**

## État

| étape | état | détail |
|---|---|---|
| 0. lecture B2 + calib + metrics | FAIT | `scripts/exp_distrib_v3.py`, `src/skuld/calib.py`, `src/skuld/metrics.py`, `docs/EXP_DISTRIB_V3.md`, `EXP_DISTRIB_V3B.md` |
| 1. `scripts/exp_distrib_v3c.py` | EN COURS | import `_load/_forecast_fold/_load_preds/_load_base/_q/_calib_year/LEVELS` ; `cond_t3` (terciles rv_20 par actif), `cond_t3_mkt` (terciles de cs_mkt_vol_20 par date), `cond_log` (s_t = s_global·(rv20/med)^θ, θ∈[-0.5,0.5] pas 0.1) ; comparaison `combo_cal` (B2) recalculé ; CRPS, cov90, PIT KS global + par tercile, DM vs combo_cal ; assert Q croissant |
| 2. exécution + `reports/exp_distrib_v3c.json` | À FAIRE | `D:/SKULD/.venv/Scripts/python.exe scripts/exp_distrib_v3c.py --root D:/SKULD --horizons 5 20` |
| 3. `docs/EXP_DISTRIB_V3C.md` (≤70 lignes, FR) | À FAIRE | tableaux, verdict, N=196 |
| 4. commits atomiques (script / rapport / doc) | À FAIRE | pas de push/merge ; jamais data/ ni out/ |

## Décisions

- Variable d'état : `rv_20` du code (par actif, terciles poolés sur l'année de calib) **et**
  `cs_mkt_vol_20` = moyenne cross-section de `rv_20` par date (régime de marché), terciles sur
  l'année de calib. Les deux variantes sont rapportées ; repli sur les paramètres globaux B2 si
  un bucket a < 500 lignes de calib.
- `cond_log` : ratio = rv20 / médiane(rv20) de l'année de calib ; grille θ = −0.5..0.5 (pas 0.1),
  ν ∈ grille B2, s_global par `scale_calibrator` (bornes 0.5–2.0 comme B2) ; θ=0 redonne B2.
- Mêmes folds, mêmes lignes que B2 (n = 230 658 h5 / 229 263 h20 attendus).

## Commande pour reprendre

```bash
cd D:/SKULD_wt/w2b-condcal
D:/SKULD/.venv/Scripts/python.exe scripts/exp_distrib_v3c.py --root D:/SKULD --horizons 5 20
D:/SKULD/.venv/Scripts/python.exe -m pytest tests -q -p no:warnings
```
