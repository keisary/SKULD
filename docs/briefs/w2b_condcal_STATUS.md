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
| 1. `scripts/exp_distrib_v3c.py` | FAIT | `cond_t3` (terciles rv_20 par actif), `cond_t3_mkt` (terciles de cs_mkt_vol_20 par date), `cond_log` (s_t = s_global·(rv20/med)^θ, θ∈[-0.5,0.5] pas 0.1) vs `combo_cal` (B2) recalculé (exact : 0.012915 / 0.026024) ; CRPS, cov90, PIT KS + masses de queue global et par tercile (rv et mkt), DM vs combo_cal (global + par bucket), by_fold ; Q croissant asserté (true) |
| 2. exécution + `reports/exp_distrib_v3c.json` | FAIT | h5 n=230658, h20 n=229263 ; 506.7 s ; métriques sur 215231 / 213941 lignes |
| 3. `docs/EXP_DISTRIB_V3C.md` (≤70 lignes, FR) | FAIT | 70 lignes, tableaux, verdict négatif, N=196 |
| 4. commits atomiques (script / rapport / doc / statut) | FAIT | pas de push/merge ; pas de data/ ni out/ ; `pytest tests -q` vert (197 tests) |

## Résultat

- `combo_cal` (B2) reproduit exactement : h5 CRPS 0.012915, cov90 0.8997 ; h20 0.026024, 0.9019.
- `cond_t3` : 0.012921 (DM +5.1e-6, p 9.3e-9) / 0.026034 (+1.0e-5, p 0.0027).
- `cond_t3_mkt` : 0.012923 (+7.9e-6, p 2.6e-7) / 0.026089 (+6.5e-5, p 2.3e-20).
- `cond_log` : 0.012920 (+5.0e-6, p 0.063) / 0.026052 (+2.9e-5, p 0.0051) ; θ ∈ {−0.1, 0, +0.1},
  0 dans 6/10 ans.
- PIT KS p ≈ 0 partout (global, chaque tercile rv et mkt) ; queues plus lourdes en forte vol
  (PIT<.05 ≈ 0.053 vs 0.030–0.045) mais la recalibration conditionnelle ne l'améliore pas : s_b
  du tercile haut < s_global (7/10 ans h5, 6/10 h20 pour rv ; 10/10 et 8/10 pour mkt).
- **Verdict : négatif** — B2 (t(ν)·s·σ_combo, ν et s globaux annuels) reste la distribution retenue.

## Commande pour reprendre

```bash
cd D:/SKULD_wt/w2b-condcal
D:/SKULD/.venv/Scripts/python.exe scripts/exp_distrib_v3c.py --root D:/SKULD --horizons 5 20
D:/SKULD/.venv/Scripts/python.exe -m pytest tests -q -p no:warnings
```
