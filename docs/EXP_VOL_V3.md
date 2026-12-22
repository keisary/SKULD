# W3a — poids du combo de volatilité estimés, smearing de Duan, HARQ (wt/w3-vol)

Branche `wt/w3-vol` (depuis phase2 `7c71b29`), mergée. Code : `scripts/exp_vol_v3.py`
(+ `src/skuld/volmodels.py::gjr_sigma_path_full`). Rapport : `reports/exp_vol_v3.json`.
**N=191** (aucun essai de portefeuille).

## Dispositif

Mêmes folds, mêmes lignes et mêmes métriques que `exp_vol` (QLIKE, log-MSE, MZ, CRPS t5
brut/calibré). Variantes ajoutées :

- `combo_w` : poids w estimé par fold sur le **train seulement** (grille 0..1 pas 0.05, minimise le
  log-MSE de `log fwd_var`), appliqué au test : `log f = w·log f_har + (1−w)·log f_gjr` ;
- `combo_w_smear` : idem + correction de biais de Duan sur la partie log ;
- `harq` : HAR + termes quadratiques (`log_rv5²`, `log_rv20²`, `log_rv60²`) ; `combo_harq_w`.

## Résultats

| h | modèle | QLIKE | log-MSE | MZ slope | CRPS (t5 brut) | cov90 |
|---|---|---:|---:|---:|---:|---:|
| 5 | rv20 (réf.) | 0.846 | 1.033 | 0.42 | 0.01426 | 0.856 |
| 5 | har | 0.726 | 0.904 | 0.002 | 0.01431 | 0.826 |
| 5 | gjr_multi | 0.779 | 2.696 | 0.033 | 0.01324 | 0.903 |
| 5 | **combo50 (retenu)** | **0.615** | 1.327 | 1.278 | **0.01290** | 0.871 |
| 5 | combo_w | 0.720 | 0.900 | 0.002 | 0.01310 | 0.828 |
| 5 | harq | 0.705 | 0.909 | 0.002 | 0.01420 | 0.828 |
| 5 | combo_harq_w | 0.710 | 0.904 | 0.002 | 0.01300 | 0.827 |
| 5 | har_smear | 22.06 | 532 | 0 | 458 | 1.0 |
| 20 | **combo50 (retenu)** | **0.428** | 0.890 | 2.349 | **0.02590** | 0.891 |
| 20 | combo_w | 0.472 | 0.539 | 0.009 | 0.02630 | 0.864 |
| 20 | harq | 0.450 | 0.537 | 0.013 | 0.02870 | 0.862 |
| 20 | combo_harq_w | 0.453 | 0.532 | 0.013 | 0.02610 | 0.863 |

## Verdict

- **Poids estimés : perdent contre le 50/50** — combo_w QLIKE 0.720/0.472 vs 0.615/0.428, CRPS
  0.01310/0.02630 vs 0.01290/0.02590. Le w appris sur train bascule vers HAR seul (MZ slope ~0 =
  sous-dispersé) : la grille optimise le log-MSE, pas la distribution, et le 50/50 géométrique est
  un compromis plus robuste. → **on garde le combo50**.
- **Smearing de Duan : inutilisable ici** — la moyenne de exp(résidu) explose (résidus log à queue
  très lourde, facteur > 1e14 sur quelques lignes) → QLIKE 22. Le biais de log de HAR n'est pas
  corrigeable naïvement ; à abandonner (ou winsoriser, gain attendu nul).
- **HARQ : neutre** (QLIKE 0.705/0.450 vs HAR 0.726/0.500, mais CRPS non amélioré) — marginal.
- Conclusion : le module A reste tel quel (HAR × GJR, moyenne géométrique 1/2–1/2).

Commande : `python scripts/exp_vol_v3.py --root D:/SKULD --horizons 5 20` (≈ 2 min).
