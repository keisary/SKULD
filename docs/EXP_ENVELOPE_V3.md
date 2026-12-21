# Module C2 (vague C2) — enveloppe de bougies sur l'échelle σ_combo, quantiles empiriques standardisés (wt/exp-env)

Branche `wt/exp-env` (depuis phase2). Code : `scripts/exp_envelope_v3.py` (réutilise
`exp_distrib_v3._forecast_fold`). Rapport : `reports/exp_envelope_v3.json`. N=187 inchangé.

## 1. Construction

- Cibles : `M_h` = max(high)/close_t − 1 (excursion haute), `A_h` = −m_h = 1 − min(low)/close_t.
- Échelle : σ_combo (HAR-RV × GJR-GARCH(1,1)-t, train du fold seulement — même chemin que
  `scripts/exp_distrib_v3.py`), 5 folds purgés 2016→2026, 93 actifs, n = 215 231 (h5) / 213 941 (h20).
- Enveloppe : quantiles empiriques (0.05, 0.25, 0.5, 0.75, 0.95) des ratios standardisés `M/σ` et
  `A/σ` pris sur **l'année civile précédente** (roll-forward) → `qM = σ·q_RM`, `qA = σ·q_RA`.
- Comparaisons sur les mêmes lignes : tête bougies LightGBM (`out/preds_v2`, `qM_*`/`qm_*`),
  baseline ATR-14 (`base_qM_*`/`base_qm_*`).
- Conformal : `conformal_tail_factor` (alpha=0.05) ajusté sur l'année précédente, appliqué aux
  bornes 95 % — testé (`env_combo_conf`) mais **non retenu** (voir §3).

## 2. Résultats

| h | modèle | pinball M | pinball A | joint 90/90 (nom. 0.81) | joint 95/95 (nom. 0.9025) | r_h dans [q05,q95] |
|---|---|---:|---:|---:|---:|---:|
| 5 | **env_combo** | **0.003700** | **0.003887** | **0.8210** | **0.9001** | 0.5109 |
| 5 | env_combo_conf | 0.003773 | 0.003971 | 0.8104 | 0.8872 | 0.5091 |
| 5 | tête bougies | 0.004102 | 0.004381 | 0.7937 | 0.8825 | 0.5110 |
| 5 | ATR-14 | 0.004200 | 0.004445 | 0.8124 | 0.8971 | 0.5127 |
| 20 | **env_combo** | **0.007780** | **0.007994** | **0.8148** | **0.8929** | 0.5239 |
| 20 | env_combo_conf | 0.008010 | 0.008372 | 0.7883 | 0.8625 | 0.5204 |
| 20 | tête bougies | 0.008730 | 0.008955 | 0.7927 | 0.8752 | 0.5204 |
| 20 | ATR-14 | 0.008866 | 0.009013 | 0.8126 | 0.8937 | 0.5223 |

Par fold (pinball M, env_combo vs tête) : h5 0.002034 vs 0.002607 (f1), 0.002087 vs 0.002989 (f2),
0.003910 vs 0.004487 (f3), 0.003916 vs 0.004415 (f4), 0.004861 vs 0.004986 (f5) → **les 5 folds
gagnent** ; h20 : 5/5 folds gagnent aussi (0.004129 vs 0.005263 … 0.010709 vs 0.011097).

## 3. Lecture

- **pinball : −9.8 % (h5) / −10.9 % (h20) vs la tête bougies ; −11.9 % / −12.3 % vs ATR-14** — sur
  M et sur A, tous les folds.
- **Couverture jointe** : 0.8210 / 0.8148 (nominal 0.81) et 0.9001 / 0.8929 (nominal 0.9025) sans
  correction. Le facteur conformal (alpha=0.05 sur l'année précédente) **dégrade** (0.8104 / 0.7883,
  0.8872 / 0.8625) : les bornes standardisées sont déjà bien calibrées → **conformal non retenu**.
- `exceed_both_95` ≈ 0.0005–0.0006 (quasi jamais les deux bornes dépassées), `r_h` dans
  l'enveloppe 0.51–0.52 (le rendement reste l'événement rare, comme attendu).
- Cohérence avec la distribution B2 : même σ_combo → l'enveloppe et la distribution sont
  automatiquement cohérentes en échelle (à vérifier formellement dans le pipeline v3 : qM_95 vs
  qz_95·scale).

## 4. Verdict

- **C2 livré** : l'enveloppe « σ_combo × quantiles empiriques standardisés (année précédente) »
  bat la tête ML et ATR-14 sur les deux horizons et tous les folds, avec une couverture jointe
  quasi nominale sans conformal.
- Suite : D2 (barrières ±k·σ_combo + proba de course recalibrée), pipeline `skuld_v3`, puis 1h.

Commande : `python scripts/exp_envelope_v3.py --root D:/SKULD --horizons 5 20` (≈ 50 s).
