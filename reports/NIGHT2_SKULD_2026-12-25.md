# SKULD v3 — NUIT 2 (session GPU dédiée) — journal — 2026-12-25

Rappel : aucun hold-out scellé sur v3 (2017-2026 déjà lu). Budget : 6 expériences max.
**Résultat de la session : 0 expérience terminée — blocage matériel (GPU à 300 MHz).**
Tout le code préparé est commité (branche `wt/v3-night2`).

## 1. Fait avant le blocage

- **Correctif `ic_roll` (commit d66bc33)** — `panel_tf_night.py` : `min_epochs` (défaut 1) ;
  l'early stopping sur `val IC` n'évalue la moyenne glissante (`ic_roll=5`) qu'à partir de
  `min_epochs=5` (pas de mise à jour du best ni de patience avant). `night_tf.py` : `--min-epochs`,
  `--ic-roll` défaut 5, `--features {base,d1exog}`.
- **`scripts/night_eval.py` (commit d66bc33)** — évaluation obligatoire : SR net, SR swap S1/S2
  (grilles par classe), α t, β, IC (t), IC reb, 5 folds, turnover, DSR@N, net par classe.
- **`scripts/night2_features.py` (nouveau)** — Exp B prête à tourner :
  - 54 features v3 élaguées → **47** (retirés : ret_20 ; body_frac, upper_wick, lower_wick ;
    parkinson_20 ; cs_parkinson_20 ; cs_rv_60 — doublons exacts / paires |r|>0,95 de `audit_vif.json`) ;
  - **49 features D1** (`exp_v3_diag_d1.build_cross_asset_features`, obligations incluses) ;
  - **17 exogènes OROCHI** à alignement causal strict : VIXCLS (log, chg5, z 252 j), DGS2, DGS10,
    pente 10Y−2Y, chg5 ; DTWEXBGS (log, chg5, chg20) ; OCDE 10Y (moyenne DE/JP/GB/EZ, +45 j) ;
    COT `cot_currencies.parquet` via `available_at` (USD_INDEX net, moyenne 7 devises, chg4).
    FRED : date d'observation + 1 jour ; OCDE : 1er du mois + 45 j ; COT : `available_at`.
  - Vérifié : `X.shape = (140583, 113)`, part finie 1.000, construction 9,2 s.

## 2. Blocage matériel (mesuré)

| mesure | valeur |
|---|---|
| `nvidia-smi` | **P8, 300 MHz (max 2100), 5–8 W / 80 W**, 54 °C, 0 processus étranger |
| Exp A2 (lr 2e-3, arrêt val IC min_epochs=5, 5 seeds) | f1/s0 : 14 époques, **169,3 s GPU** (~12 s/ép.) ; f2/s0 : 30 ép., **424,7 s** ; f3/s0 : 13 ép., **165,4 s** |
| nuit 1 (même modèle, même GPU) | ~2,9–4 s/époque (15 fits en 698 s) |
| torch CPU (1 fit, f1 s0) | 4 min 34 s (et le print `gpu_time_s` None doit être corrigé) |
| NumPy `exp_v3_panel_tf` (f1 s0) | 227 s (contre ~6 s/fit le 24/12) |
| `nvidia-smi -lgc 1800,2100` | refusé (« permission ») ; `-pm 1` accepté, sans effet |
| heater CUDA 20 s | monte seulement à P3 525 MHz, 36 W → retombe |
| plan d'alimentation Windows | mode personnalisé 1 (non modifié) |

→ à 12–14 s/époque, l'Exp A seule (4 cellules × 5 seeds × 5 folds) demande > 3 h.
Run A2 **arrêté** après 3 fits (aucune évaluation complète possible). Exp B → E **non lancées**.

## 3. État des expériences (aucune évaluée → N reste 53)

| id | statut | commentaire |
|---|---|---|
| Exp A | partie (3 fits sur 25) puis arrêtée | code prêt ; commandes ci-dessous |
| Exp B | code prêt (`--features d1exog`), non lancée | X (140583, 113) validé |
| Exp C (loss IC) | `loss_mode="ic"` déjà dans `panel_tf_night` ; loss utilité non codée | |
| Exp D (hybride) | non fait | prédictions spécialistes et Transformer MSE à régénérer |
| Exp E (innovation) | non fait | |

## 4. Commandes de reprise (GPU redevenu normal)

```
cd D:/SKULD_wt/v3-night2
PY=D:/SKULD/.venv/Scripts/python.exe
# Exp A2 (déjà commencée) : lr 2e-3, arrêt val IC, min_epochs 5, 5 seeds
$PY scripts/night_tf.py --tag A2_lr2e3_ic --seeds 0 1 2 3 4 --lr 2e-3 --dropout 0 --loss-mode mse \
  --early-stop ic --ic-roll 5 --min-epochs 5 --max-epochs 30 --patience 8 --n-trials 54 \
  --out reports/night2_A2.json --preds-dir out/night2_A2
$PY scripts/night_eval.py --preds-dir out/night2_A2 --tag A2 --n-trials 54 --out reports/night2_A2_eval.json
# A1 (baseline lr 2e-3, arrêt MSE, 5 seeds) : --early-stop mse ; A3/A4 : --lr 3e-4
# Exp B :
$PY scripts/night_tf.py --tag B_d1exog --features d1exog --seeds 0 1 2 3 4 --lr 2e-3 --dropout 0 \
  --loss-mode mse --early-stop mse --max-epochs 30 --patience 8 --n-trials 54 \
  --out reports/night2_B.json --preds-dir out/night2_B
```
