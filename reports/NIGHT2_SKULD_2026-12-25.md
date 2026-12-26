# SKULD v3 — NUIT 2 (session GPU dédiée) — journal — 2026-12-25 / 26

Rappel : aucun hold-out scellé sur v3 (2017-2026 déjà lu). Budget : 6 expériences max.
**État : session mise en pause après Exp A (4 cellules × 5 seeds terminées) et le début d'Exp B.**
Registre : N passe à **57** (A1–A4 comptés, `docs/TRIALS_V3.md`).

## Résultats Exp A — 5 seeds, lr {2e-3, 3e-4} × arrêt {MSE, val IC `min_epochs=5`}

| id | lr | arrêt | SR net | t_hac | α t | β | IC (t) | IC reb | DSR@57 | folds | turnover | swap S1 / S2 | FX / Indices / Métaux |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---|
| **A1** | 2e-3 | MSE | **0,915** | 3,58 | **2,57** | −0,007 | 0,0599 (3,25) | 0,0699 | **0,727** | 0,57/0,78/0,89/1,49/2,08 | 1,39 | 0,716 / 0,610 | −0,010 / 0,522 / 0,169 |
| **A3** | 3e-4 | MSE | 0,769 | 3,37 | 2,53 | −0,002 | 0,0552 (3,05) | 0,0545 | 0,544 | 1,34/0,15/0,33/1,93/1,55 | 1,40 | 0,581 / 0,480 | 0,060 / 0,550 / −0,013 |
| **A2** | 2e-3 | val IC | 0,664 | 2,79 | 1,77 | 0,087 | 0,0588 (3,08) | 0,0626 | 0,416 | 0,92/0,53/0,17/1,26/0,76 | 1,36 | 0,453 / 0,341 | −0,018 / 0,354 / 0,123 |
| **A4** | 3e-4 | val IC | 0,650 | 3,13 | 1,78 | 0,286 | **0,0774** (4,22) | 0,0739 | 0,395 | 0,50/0,82/−0,09/1,62/0,99 | 1,42 | 0,424 / 0,300 | 0,055 / 0,462 / −0,115 |

Seeds individuels — A1 : 0,825 / 0,690 / 0,376 / 0,250 / 0,290 (les 3 premiers = lot nuit 1, SR 1,015) ;
A2 : 0,352 / 0,376 / −0,011 / 0,533 / 0,377 ; A3 : 0,230 / 0,287 / 0,103 / 0,165 / 0,309 ;
A4 : 0,240 / 0,655 / 0,568 / 0,520 / 0,398.

**Verdict Exp A** : arrêt MSE > arrêt val IC aux deux lr (0,915 vs 0,664 ; 0,769 vs 0,650) ;
lr 2e-3 > 3e-4 → **la meilleure config reste le baseline A1 (SR 0,915 à 5 seeds, DSR@57 0,727,
swap S2 0,610)**. Le correctif `min_epochs` a supprimé le verrouillage à l'époque 1 (best_ep 15–30,
ep_run 19–30) sans rendre l'arrêt IC compétitif. A4 donne le meilleur IC (0,0774) mais le convertit
mal (β 0,286, métaux −0,115). Le « 1,015 » nuit 1 était un ensemble 3-seed chanceux.

## Ce qui a été fait

- **Correctif `min_epochs`** (commit d66bc33) : `panel_tf_night.py` + `--min-epochs`/`--ic-roll 5`
  dans `night_tf.py` ; `scripts/night_eval.py` (SR net, swap S1/S2, α t, β, IC/IC reb, folds,
  turnover, DSR@N, net par classe) ; `--features {base,d1exog}`.
- **`scripts/night2_features.py`** (Exp B) : 47 base élaguées (ret_20, body_frac, upper_wick,
  lower_wick, parkinson_20, cs_parkinson_20, cs_rv_60) + 49 D1 + 17 exog OROCHI causaux
  (VIXCLS, DGS2, DGS10, pente, DTWEXBGS, OCDE 10Y +45 j, COT `available_at`) → X (140 583, 113).
- **Exp B** : lancée 5 seeds en parallèle ; les seeds 2/3/4 sont mortes après f1 (probable
  pression RAM : 5 × ~2 Go), seeds 0/1 tuées à la pause (2 folds). Prédictions partielles dans
  `out/night2_B`.
- **Collatéral** : le run `v4/gate1_download.py` (venv D:/SKULD) tournait en parallèle.

## Blocage GPU (diagnostiqué et contourné)

- Au repos : P8 / 300 MHz / 5–8 W. Windows ne bride pas (powercfg AC : PROCTHROTTLEMIN/MAX = 100 %) ;
  sous charge lourde 1545–1590 MHz, 77 W, aucune raison de throttle. Modèle trop petit (7 425 params)
  pour sortir la carte du P8 → **contournement : 5 processus (un par seed) en parallèle** → GPU 63–98 %,
  1875–1905 MHz ; un run 5 seeds ≈ 15–30 min. `nvidia-smi -lgc` refusé (permission).

## Reprise

```
cd D:/SKULD
PY=D:/SKULD/.venv/Scripts/python.exe
# Exp B : max 3-4 processus à la fois (RAM) ; un seed par processus
for s in 0 1 2 3; do
  $PY scripts/night_tf.py --tag B --features d1exog --seeds $s --lr 2e-3 --dropout 0 \
    --loss-mode mse --early-stop mse --max-epochs 30 --patience 8 --n-trials 54 \
    --out reports/night2_B_s$s.json --preds-dir out/night2_B &
done
$PY scripts/night_eval.py --preds-dir out/night2_B --tag B --n-trials 54 --out reports/night2_B_eval.json
# Exp C : loss IC (--loss-mode ic, 5 seeds) puis utilité nette (à coder)
# Exp D : régénérer specialists_pooled (exp_v3_specialists.py), rangs percentiles 50/50
# Exp E : FiLM / MoE / attention hiérarchique
```
