# SKULD v3 — NUIT 2 (session GPU dédiée) — journal — 2026-12-25 / 26

Rappel : aucun hold-out scellé sur v3 (2017-2026 déjà lu). Budget : 6 expériences max.
**Fait : Exp A (4 cellules × 5 seeds) + Exp B + Exp C (5 seeds chacune).** Exp D, E non lancées.
Registre : N = **59** (A1–A4 + B + C ; maj `docs/TRIALS_V3.md`).

## Exp A — 5 seeds, lr {2e-3, 3e-4} × arrêt {MSE, val IC `min_epochs=5`}

| id | lr | arrêt | SR net | t_hac | α t | β | IC (t) | IC reb | DSR@59 | folds | turn | swap S1 / S2 | FX / Indices / Métaux |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---|
| **A1** | 2e-3 | MSE | **0,915** | 3,58 | **2,57** | −0,007 | 0,0599 (3,25) | 0,0699 | **0,723** | 0,57/0,78/0,89/1,49/2,08 | 1,39 | 0,716 / 0,610 | −0,010 / 0,522 / 0,169 |
| **A3** | 3e-4 | MSE | 0,769 | 3,37 | 2,53 | −0,002 | 0,0552 (3,05) | 0,0545 | 0,539 | 1,34/0,15/0,33/1,93/1,55 | 1,40 | 0,581 / 0,480 | 0,060 / 0,550 / −0,013 |
| **A2** | 2e-3 | val IC | 0,664 | 2,79 | 1,77 | 0,087 | 0,0588 (3,08) | 0,0626 | 0,411 | 0,92/0,53/0,17/1,26/0,76 | 1,36 | 0,453 / 0,341 | −0,018 / 0,354 / 0,123 |
| **A4** | 3e-4 | val IC | 0,650 | 3,13 | 1,78 | 0,286 | 0,0774 (4,22) | 0,0739 | 0,389 | 0,50/0,82/−0,09/1,62/0,99 | 1,42 | 0,424 / 0,300 | 0,055 / 0,462 / −0,115 |

Seeds : A1 0,825/0,690/0,376/0,250/0,290 ; A2 0,352/0,376/−0,011/0,533/0,377 ;
A3 0,230/0,287/0,103/0,165/0,309 ; A4 0,240/0,655/0,568/0,520/0,398.

**Verdict A** : arrêt MSE > arrêt val IC aux deux lr ; lr 2e-3 > 3e-4 → meilleure config = A1
(0,915 ; DSR@59 0,723 ; swap S2 0,610). Le « 1,015 » 3-seed de la nuit 1 était chanceux
(seeds 3–4 : 0,250 / 0,290). Le correctif `min_epochs` a supprimé le verrouillage époque 1 ✓.

## Exp B — features d1exog (47 base élaguées + 49 D1 + 17 exog OROCHI causaux), lr 2e-3, arrêt MSE, 5 seeds

| id | SR net | t_hac | α t | β | IC (t) | IC reb | DSR@59 | folds | turn | S1 / S2 | FX / Indices / Métaux |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---|
| **B** | 0,768 | 3,34 | 1,90 | 0,288 | 0,0646 (3,74) | 0,0592 | 0,541 | 0,85/1,01/0,29/2,28/−0,15 | 1,36 | 0,540 / 0,421 | +0,150 / +0,511 / −0,149 |

Seeds : 0,289 / 0,417 / 0,835 / 0,080 / 0,467. **Verdict B** : IC un peu mieux (0,0646 vs 0,0599)
mais portefeuille moins bon (SR 0,768 vs 0,915 ; α t 1,90 vs 2,57 ; β 0,288 ; 5e fold négatif ;
métaux −0,149 ; S2 0,421) → d1exog n'améliore pas A1. Features dispo (`scripts/night2_features.py`).

## Exp C — loss IC cross-sectionnelle différentiable (`--loss-mode ic`), base 54, lr 2e-3, arrêt MSE, 5 seeds

| id | SR net | t_hac | α t | β | IC (t) | IC reb | DSR@59 | folds | turn | S1 / S2 | FX / Indices / Métaux |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---|
| **C** | 0,444 | 2,02 | −0,71 | 0,631 | **0,0859** (3,87) | 0,0784 | 0,202 | −0,41/0,67/0,68/0,71/0,80 | 1,08 | 0,292 / 0,201 | −0,022 / +0,343 / +0,035 |

Seeds : 0,250 / 0,305 / 0,632 / 0,640 / 0,571. **Verdict C** : IC le plus élevé de toutes les
configs (0,0859 ; t 3,87) mais α t **négatif** (−0,71) et β 0,631 → l'IC est porté par le facteur
marché, le portefeuille perd l'alpha ; turnover plus faible (1,08). La loss d'utilité nette coût-aware
(2e partie de C) n'est pas codée.

## Ce qui reste
- **Exp D** (hybride Transformer + specialists_pooled) : nécessite de régénérer `out/preds_v3_rank_s0`
  (exp_v3_rank.py) puis `exp_v3_specialists.py` (absent de out/), puis rangs percentiles 50/50, 70/30, 30/70.
- **Exp E** (FiLM régime macro / attention hiérarchique / MoE par classe) : à coder.
- Loss utilité nette coût-aware (C2).

## Infra (leçon)
Windows ne bride pas le GPU (powercfg AC 100 %, aucun throttle actif ; charge lourde → 1545–1590 MHz).
Le modèle (7 425 params) laisse la carte en P8/300 MHz : **lancer 5 processus (1 par seed) en
parallèle → 63–98 % util, 1875–1905 MHz** (un run 5 seeds ≈ 15–30 min). RAM : ~0,7 Go/processus ;
5 processus B sont morts une fois (sans traceback) → reprendre avec `--skip-train` (relance les folds manquants).

## Reprise
```
cd D:/SKULD
PY=D:/SKULD/.venv/Scripts/python.exe
# D : $PY scripts/exp_v3_rank.py   puis   $PY scripts/exp_v3_specialists.py
#     puis combinaison des rangs percentiles par date (night2_hybrid.py, à écrire)
# E : FiLM / MoE dans panel_tf_night (à coder)
# évaluation : $PY scripts/night_eval.py --preds-dir out/night2_<X> --tag <X> --n-trials <N> --out reports/night2_<X>_eval.json
```
