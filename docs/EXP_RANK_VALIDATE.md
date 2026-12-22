# W1d — validation finale de P1_rank : null permutation + sensibilité (wt/w1d-valid)

Branche `wt/w1d-valid` (depuis phase2 `b58a4ad`), non mergée. Code : `scripts/exp_rank_validate.py` ; rapport : `reports/exp_rank_validate.json`. **N=203** (199 + 4 variantes de sensibilité h5, `docs/TRIALS.md`).

## Dispositif

- Réentraînement seed 0 par sous-processus (`exp_rank_cs.py --seed 0 --out-preds out/preds_rank_s0 --skip-portfolio`, 79 s) ; réplication du publié : **Sharpe 2.287682** vs 2.288 (écart 1.8e-5 = arrondi), t 6.44, α t 6.26, couvert 2.291, turnover 0.31, folds 5/5.
- **Null permutation** (méthode `robustness_portfolio_v2.py`, pas `evalp.permutation_null` qui reste en `invvol` sans projection β/classes) : score EMA_5 mélangé **au sein de chaque date** sur les 572 dates de rebalance × 59 noms (33 046 lignes), 100 tirages (graines 1000+i), poids `proj_beta_cls` q=0.15 reconstruits, mêmes coûts ×1 → Sharpe net.
- **Sensibilité** (pré-enregistrée, une variation à la fois autour de h5 / q=0.15 / hl=5) : q ∈ {0.10, 0.20} (hl=5), hl ∈ {3, 10} (q=0.15) ; comptabilité `exp_rank_consol.eval_variant` (Harness `exp_cs_seed1`, univers 59, proj_beta_cls, coûts ×1) ; 4 essais comptés.

## Null permutation (h5, 100 tirages)

| mesure | Sharpe |
|---|---:|
| observé P1_rank h5 | **+2.288** |
| null moyenne | −1.061 |
| null écart-type | 0.299 |
| null p95 | −0.572 |
| null min / max | −1.955 / **−0.279** |
| tirages ≥ observé | 0 / 100 |

Le max du null (−0.279) est à **2.57** unités de Sharpe sous l'observé ; distribution entièrement négative (la permutation détruit le score et laisse la rotation et les coûts). → 2.288 hors du null.

## Sensibilité (h5, comptée, DSR@203)

| variante | Sharpe | Δ vs base | t_hac | α t | couvert | turnover | folds + | DSR@203 | critère |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| base (q=0.15, hl=5) | 2.288 | – | 6.44 | 6.26 | 2.291 | 0.31 | 5/5 | – | passe |
| q=0.10 | **2.515** | +0.228 | 6.95 | 6.64 | 2.562 | 0.30 | 5/5 | 1.000 | passe |
| q=0.20 | **1.997** | −0.291 | 5.60 | 5.51 | 2.049 | 0.30 | 5/5 | 1.000 | passe |
| hl=3 | **2.286** | −0.002 | 6.22 | 6.04 | 2.308 | 0.36 | 5/5 | 1.000 | passe |
| hl=10 | **2.380** | +0.093 | 6.55 | 6.34 | 2.396 | 0.25 | 5/5 | 1.000 | passe |

Folds q=0.10 : 1.14/2.28/2.91/2.69/3.34 · q=0.20 : 0.74/1.14/2.52/3.15/2.34 · hl=3 : 0.70/1.34/2.68/3.47/3.00 · hl=10 : 1.31/1.19/2.92/3.18/2.88.

## Lecture

- Le null n'atteint jamais le niveau publié : max −0.279 vs obs 2.288 (0/100 tirages ≥ observé) → le résultat n'est pas un artefact de la permutation des scores dans la date.
- **3 variantes sur 4 restent > 2** (q=0.10 2.515, hl=10 2.380, hl=3 2.286) ; q=0.20 tombe à 1.997 (−0.291) mais satisfait le critère (α t 5.51, couvert 2.049, folds 5/5) → peu sensible à hl, un peu plus à q (top/bottom 20 % dilue).
- q=0.10 dépasse la base (+0.228) : non retenu (config pré-enregistrée conservée, pas de re-sélection) ; hl=3 monte le turnover (0.36), hl=10 le baisse (0.25, +0.093) → base hl=5 conservée.

## Verdict

**P1_rank passe** : hors du null de permutation sur 100 tirages (max −0.279 vs 2.288), 3/4 variantes de sensibilité > 2 et 4/4 au critère (α t > 2, couvert > 0.5, folds 5/5, DSR@203 1.000).

Commande : `D:/SKULD/.venv/Scripts/python.exe scripts/exp_rank_validate.py --root D:/SKULD` (187 s, entraînement compris) puis `--skip-train` (≈ 108 s).
