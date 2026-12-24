# SKULD v3 — Phase 3bis : approche A2 en PyTorch sur GPU (Transformer panel) + évaluation bêta-neutre

Worktree `wt/v3-a2g` (issu de main `0c5f22c`), **torch 2.6.0+cu124** installé dans
`D:/SKULD/.venv` (`cuda available: True`, GTX 1660 Ti, capability 7.5).
Code : `src/skuld/models_v3/panel_tf_torch.py`, `scripts/exp_v3_panel_tf_torch.py`,
tests `tests/test_panel_tf_torch_v3.py` (6 verts, dont parité CPU/CUDA).
Rapports : `reports/exp_v3_panel_tf_torch.json` (ListNet) et `reports/exp_v3_panel_tf_torch_mse.json`
(MSE). Folds v3, h=20, 128 périodes, seeds 0/1/2, early stop sur validation interne chronologique
(MSE), même harnais qu'A1/A2 ; **N compté : 22 → 23 essais** (voir § Essais comptés).

## Pourquoi ce run

La version A2 de la Phase 3 (docs/EXP_V3_APPROACH2.md) avait été codée en **NumPy sur CPU** parce
que torch n'était pas dans le venv (erreur : il fallait l'installer). Torch installé, le port
PyTorch GPU a été fait — et a révélé un **confondant** : le port a tourné en perte **ListNet**
(lambdarank-like), alors que la version CPU utilisait une **perte MSE** sur le rang. Résultat
ListNet : négatif. Relancé avec `--loss-mode mse` : résultats ci-dessous.

## Résultats — torch GPU, loss MSE, 3 seeds (folds v3, h=20)

| run | Sharpe | t_hac | α t | β | couvert roulant | IC (jour) | IC (reb) | folds | DSR@22 |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| seed 0 | 0.825 | 2.12 | 1.62 | 0.051 | 0.929 | 0.0606 (t 3.64) | 0.0628 | 5/5 | 0.792 |
| seed 1 | 0.690 | 2.04 | 1.57 | 0.062 | 0.629 | 0.0293 (t 1.73) | 0.0343 | 5/5 | 0.612 |
| seed 2 | 0.376 | 1.52 | −0.12 | 0.472 | −0.087 | 0.0744 (t 4.30) | 0.0784 | 5/5 | 0.252 |
| **ensemble {0,1,2}** | **1.015** | **3.62** | **3.39** | **0.261** (t 4.74) | **0.982** | **0.0699 (t 4.12)** | **0.0829 (t 4.75)** | **5/5** (0.24/1.22/0.88/1.24/1.45) | **0.917** |

- Ensemble : rendement 5.7 %/an, vol 5.7 %, maxDD −5.9 %, turnover 1.41, 128 périodes,
  `null_perm` 100 tirages : max 0.607 < 1.015 (p ≈ 0.01) ; coûts ×2 **0.944**, ×3 **0.872**.
- Comparaison :
  - **CPU NumPy (MSE)** : SR 0.737, α t 1.53, β 0.465 ;
  - **GPU torch ListNet** : SR −0.35 (ensemble), IC −0.05 ;
  - **GPU torch MSE** : SR 1.015, α t 3.39, β 0.261.
- Lecture : le passage à torch + MSE fait **franchir α t > 2 pour la première fois** (3.39) et
  fait tomber β de 0.465 à 0.261 (l'ensemble des 3 seeds diversifie). **DSR@22 = 0.917 < 0.95**
  (à N=23 ce sera un peu plus bas) → **le gate G_rank n'est pas encore passé sur le DSR**, mais
  c'est le premier candidat qui satisfait α t > 2, folds 5/5, IC t > 2, null et ×2/×3.
- Évaluation bêta-neutre (`proj_beta_cls`) : exécutée pour la version ListNet (petite alpha pour
  seeds 1/2, loin du gate) ; non relancée pour la variante MSE (`--skip-beta-neutral`).

## Essais comptés

1. Port torch de la variante ListNet (1) — N 20→21
2. Évaluation bêta-neutre ListNet (1) — N 21→22
3. **Variante torch loss MSE** (1) — N 22→**23**

## Limites

- Un seul jeu d'hyperparamètres pour la variante MSE (lr 2e-3, wd 1e-3, batch 16 dates, 30 épochs
  max, patience 8) ; pas de recherche.
- DSR sous le seuil ; la sensibilité (q, hl, K, seeds > 3, sous-périodes) et le null/SPA restent
  à faire en Phase 4.
- Le run MSE a été lancé avec `--skip-beta-neutral` ; l'évaluation bêta-neutre de cette variante
  reste à faire.
