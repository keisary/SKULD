# SKULD v3 — Phase 3.3 : synthèse approche A2 (réseau panel multi-actifs)

Statut : **fait** — 3.1 (Panel MLP/DeepSets + contexte) et 3.2 (Transformer temporel +
attention cross-actifs, conditionnel) évalués sur le harnais v3, même protocole qu'A1 ;
verdict comparatif ci-dessous. Aucun fichier partagé modifié (`src/skuld/{features_v3,
universe_v3,splits_v3,evalp}.py`, `data/spreads_v3.csv`, `docs/TRIALS_V3.md` intacts) ;
la décision finale d'architecture reste à l'orchestrateur.

## 1. Livrables

- 3.1 : `src/skuld/models_v3/panel_mlp.py`, `scripts/exp_v3_panel_mlp.py`,
  `reports/exp_v3_panel_mlp.json`, `docs/EXP_V3_PANEL_MLP.md`,
  `tests/test_panel_mlp_v3.py`.
- 3.2 : `src/skuld/models_v3/panel_tf.py`, `scripts/exp_v3_panel_tf.py`,
  `reports/exp_v3_panel_tf.json`, `docs/EXP_V3_PANEL_TF.md`,
  `tests/test_panel_tf_v3.py`.
- Utilitaires : `scripts/ew_test_window.py` → `reports/ew_test_window_v3.json` (EW long sur
  la même fenêtre 2017-2026) ; `scripts/eval_ic_reb.py` → `reports/a2_ic_reb_dates.json`
  (IC sur dates de rebalancement, déf. A1 + audit des dates à score constant).
- Prédictions OOF : `out/preds_v3_panel_mlp/h20/` et `out/preds_v3_panel_tf/h20/` (gitignoré).

**Environnement (vérifié)** : `torch` n'est pas installé dans `D:/SKULD/.venv` et `pip` est
interdit → les deux réseaux sont implémentés en **NumPy pur** (float32, backprop manuelle
vérifiée par gradient numérique, Adam, seeds déterministes). Python 3.13.3, numpy 2.5.5,
pandas 3.1.2. Tests verts (`pytest tests -q -p no:warnings`).

## 2. Tableau comparatif (même harnais : folds v3, h=20, q=0.15 invvol, spreads v3, 128 périodes)

| modèle | SR | t_hac | α t vs EW | β | Sh. couvert roulant | IC jour (t) | IC reb (t) | folds (f1..f5) | ×2 / ×3 | null | DSR |
|---|---:|---:|---:|---:|---:|---|---|---|---:|---|---:|
| **EW long 2017-26** (réf. même fenêtre) | 0.663 | 2.89 | – | 1 | – | – | – | 0.19/0.61/0.52/1.32/1.23 | 0.663/0.663 | – | – |
| EW long 2003-26 (réf. `EXP_BASELINES_V3`, autre échantillon) | 0.494 | 2.62 | – | 1 | – | – | – | 0.19/0.61/0.52/1.32/1.23 | 0.494/0.494 | – | – |
| **A2 3.1 `panel_ctx` ens** | 0.525 | 2.08 | +1.92 | −0.272 | 1.057 (t 3.19) | 0.0471 (2.54) | 0.0531 (2.59) | −0.08/0.70/0.38/1.05/0.61 | 0.473/0.420 | **non** (p95 0.560 > 0.525) | 0.624 |
| A2 3.1 `panel_flat` ens (ablation) | 0.173 | 0.86 | −2.18 | +0.651 | −0.458 | 0.0673 (3.12) | 0.0663 (2.97) | −0.58/0.17/0.33/1.45/0.06 | 0.125/0.078 | non | 0.217 |
| A2 3.1 `panel_ctx_skip` ens (ablation) | 0.069 | 0.26 | −0.95 | +0.217 | −0.161 | 0.0420 (2.39) | 0.0219 (1.73) | 0.08/−1.33/0.40/1.29/−0.12 | −0.006/−0.081 | non | 0.122 |
| **A2 3.2 `panel_tf` ens** | **0.737** | **3.36** | +1.53 | +0.465 | 0.318 (t 0.98) | **0.0630 (2.95)** | **0.0803 (4.41)** | **0.46/1.02/0.47/1.48/0.24** | 0.674/0.610 | **oui** (max 0.485 < 0.737) | 0.807 |
| A1 2.1 `rank_lambdarank` (instantané, non final) | −0.250 | −0.65 | −0.07 | −0.177 | −0.166 | – | −0.012 (−0.66) | 0.93/0.19/−2.24/0.62/−1.14 | −0.326/−0.403 | non | 0.008 |
| A1 2.1 `mse_control` (instantané, non final) | 0.226 | 1.13 | −0.12 | +0.287 | −0.435 | – | 0.0455 (2.58) | 1.30/−0.02/0.44/0.67/−0.55 | – | non | 0.185 |
| A1 2.1 `lambdarank_fix300` (instantané, non final) | 0.318 | 0.93 | +1.37 | −0.349 | 0.749 | – | 0.0143 (0.48) | 0.97/0.69/−1.59/1.65/−0.37 | – | non | 0.204 |

Colonnes DSR : `dsr_counted` au N compté de chaque rapport — A2 : N=7 (total A2) ; A1 : N=13
au moment de la lecture. IC reb = IC sur les seules dates de rebalancement (déf. A1) ;
IC jour = tous les jours de test (~2 500 dates).
Sources : `reports/exp_v3_panel_mlp.json`, `reports/exp_v3_panel_tf.json`,
`reports/ew_test_window_v3.json`, `reports/a2_ic_reb_dates.json` ; A1 =
`D:/SKULD_wt/v3-a1/reports/exp_v3_rank.json` (lu le 24/12 ; **A1 tourne encore** : les
fichiers `exp_v3_specialists.json`, `exp_v3_dir.json`, `exp_v3_dist.json` existent dans son
worktree mais n'ont pas été relus ici et son pipeline/verdict 2.5 n'est pas encore écrit —
la comparaison définitive A1 vs A2 appartient à l'orchestrateur).

## 3. Verdict A2

1. **3.1 (Panel MLP/DeepSets + contexte)** : signal de rang réel (IC 0.047 journalier,
   t HAC 2.54 ; IC reb dates 0.053, t 2.59 ; 4/5 folds positifs) mais **économiquement
   insuffisant** : Sharpe 0.525 < EW 0.663 (même fenêtre), α t 1.92 < 2, DSR@7 0.624 < 0.95,
   null non passé (p95 0.560 > 0.525), coûts ×2/×3 0.47/0.42. Les ablations ne sauvent pas :
   sans contexte/pooling (`panel_flat`, β +0.65) et avec skip linéaire (`panel_ctx_skip`,
   IC 0.022 reb) font pire. Réserve documentée : `panel_ctx` sort un score constant sur
   36/129 (s0) / 21/129 (s1) dates de rebalancement (canaux actif annulés sous L2).
2. **3.2 (Transformer temporel 60 j + attention cross-actifs)** : **meilleur modèle A2**.
   Il améliore tout par rapport à 3.1 : IC 0.063 journalier (t 2.95) / 0.080 reb dates
   (t 4.41), Sharpe 0.737 (t 3.36), folds 5/5 positifs, null passé (obs 0.737 > max 0.485),
   ×2/×3 0.674/0.610, turnover 1.33, maxDD −9.3 %. **Mais** : β = +0.465 (t 12.25) →
   alpha vs EW +1.65 bps/période, **α t = 1.53 < 2** ; Sharpe couvert roulant 0.318 < 0.5 ;
   DSR@7 = 0.807 < 0.95 ; dispersion entre seeds (SR 0.459 vs 0.745) ; ΔR² de validation
   faible (~0.01). Le gain de Sharpe vs EW est donc pour une part une exposition marché
   (β), pas un alpha démontré.
3. **Vs A1 (instantané 2.1, non final)** : les deux modèles A2 (surtout `panel_tf`) battent
   les têtes 2.1 d'A1 sur le harnais (meilleure tête A1 : `lambdarank_fix300` SR 0.318,
   IC reb 0.014 ; `mse_control` SR 0.226, IC reb 0.046 ; `lambdarank` SR −0.250). Mais A1
   n'a pas fini (spécialisés, directionnel, distribution, pipeline 2.5) : **comparaison
   finale à faire par l'orchestrateur** avec `docs/EXP_V3_APPROACH1.md`.
4. **Gate G_a2** (ROADMAP : « approche 2 bat approche 1 sur le harnais ; sinon pas
   retenue ») : A2 bat l'instantané A1 2.1, mais **aucun modèle A2 ne passe tous les
   critères pré-enregistrés** (α t > 2, Sharpe couvert roulant > 0.5, DSR ≥ 0.95). Si
   l'orchestrateur retient une piste A2, `panel_tf` est le candidat, avec réserve explicite
   « beta-driven » et validation complémentaire (construction β-neutre, Phase 4) ; sinon
   le verdict est « pas d'apport démontré d'alpha indépendant du marché ».

## 4. Essais comptés (à reporter dans `docs/TRIALS_V3.md` par l'orchestrateur)

| # | essai (A2) | résultat clé (ensemble) |
|---|---|---|
| 1 | `panel_ctx` (Panel MLP/DeepSets + mean-pooling + contexte) | IC 0.0471 (t 2.54), SR 0.525, α t 1.92, DSR@7 0.624 |
| 2 | `panel_flat` (ablation sans pooling ni contexte) | IC 0.0673 (t 3.12), SR 0.173, α t −2.18 |
| 3 | `panel_ctx_skip` (ablation + skip linéaire) | IC 0.0420 (t 2.39), SR 0.069, α t −0.95 |
| 4-6 | pré-sélection hyperparamètres 3.1 (train/val f1, 3 configs lr/wd, 1 retenue) | cf. `EXP_V3_PANEL_MLP.md` § 2 |
| 7 | `panel_tf` (Transformer temporel 60 j patches 5 j + attention cross-actifs) | IC 0.0630 (t 2.95) / reb 0.0803 (t 4.41), SR 0.737, α t 1.53, DSR@7 0.807, null passé |

**N compté A2 = 7.** Références non comptées : EW long, baselines, σ_combo, diagnostic OLS
f1 (non évalué sur le harnais), benchmark EW même fenêtre.

## 5. Limites et suites suggérées

- Torch absent → NumPy pur, CPU, petit modèle, pas de dropout ; les résultats sont ceux de
  cette implémentation (pas d'équivalent GPU testé).
- Coûts = proxy Dukascopy pré-2017, financement 0 → optimistes pour un long/short 20 j ; le
  verdict négatif de 3.1 et la réserve β de 3.2 ne peuvent que s'accentuer avec des coûts
  réels (étape 4.2).
- Un seul jeu d'hyperparamètres par variante (pas de grid search), seeds 0/1 seulement.
- Suite possible (hors périmètre 3.3) : `panel_tf` avec poids β-neutres ou pénalisation β,
  entraînement sur cible dé-β-isée, seeds 2-3, comparaison directe au pipeline A1 final.
