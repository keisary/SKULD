# SKULD v3 — Phase 3.1 : Panel MLP / DeepSets + contexte (approche A2, h=20)

Statut : **fait** — signal de rang réel mais économiquement marginal ; gates non passés ;
3.2 (Transformer) lancé conditionnellement pour la raison explicite du § 6.
Script : `scripts/exp_v3_panel_mlp.py` ; rapport : `reports/exp_v3_panel_mlp.json` ;
modèle : `src/skuld/models_v3/panel_mlp.py` ; tests : `tests/test_panel_mlp_v3.py`.

## 1. Environnement (fait vérifié, pas une hypothèse)

`torch` **n'est pas installé** dans `D:/SKULD/.venv` (`Lib/site-packages` sans `torch` /
`torch-*.dist-info` ; `import torch` → `ModuleNotFoundError`) et `pip` est interdit par les
règles du chantier. Le Panel MLP/DeepSets est donc implémenté en **NumPy pur** (float32,
backprop manuelle, Adam, seeds déterministes, gradient vérifié par différences finies dans
`tests/test_panel_mlp_v3.py`). Math identique à un équivalent PyTorch ; aucun package ajouté.

## 2. Protocole (identique à A1)

- Panel `data/panel_v3/1d/*.parquet` : 31 codes, 140 583 lignes, 54 features `FEATURES_V3`.
- Walk-forward `FOLDS_1D_V3` (f1 2017-18 … f5 2025-26), split `skuld.splits.split_panel` avec
  purge h=20, `ix = groupby(code).cumcount()` après tri (code, ts).
- Train : `rv_20` et `rv_60` finis, `rv_20 > 0`, cible finie (même filtre que A1) ; validation
  interne chronologique = 15 % finaux du train purgé (`inner_val_split`), early stopping MSE.
- Test : `scale = rv_20 × √20 > 0` ; prédiction sur tous les jours du fold.
- Cible : **rang cross-sectionnel continu** `rank_pct(z_h20) − 0.5` par date (équivaut au rang
  de `z_h20_cs = z_h20 − moyenne par date`, transformation monotone).
- Features (54) : 49 features actif → **rang percentile cross-sectionnel par date − 0.5**
  (causal, même-date uniquement) ; 5 `cs_mkt_*` (niveau de marché) → valeur brute.
  **Standardisation z-score apprise sur la tranche fit uniquement** ; NaN → 0.
- **Contexte de date** (61 dims) : moyenne + écart-type cross-sectionnels des 28 features de
  base (`BASE_V3 + NEW_BASE_V3`) + les 5 `cs_mkt_*` bruts.
- Modèle `panel_ctx` : encodeur MLP partagé **54 → 64 → 32** (ReLU), **mean-pooling
  inter-actifs** `p_t = mean_i h_i`, tête MLP `[h_i, p_t, c_t]` (125) **→ 32 → 1** (~11 k
  paramètres). `panel_flat` : même encodeur, sans pooling ni contexte. `panel_ctx_skip` :
  `panel_ctx` + chemin linéaire direct `x → score` (wide & deep, init 0, hors weight decay).
- Optimisation : Adam `lr=3e-3`, weight decay L2 `1e-3` (matrices), mini-lots = blocs de
  **24 dates** contigus mélangés (pooling exact par date), `max_epochs=120`, `patience=25`.
- Seeds **0 et 1** ; évaluation par seed et **ensemble** = moyenne des rangs percentiles par
  date des 2 seeds.
- Harnais `evalp` (`FOLD_BOUNDS = FOLD_BOUNDS_V3`, h=20, q=0.15, `invvol`, `scale`,
  `min_names=10`, spreads `data/spreads_v3.csv`) : IC journalier (HAC lag 19), Sharpe, t_hac,
  alpha t vs EW long, folds, DSR au N compté, coûts ×2/×3, null permutation 100 tirages.

### Pré-sélection d'hyperparamètres (comptée)

Trois configurations inspectées sur le fold f1 (train/val pour deux d'entre elles ; la
première, `lr=2e-3/wd=1e-2`, avait aussi été évaluée sur le test f1 : SR +0.238, IC +0.0077) :
(1) `lr=2e-3, wd=1e-2` → val MSE 0.08323 (≈ variance, sous-apprentissage) ;
(2) `lr=1e-2, wd=0` → val MSE 0.08321, IC val +0.021 ;
(3) `lr=3e-3, wd=1e-3` → val MSE 0.08255, IC val +0.105 → **retenue**.
Ces 3 configurations sont comptées comme 3 essais ; 3 variantes évaluées = 3 essais.
**N compté 3.1 = 6 ; N total A2 (avec 3.2) = 7** (DSR rapportés à N=7).

### Audit de l'artefact d'effondrement (`panel_ctx`)

`panel_ctx` sort un score **constant entre actifs** sur 36/129 dates de rebalancement (seed 0)
et 21/129 (seed 1) : sous L2, les canaux spécifiques actif de la tête s'annulent et le réseau
ne prédit plus que par le contexte de date (l'IC est alors NaN, ignoré par `ic_daily`, et le
portefeuille est construit sur des ex æquo). `panel_flat` et `panel_ctx_skip` n'ont **aucune**
date constante (0/129). `panel_ctx_skip` devait corriger l'effondrement ; il supprime bien les
dates constantes mais généralise moins bien (IC plus faible) — voir tableau. L'artefact est
donc documenté comme une faiblesse d'optimisation de `panel_ctx` (les chiffres de `panel_ctx`
doivent être lus avec cette réserve).

## 3. Résultats (sorties réelles `reports/exp_v3_panel_mlp.json`)

Référence **EW long sur la même fenêtre de test 2017-2026** (128 périodes,
`reports/ew_test_window_v3.json`, `scripts/ew_test_window.py`) : **Sharpe 0.663, t 2.89,
ann 6.42 %, vol 10.2 %, maxDD −19.2 %**, folds 0.19/0.61/0.52/1.32/1.23. (La référence 0.494
de `EXP_BASELINES_V3.md` est l'EW long sur 2003-2026, 307 périodes — pas le même échantillon.)

| modèle | Sharpe | t_hac | α t vs EW | β | Sh. couvert roulant | IC jour (t HAC) | IC reb dates (t) | folds (f1..f5) | ×2 / ×3 | null p95 / max | DSR@7 | turn |
|---|---:|---:|---:|---:|---:|---|---|---|---:|---|---:|---:|
| EW long (même fenêtre) | 0.663 | 2.89 | – | 1 | – | – | – | 0.19/0.61/0.52/1.32/1.23 | 0.663/0.663 | – | – | 0.01 |
| panel_ctx s0 | 0.577 | 1.52 | +1.28 | −0.075 | 0.929 | 0.0531 (2.27) | 0.0316 (0.97) | −0.12/0.95/−0.27/1.27/0.84 | 0.536/0.496 | 0.769/0.951 | 0.699 | 1.06 |
| panel_ctx s1 | 0.438 | 1.88 | +2.29 | −0.082 | 0.746 | 0.0390 (1.90) | 0.0610 (2.57) | −0.01/0.09/0.38/1.28/0.58 | 0.384/0.331 | 0.575/0.859 | 0.501 | 1.29 |
| **panel_ctx ens** | **0.525** | **2.08** | **+1.92** | −0.272 | **1.057** | **0.0471 (2.54)** | **0.0531 (2.59)** | −0.08/0.70/0.38/1.05/0.61 | 0.473/0.420 | 0.560/0.692 | 0.624 | 1.45 |
| panel_flat s0 | 0.459 | 2.81 | −0.49 | +0.811 | −0.318 | 0.0834 (3.63) | 0.0898 (4.25) | 0.10/0.39/0.35/1.37/0.88 | 0.415/0.371 | 0.345/0.421 | 0.525 | 1.14 |
| panel_flat s1 | −0.155 | −0.60 | −1.24 | +0.167 | −0.252 | 0.0385 (1.83) | 0.0262 (1.09) | 0.21/−1.05/−0.08/0.95/−0.11 | −0.214/−0.272 | 0.345/0.620 | 0.028 | 1.18 |
| panel_flat ens | 0.173 | 0.86 | −2.18 | +0.651 | −0.458 | 0.0673 (3.12) | 0.0663 (2.97) | −0.58/0.17/0.33/1.45/0.06 | 0.125/0.078 | 0.358/0.492 | 0.217 | 1.18 |
| panel_ctx_skip s0 | 0.170 | 1.04 | −1.57 | +0.445 | −0.585 | 0.0467 (2.80) | 0.0335 (2.59) | 0.16/0.16/0.56/0.12/−0.10 | 0.102/0.034 | 0.343/0.591 | 0.207 | 1.44 |
| panel_ctx_skip s1 | −0.186 | −1.42 | −1.80 | +0.097 | −0.250 | 0.0258 (1.45) | 0.0054 (0.31) | 0.16/−0.78/−0.01/0.04/−0.36 | −0.257/−0.327 | 0.485/0.751 | 0.024 | 1.41 |
| panel_ctx_skip ens | 0.069 | 0.26 | −0.95 | +0.217 | −0.161 | 0.0420 (2.39) | 0.0219 (1.73) | 0.08/−1.33/0.40/1.29/−0.12 | −0.006/−0.081 | 0.353/0.664 | 0.122 | 1.39 |

- IC jour = sur tous les jours de test du fold (n≈2 500 dates) ; **IC reb dates** = sur les
  seules dates de rebalancement h=20 (129 dates, même définition que A1 `exp_v3_rank.json`) —
  fichier `reports/a2_ic_reb_dates.json` (`scripts/eval_ic_reb.py`).
- IC par fold ensemble `panel_ctx` (jour) : +0.0235 / +0.1029 / −0.0062 / +0.0604 / +0.0556.
- Ensemble `panel_ctx` : ann 4.90 %, vol 10.05 %, maxDD −12.6 % ; null mean 0.142.
- `panel_flat` s0 IC élevé mais `panel_flat` s1 négatif ; `panel_ctx_skip` voit son IC
  s'effondrer de s0 à s1 (0.034 → 0.005 sur dates de rebalancement).

## 4. Lecture

- **Signal de rang réel pour `panel_ctx`** : IC journalier 0.047 (HAC t 2.54 ; t naïf 6.90),
  positif sur 4/5 folds, sur les deux seeds ; IC sur dates de rebalancement 0.053 (t 2.59).
  Concentré sur f2 (0.103) et f4/f5 (~0.06), nul/négatif en f3.
- **Mais économiquement insuffisant** : sur la même fenêtre 2017-2026, le portefeuille
  long/short fait **Sharpe 0.525 < EW long 0.663** ; alpha vs EW +5.6 bps/période (≈ +7 %/an)
  mais **α t = 1.92 < 2** ; β = −0.27 (une partie du gain vient de la couverture du marché).
  Le Sharpe couvert roulant (1.06, t 3.19) est un diagnostic encourageant, pas le gate.
- **DSR / null** : DSR à N=7 = **0.624 < 0.95** ; null permutation par date p95 0.560 > 0.525
  (max 0.692) → **non significatif** au seuil 5 %.
- **Coûts** : ×2 → 0.473, ×3 → 0.420 (turnover 1.45) : dégradation nette.
- **Seeds** : dispersion 0.577 vs 0.438 en Sharpe, α t 1.28 vs 2.29 → instabilité.
- **Validation interne** : meilleure MSE de val 0.0825-0.0834 vs variance cible 0.0832
  (ΔR² ≈ 0.002-0.008) → le réseau ne réduit presque pas l'erreur au carré ; apport dans
  l'ordre (IC), pas dans le niveau.
- **Ablations** : sans contexte ni pooling (`panel_flat`), l'IC est plus élevé pour s0 mais
  β = +0.65 → alpha t −2.18, instable entre seeds (SR +0.459/−0.155) ; avec skip linéaire
  (`panel_ctx_skip`), l'effondrement disparaît mais l'IC chute (0.022 sur dates de
  rebalancement) et le portefeuille est nul (SR 0.069, α t −0.95). Le contexte + mean-pooling
  reste la variante la moins mauvaise, sans suffire.
- **Approche 1** : tourne en parallèle dans `wt/v3-a1`. Instantané non final lu dans
  `D:/SKULD_wt/v3-a1/reports/exp_v3_rank.json` (commit 4c91fcb, 2.1 seule) : lambdarank
  SR −0.250, IC (reb dates) −0.012 ; contrôle MSE SR +0.226. A1 a depuis produit
  `exp_v3_specialists.json`, `exp_v3_dir.json`, `exp_v3_dist.json` (non relus ici) et n'a pas
  encore de pipeline/verdict final. Comparaison définitive en 3.3.

## 5. Verdict 3.1

- **Ne bat pas l'EW long** sur le même échantillon (0.525 vs 0.663 Sharpe), **ne passe pas**
  α t > 2 (1.92), DSR ≥ 0.95 (0.624), null (p95 0.56 > 0.525), ni la tenue aux coûts ×2/×3
  (0.47/0.42).
- **Montre néanmoins un signal de rang** (IC 0.047, t 2.54, 4/5 folds) qu'un modèle linéaire
  simple retrouve aussi (diagnostic OLS ridge f1 : IC val 0.058, t 3.0, R² ≈ 0).
- Décision : 3.2 lancé **conditionnellement** (§ 6) pour tester si l'information temporelle
  (séquence 60 j) + l'attention cross-actifs extraient mieux ce signal que la photo
  instantanée du Panel MLP. Verdict comparatif en 3.3 (`docs/EXP_V3_APPROACH2.md`).

## 6. Pourquoi 3.2 est lancé (raison explicite)

Le brief conditionne 3.2 à « 3.1 montre un signal (IC > 0, ou baisse d'erreur réelle) ». Ici :
IC 0.047 avec t HAC 2.54 et positif sur 4/5 folds — signal de rang réel, au-dessus du bruit ;
baisse de MSE de validation réelle mais faible (0.0825 vs 0.0832). 3.2 est donc lancé avec
l'objectif précis : tester si un encodeur temporel (auto-attention sur 60 jours) + attention
cross-actifs par date améliore l'IC/le Sharpe par rapport au Panel MLP, et non pour « faire de
l'IA » sans hypothèse.

## 7. Limites

- Torch absent → NumPy pur (pas de GPU, pas de dropout) ; capacité volontairement petite.
- Un seul jeu d'hyperparamètres retenu (3 configs inspectées, comptées) — pas de grid search.
- Cible rang continu (MSE) ; une cible quantile K=5 (comme le lambdarank A1) n'a pas été testée.
- `panel_ctx` souffre de dates à score constant (§ 2, audit) : ses chiffres de portefeuille
  sont à lire avec cette réserve ; l'ablation `panel_ctx_skip` ne rétablit pas le signal.
- Coûts = proxy Dukascopy pré-2017 (`spreads_v3.csv`, financement 0) : optimistes pour un
  long/short tenu 20 jours.

## 8. Essais comptés (à reporter dans `docs/TRIALS_V3.md` par l'orchestrateur)

| # | essai | résultat (ensemble) |
|---|---|---|
| 1 | `panel_ctx` — Panel MLP/DeepSets + mean-pooling + contexte de date | IC 0.0471 (t 2.54), SR 0.525, α t 1.92, DSR@N 0.624 |
| 2 | `panel_flat` — ablation MLP partagé sans pooling ni contexte | IC 0.0673 (t 3.12), SR 0.173, α t −2.18 |
| 3 | `panel_ctx_skip` — `panel_ctx` + skip linéaire (corrige l'effondrement) | IC 0.0420 (t 2.39), SR 0.069, α t −0.95 |
| 4-6 | pré-sélection hyperparamètres (train/val fold f1, 3 configs lr/wd ; 1 retenue) | cf. § 2 |

**N compté 3.1 = 6 ; N compté A2 (3.1 + 3.2) = 7.**
