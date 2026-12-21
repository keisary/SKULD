# Direction binaire `P(r_h > 0)` — pourquoi ça échoue, quoi faire

Recherche phase 2 (2026-12-21). Tête ① b) `p_dir` : LightGBM binaire, 42 features + 20 features cross-sectionnelles + `code`/`cls` catégoriels, 93 instruments 1d, 5 folds
purgés 2016-2026. Échantillon OOS : 230 470 / 230 098 / 228 703 lignes à h = 1 / 5 / 20 (les 93×h lignes de queue sans label, `dir_h = -3`, sont exclues). Chaque chiffre
cite le fichier produit par un script de `_scratch/research_dir/` ; commandes en §6.

## 1. Diagnostic

### (a) Features : un signal réel, mais minuscule

- Meilleures features seules à h=1 (IC cross-sectionnel vs `z_h`, t NW ; diag1.json) : `lower_wick` −0.0198 (t −4.9), `upper_wick` +0.0144 (t +3.6), `ret_1` −0.0121 (t
  −3.0), `oc_ret` −0.0121 (t −3.0), `range_ratio_20` +0.0084 (t +2.7). Aucune n'atteint |IC| 0.03 ; meilleur AUC cross-sectionnel 0.507 (`upper_wick`, t 2.5) ; meilleur
  AUC temps-série par instrument 0.509 (`upper_wick`, t +6.8 contre 0.5). À h=5 et h=20 le classement change (`cs_rv_20` +0.020 / +0.028, t 2.6 / 1.9) mais les bornes
  sont les mêmes : |IC| ≤ 0.03, AUC ≤ 0.512.
- Le GBM agrège ces micro-signaux : AUC poolée 0.5324 / 0.5181 / 0.5224. Mais le R²_oos de `z_h` sur `mu_z` vaut 0.30 % / 0.06 % / 0.44 % (vs zéro ; 0.28 % / −0.03 % /
  0.08 % vs moyenne ; négatif sur f2 à h=1 ; summarize.json) — l'ordre de grandeur d'une prédiction de rendement quotidien.
- Le pipeline apprend : test sanity (même code, signal synthétique injecté) → AUC 0.803 à SNR 0.6 et 0.643 à SNR 0.25 (`synth` 2e importance derrière `code`). Pas de bug d'apprentissage.
- Autocorrélation (diag1.json) : ac1 moyen −0.0395 (médiane −0.0375 ; 16 % des instruments positifs ; 48 % significatifs à 1.96/√n), ac2 +0.0069, ac5 +0.0026, ac20
  −0.0017 ; VR(5) 0.934, VR(20) 0.872 (100 % des instruments < 1). Léger retour à la moyenne multi-jours : seul « edge » temporel, déjà dans `ret_1`, `oc_ret`,
  `zscore_20`.

### (b) Label : `1{r_h > 0}` est dominé par la dérive par instrument

- 73.1 % des instruments ont un rendement moyen positif ; le taux de base varie de 0.415 à 0.605 (h=1), 0.429 à 0.705 (h=5), 0.377 à 0.757 (h=20) ; l'écart-type
  inter-instruments des dérives est de 3.9 / 18.7 / 74.9 bps pour un |r| moyen de 85.8 / 193.5 / 391.7 bps (diag1.json).
- Un modèle sans aucune feature — taux de base par instrument lissé vers le global (k=1000) — obtient 0.69266 / 0.69121 / 0.68900. Il **bat la tête binaire à h=5
  (0.69221) et h=20 (0.69206)** ; à h=20 la tête est même 0.0001 nat sous le taux de base global (diag3.json, blend.json). La tête dépense sa capacité sur un composant
  que la dérive explique mieux qu'elle.
- Plafond de la dérive : un oracle qui connaîtrait le taux de base de chaque instrument sur la période de test (look-ahead) plafonne à 0.69191 / 0.68906 / 0.68366, AUC
  0.524 / 0.543 / 0.568 (summarize.json). Aucune feature ne peut dépasser ça par la seule dérive.
- Le coût n'est pas la cause : |r| < spread médian (3.0 bps) pour 9.3 % / 4.5 % / 2.3 % des lignes, < 2×spread pour 16.5 / 8.4 / 4.4 % (diag1.json). Le label n'est pas
  noyé par les petits mouvements : il est à 50/50 avec une dérive hétérogène selon l'instrument.

### (c) Modèle / optimisation : la capacité n'est pas le goulot

- Early stopping : la tête de production s'arrête à 12-90 itérations sur 600 à h=1, 2-25 à h=5, 1-19 à h=20 (f1 : 12 / 2 / 1 ; exp_h*.json). La validation dit « plus rien
  à apprendre » après quelques arbres.
- `code` est la 1re importance en gain (16.5 % du gain, 110 splits, h=1/f1 ; ablation.json) mais c'est de la capacité brûlée : `code` permuté au hasard = 24.3 % du gain,
  198 splits, AUC 0.5303 (vs 0.5348) ; `code` retiré = AUC 0.5331, log-loss 0.69093 (meilleur que 0.69122). Sur les 5 folds, retirer `code` est neutre (gain +0.00179 vs
  +0.00187 ; AUC 0.5327 vs 0.5324 ; exp_h1.json). L'importance de `code` ne mesure pas une information sur les dérives : c'est du surapprentissage.
- `p_dir` est une reformulation de la tête de rendement : corr(p_dir, `mu_z`) = 0.834 (h=1) ; R² de `p_dir` sur `mu_z`+`qz_50` = 0.783 / 0.658 / 0.565 ; la volatilité
  prédite n'explique que 0.067 / 0.021 / 0.074 (corr 0.21 / 0.07 / 0.19 ; diag2.json). **La tête binaire n'est pas dominée par sa prédiction de vol** : elle l'est par
  `mu_z`/`qz_50`, qui n'ont presque pas de signal (R²_oos 0.30 %). En revanche la tête triple-barrière est pilotée par la vol : corr(`p_tb_hold`, vol_pred) = −0.765 /
  −0.756 / −0.633, ce qui explique ses +4-6 pts d'accuracy (summarize.json).
- Distribution de `p_dir` : moyenne 0.506 / 0.512 / 0.518, écart-type 0.037 / 0.031 / 0.031 ; 55.7 / 66.7 / 53.2 % des probabilités à moins de 0.02 de 0.5 (87 / 90 / 88 %
  à moins de 0.05) ; ECE 0.0053 / 0.0091 / 0.0139 ; Brier skill vs base 0.37 % / 0.08 % / −0.01 % ; reliability monotone (décile 0 : p 0.449 → y 0.455 ; décile 9 : p
  0.582 → y 0.569 à h=1). Un shrink α=0.75 ne gagne que 0.00004 nat (diag2.json). Modèle bien calibré et quasi constant.

### (d) Évaluation : ce qui est mesuré n'est pas ce qu'on cherche

- Le log-loss poolé contre un scalaire `base_p_dir` crédite la tête pour la dispersion inter-instruments des taux de base — de la dérive, pas du conditionnel. Preuve : la
  dérive seule fait mieux à h≥5 (§b).
- Gain à h=1 : +0.00187 nat (t NW −2.42, p≈0.016), 5/5 folds positifs. Mais 95.4 % de ce gain vient de `fx_cross` (n=110 109, +0.00374, AUC 0.544) ; index +7 %, crypto +4
  %, fx +1 %, metal 0 %, bond −3 %, commodity −4 % (décomposition exacte de diag2.json). À h=5 (net +0.00039) : index +0.00287 et fx_cross +0.00050 portent tout, bond
  −0.00529 ; à h=20 le net est −0.00008 avec bond −0.01571 et crypto −0.00491 contre fx_cross +0.00103 et index +0.00211.
- Accuracy : 0.522 vs 0.510 (h=1), 0.514 vs 0.519 (h=5), 0.526 vs 0.527 (h=20) — le +1.2 pt de h=1 est la dérive des instruments à taux de base élevé. Ce qui est
  significatif est relatif : IC de rang cross-sectionnel de `p_dir` vs `r_h` = 0.036 (t 7.6) / 0.036 (t 4.3) / 0.061 (t 4.2) (diag2.json). L'information existe en
  cross-section, pas en absolu.

## 2. Ce que dit la littérature (ordres de grandeur)

- Gu, Kelly & Xiu (2020, RFS 33(5)) : R²_oos **mensuel** 0.40 % (réseau), 0.34 % (GBT), 0.33 % (RF) contre −3.46 % (OLS), 30 000 actions US, 1957-2016. Notre R²_oos de
  0.30-0.44 % à l'échelle quotidienne est dans ces bornes.
- Krauss, Do & Huck (2017, EJOR 259(2)) : direction **cross-sectionnelle** quotidienne (battre la médiane du jour, pas zéro), accuracy 54-55 %, 0.45 %/jour brut → 0.25
  %/jour net — le meilleur cas publié en daily, et il est relatif.
- FX : Meese & Rogoff (1983) — la marche aléatoire reste la référence à 1-12 mois ; « Virtue or Mirage? Complexity in Exchange Rate Prediction » (Fed FEDS 2025-089) rapporte une accuracy directionnelle un peu au-dessus de 50 % à horizon trimestriel. Benchmark récent sans fuite (MDPI MAKE 8(11), 2026, 3 910 séances 2022-2025, next-day) : AUC 0.43-0.55 pour les réseaux, aucun ne bat la régression logistique ni la persistance ; les auteurs concluent que 52-55 % d'accuracy n'est pas en soi une preuve d'edge exploitable.
→ Viser AUC ≥ 0.55 en direction absolue quotidienne depuis OHLCV seul est hors des bornes publiées. 0.53 est le plafond réaliste ; nous y sommes.

## 3. Variantes mesurées sur les 5 folds (exp_direction.py, blend.py)

| variante | h=1 gain / AUC | h=5 | h=20 |
|---|---|---|---|
| v0 production (`code`+`cls`, 63 feuilles) | +0.00187 / 0.5324 | +0.00039 / 0.5181 | −0.00008 / 0.5224 |
| v1 sans `code` | +0.00179 / 0.5327 | +0.00032 / 0.5126 | −0.00064 / 0.5178 |
| v2 label = signe(r_h − dérive_code) | −0.00145 / 0.5061 | −0.00030 / 0.5091 | −0.00103 / 0.5072 |
| v3 capacité réduite (15 feuilles, min_child 1000, lr .03) | +0.00216 / 0.5342 | +0.00066 / 0.5176 | −0.00140 / 0.5154 |
| v4 poids 1/σ | +0.00248 / 0.5333 | +0.00008 / 0.5112 | −0.00221 / 0.5045 |
| offset de dérive w=0.5 (sans réentraînement) | +0.00189 / 0.5333 | +0.00052 / 0.5231 | +0.00114 / 0.5345 |
| offset de dérive w=1 | +0.00176 / 0.5333 | +0.00014 / 0.5247 | +0.00123 / 0.5365 |
| dérive seule `pi` (k=1000) | +0.00033 / 0.5144 | +0.00138 / 0.5267 | +0.00305 / 0.5364 |

- v3 et v4 battent v0 de +0.00029 et +0.00061 nat à h=1 (t NW quotidien +2.4 chacun) mais v4 retombe à h=5 ; à h=20 tout est négatif (f4 2022-23 : −0.0128 pour v3). Aucune variante ne dépasse AUC 0.5342 à h=1 ni 0.525 à h=5 (le prior seul fait 0.5364 à h=20) : les gains de log-loss conditionnels viennent de la calibration, pas du classement.
- v2 (relabelliser par la dérive) échoue partout, même à h=20 : on retire au modèle l'information qu'il utilisait, et le remappage `p_ex si dérive>0 sinon 1−p_ex` est
  fragile → la dérive doit être un **prior**, pas une cible. Avec le prior (offset), la tête monte à AUC 0.5365 à h=20 mais reste sous le prior seul (+0.00123 vs
  +0.00305) : son conditionnel est du bruit qui dégrade le prior.

## 4. Approches classées

Critère de succès : log-loss poolé < base sur ≥ 4/5 folds **et** gain ≥ +0.003 nat (≈ 1.6× l'actuel) ou AUC ≥ 0.54, sans dégrader h=5/20. P = probabilité que l'effet tienne sur des données futures (les chiffres du §3 sont mesurés sur les mêmes 5 folds).

### A1 — Prior de dérive par instrument ; pas de tête conditionnelle à h≥5 (P 0.55 à h=20, 0.40 à h=5)
- **Hyp.** : à h≥5 le composant prédictible de `dir_h` est le taux de base de l'instrument ; la tête le réapprend moins bien que `pi`. **Changement** : modèle + horizon
  (h=1 reste conditionnel).
- **Spec** : `scripts/run_heads.py::run_task` bloc ① b) : `pi = (n·br + k·glob)/(n+k)` sur `train` purgé (k=1000, `br` = moyenne de `dir_h` par `code`), `p_dir = pi` ; si
  l'on garde la tête, `p = sigmoid(logit(p_dir) + logit(pi) − logit(base))` (mesuré +0.00123 à h=20). Écrire `pi` dans `out/preds` pour l'éval.
- **Métrique** : log-loss vs `base_p_dir` et vs `pi`, 5 folds × 3 h ; AUC ; ECE. **Coût** : nul. **P** : 0.55 à h=20 (+0.00305 mesuré), 0.40 à h=5 (+0.00138, un peu court).

### A2 — Régularisation forte et `code` retiré (P 0.35)
- **Hyp.** : le GBM à 63 feuilles sur-apprend (12-90 itérations utiles, `code` 1re importance mais inutile hors échantillon). **Changement** : features + modèle.
- **Spec** : `src/skuld/models/common.py::make_X(..., drop_code: bool = False)` ; dans `scripts/run_heads.py`, `PARAMS_SMALL` = num_leaves 15, learning_rate 0.03, n_estimators 300, min_child_samples 1000, subsample 0.8, colsample_bytree 0.6, reg_lambda 5.0 ; garder `cls` et l'early stopping 50.
- **Métrique** : log-loss/AUC par fold, t NW apparié vs prod (quotidien). **Coût** : ~20 s par fold (mesuré). **P** : 0.35 (+0.00216 / t +2.4 à h=1 ; +0.00066 à h=5 ; négatif à h=20).

### A3 — Pondération par 1/σ (P 0.25)
- **Hyp.** : à 50/50, les jours de faible volatilité pèsent autant que les jours porteurs ; `sample_weight ∝ 1/σ_t` concentre l'ajustement. **Changement** : optimisation seule.
- **Spec** : `run_heads.py::_fit_cls(..., sample_weight=)` avec `clip(median(scale)/scale, 0.2, 5.0)`, `make_X` sans `code` ; mêmes métriques que A2.
- **Coût** : ~20 s par fold. **P** : 0.25 (+0.00248 / t +2.4 à h=1, mais −0.00030 à h=5).

### A4 — Features intraday 1h→1d (P 0.25)
- **Hyp.** : l'OHLCV quotidien écrase le chemin intra-journalier ; les meilleures features sont déjà des positions dans le range, et le panneau 1h (5.33 M lignes) n'est
  pas utilisé par les têtes. **Changement** : features seules.
- **Spec** : `src/skuld/features.py::compute_intraday_features(bars_1h)` — CLV=(C−L)/(H−L), skew réalisé, part du volume des 4 dernières heures, ratio vol réalisée 1h/1d,
  excursion intraday ; jointure dans `scripts/build_panel.py` sur `ts.date()` ; sélection par IC marginal (t > 3) avant réentraînement.
- **Métrique** : IC/AUC des nouvelles features vs `dir_h`, puis log-loss/AUC 5 folds. **Coût** : moyen (agrégation 5.3 M lignes, ~10 min). **P** : 0.25.

### A5 — Label à zone morte / seuil de coût (P 0.15)
- **Hyp.** : `1{r_h > 0}` étiquette des mouvements plus petits que le spread ; mieux vaut `1{r_h > spread_i}` ou trois classes {−1, 0, +1} avec zone morte. **Changement** : label.
- **Spec** : `src/skuld/labels.py::compute_labels` : `dir_cost_h`, `tb_h` (k=1.0) existe déjà ; `run_heads.py` évalue sur `|r_h| > spread_i`.
- **Métrique** : log-loss sur le sous-ensemble tradable, accuracy, puis `scripts/eval_clean.py`. **Coût** : faible. **P** : 0.15 — la zone morte ne retire que 4.5-9 % des
  lignes et l'export directionnel de la TB est moins bon que `p_dir` (AUC 0.517 / 0.509 / 0.507 ; diag3.json).

### A6 — Redirection : rang cross-sectionnel + triple-barrière/vol (P 0.80 pour cette formulation)
- **Hyp.** : l'information de `p_dir` est relative (IC 0.036-0.061, t 4.2-7.6) ; l'absolu n'est pas prévisible à cette fréquence. **Changement** : objectif, évaluation, horizon (h=5/20).
- **Spec** : `run_heads.py` bloc ① c) (`p_dir_cs`, `mu_z_cs`, `qz_cs_*`) existe mais n'a tourné que sur h=20/f1 ; le généraliser aux 5 folds et à h=5/20 ; éco via
  `scripts/final_strategy.py` + `scripts/eval_clean.py`. Garder le score continu (`mu_z`), pas `p_dir_cs` : sur les mêmes lignes (h=20/f1) `p_dir_cs` fait AUC 0.5451
  contre 0.5561 pour `p_dir` en direction absolue — sa valeur est le classement, pas `P(r>0)`.
- **Métrique** : IC de rang (t NW), Sharpe net après spread, DSR. **Coût** : moyen (5 runs). **P** : 0.80 pour la formulation (déjà mesurée, RESULTS §2 et §4) ; ~0 pour l'objectif absolu.

## 5. Verdict

- **« P(r_h > 0) > base » au sens strict** : atteignable — déjà vrai à h=1 (+0.0019 nat, p≈0.016, 5/5 folds) et vrai à h=5/20 par la dérive seule (+0.0014 / +0.0030 nat).
  Mais **pas comme signal directionnel** : AUC 0.532 / 0.518 / 0.522, R²_oos 0.30 % / 0.06 % / 0.44 %, 95 % du gain h=1 concentré sur `fx_cross`.
- **Plafond mesuré** : un oracle connaissant le taux de base de chaque instrument plafonne à AUC 0.524 / 0.543 / 0.568 ; la littérature place le plafond quotidien absolu
  à ~0.51-0.53 (Krauss et al. 54-55 % en relatif ; GKX 0.40 % de R² mensuel ; MDPI 2026 AUC 0.43-0.55). Viser AUC 0.55+ en absolu depuis OHLCV est hors des bornes.
- **Conclusion** : non, la direction binaire n'est pas une source d'edge exploitable en time series. Ce qui marche : (i) le **rang cross-sectionnel** (IC 0.036 / 0.061, t
  4.2-7.6 ; protocole CS de RESULTS §4, à re-vérifier sur `eval_clean`) ; (ii) la **triple-barrière** comme lecture de volatilité (`p_tb_hold` corrélé −0.76 à la vol
  prédite ; +4-6 pts) ; (iii) la **vol / le range** comme objet principal (déjà PASS, gate G2).
- **Recommandation** : garder h=1 avec prior de dérive (A1) + régularisation (A2) ; ne pas investir dans A3-A5 ; porter l'effort « direction » sur `mu_z_cs` à h=5/20 (A6).

## 6. Commandes (depuis `D:/SKULD`)

```
.venv/Scripts/python.exe _scratch/research_dir/diag1.py        # labels, autocorr, features  -> diag1.json
.venv/Scripts/python.exe _scratch/research_dir/diag2.py        # calibration, skill, classes -> diag2.json
.venv/Scripts/python.exe _scratch/research_dir/diag3.py        # drift, TB, p_dir_cs         -> diag3.json
.venv/Scripts/python.exe _scratch/research_dir/sanity.py       # signal synthétique          -> sanity.json
.venv/Scripts/python.exe _scratch/research_dir/summarize.py    # R²_oos, oracle, corr vol    -> summarize.json
.venv/Scripts/python.exe _scratch/research_dir/ablation.py     # ablation `code`             -> ablation.json
.venv/Scripts/python.exe _scratch/research_dir/blend.py        # offset de dérive            -> blend.json
.venv/Scripts/python.exe _scratch/research_dir/exp_direction.py 1   # (idem 5, 20)           -> exp_h*.json
```
