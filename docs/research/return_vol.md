# Rendement / volatilité — diagnostic de la distribution et pistes (SKULD phase 2, 1d)

**Périmètre.** Prédictions hors-échantillon `out/preds/1d/h{1,5,20}/f{1..5}_s0.parquet`
(230 470 / 230 098 / 228 703 lignes après retrait des labels manquants), `z_h = r_h/(σ_t√h)` avec
σ_t = std glissante 20 j (ddof=0, inclut le rendement du jour). Tous les chiffres sortent de
scripts jetables de `_scratch/research_ret/` (sorties `*_out.txt`, JSON associés) :
`s10_diag.py` (décomposition), `s11_calib_roll.py` (recalibrage rolling Y−1→Y),
`s12_garch_real.py` (refit GARCH(1,1)-t par instrument et par fold → `garch_real.parquet`),
`s13_tstudent.py` (t-Student analytique, dénominateurs alternatifs), `s14_pitmap.py`
(recalibrage par transformation de la PIT), `s15_blend.py` (mélange avec les quantiles
inconditionnels), `s16_subsets.py` (sous-échantillons). Commande type :
`D:/SKULD/.venv/Scripts/python.exe _scratch/research_ret/s13_tstudent.py`.

## 1. La faiblesse, mesurée

### 1.1 Trois défauts distincts

| h | CRPS_r | cov90 | cov50 | miss_lo | miss_hi | PIT dev | sd(z) | skew | kurt(z) | E[z²] | ν_mle | ν_kurt |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.006303 | 0.8868 | 0.4923 | 0.0557 | 0.0574 | 0.0485 | 1.148 | −0.144 | 7.41 | 1.317 | 4.85 | 5.36 |
| 5 | 0.014266 | 0.8880 | 0.5016 | 0.0567 | 0.0553 | 0.0521 | 1.166 | −0.076 | 7.62 | 1.361 | 5.12 | 5.30 |
| 20 | 0.028875 | 0.8846 | 0.4916 | 0.0531 | 0.0622 | 0.0487 | 1.226 | 0.018 | 10.52 | 1.507 | 4.46 | 4.80 |

1. **Queues trop courtes** : 11.2–11.5 % des rendements hors de [q05,q95] au lieu de 10 %.
   Le déficit est symétrique à h=1 (5.57/5.74 %) mais **penche à droite à h=20** (5.31 vs 6.22 %),
   et très fortement en `metal` (h=20 : miss_hi 12.7 % contre miss_lo 4.6 %) et `crypto`.
2. **Cœur quasi juste** : cov50 0.492–0.502, pas de biais de médiane. `qz_50` **égale** `μ_z`
   (pin50 0.41960 en z à h=1 pour les deux) et le domine à h=20 (0.43734 vs 0.43757, zéro 0.43878) ;
   biais de μ_z +0.0019/+0.0154/+0.0378 et pente de μ_z sur z 0.004/0.001/0.001 → **la tête Huber
   n'apporte aucun signal de position** : qz_50 bat μ_z dans 50.0 % des lignes seulement, et la
   médiane ne bat le zéro que de 0.3 % en pinball (0.41960 vs 0.42082). Monotonie LightGBM : 38 / 158 / 0 lignes en
   croisement sur 230k (0.02 %, 0.07 %, 0 %) → paramétrisation saine.
3. **Forme non-Student-t** : kurt 7.4–10.5 et 1.9–2.4 % de |z|>3 (7× la normale). Mais un fit
   t global (ν 4.85/5.12/4.46, scale 0.887/0.899/0.893) ne couvre que **0.817/0.821/0.806** à 90 %
   et 0.40/0.41/0.38 à 50 % : le t est trop large au centre et trop court aux extrêmes. `z_h` est
   un **mélange d'échelles**, aucune Student-t unique ne le fitte (CRPS_z du t : 0.62104/0.62944/
   0.65176, soit +1.1 % à +1.9 % de pire que la tête 0.61104/0.62236/0.63980).

*Note CRPS_r* : calculé sur `r_h` réel (0.006303/0.014266/0.028875, `s15`). `s10` donne
0.006267/0.014182/0.028598 parce qu'il calcule sur `z_h·scale` : l'écart (3.6e-5 / 8.4e-5 / 2.8e-4,
soit 0.6/0.6/1.0 %) est celui des 38/53/186 lignes tronquées à |z|=10 (`s17_clipcheck.py`,
0.016/0.023/0.081 % des lignes).

### 1.2 Où l'écart se concentre (s10)

- **Par classe, cov90 (h=1/5/20)** : bond .887/.889/.862 · commodity .864/.856/.859 · crypto
  .859/.846/.836 · fx .899/.905/.906 · fx_cross .899/.906/.905 · index .878/.882/.877 ·
  metal .873/.845/.827. Les classes à queues épaisses (crypto, metal) sont les pires ; fx/fx_cross
  sont à peine en dessous du nominal. Les ν (MLE par classe) suivent : crypto ν 2.9–3.1, fx ν 6.2–7.3.
- **Par année (h=20)** : cov90 2020 .838 (E[z²] 2.53), 2022 .853, 2018 .895, 2019 .907 ;
  CRPS 2020 0.7726 vs 2016 0.5913. L'erreur est **de régime** (chocs 2020, 2022), pas un biais
  constant : la forme apprise en 2016-2019 ne transfère pas à 2020.
- **Par quintile de σ_t (h=1)** : CRPS 0.671 (Q1) → 0.580 (Q5) mais cov90 .892 → .872,
  E[z²] 1.61 → 1.22, kurt 7.5 → 9.2. Les **régimes calmes sont les moins bien normalisés**
  (σ_t y est le plus bruité), les régimes agités les moins bien couverts.
- **Où est la perte** : 1 % des lignes les plus coûteuses portent 7.2–8.3 % du pinball, 5 % en
  portent 21–23 %, et |z|>3 (1.9–2.4 % des lignes) en porte 11–14 % (s16) ; les 186 lignes |z|≥10 de h=20 (0.08 %)
  en portent 1.74 % (s17). Les 7.4 % de lignes
  sans fit GARCH possible (metal 49 %, crypto 31 %, bond 16 % — cotations récentes) pèsent 17 %
  du CRPS total (CRPS 0.0149 contre 0.0056, s16).

### 1.3 Le dénominateur σ_t√h et le vrai GARCH (s12, s13, s16)

- **Sous-dispersion** : E[z²] = 1.317/1.361/1.507. En remplaçant σ_t par une vol GARCH(1,1)
  refitée par instrument (`arch`, mean="Zero", ν médian 6.72, α+β moyen 0.970, 366 couples (fold,code)) : E[z²] tombe à
  **0.984/1.000/1.065** ; parkinson_20 1.128/1.159/1.284, garman_klass_20 1.105/1.134/1.261,
  ewma_94 1.116/1.148/1.261, rv_60 1.155/1.181/1.278. La **kurtosis ne bouge pas** (7.41→7.38,
  7.62→7.96, 10.52→12.67) : σ_t explique la dispersion (bruit d'estimation sur 20 obs + retard de
  la moyenne) mais **pas les queues**. Un dénominateur « plus propre » ne suffit donc pas.
- **Le GARCH livré est un fallback** : `nu == 8.0` pour 100 % des lignes et `sigma1` constant par
  (fold,code) (part 1.000, s10) → le « GARCH(1,1)-t » de référence est une vol constante. CRPS
  livré 0.006888/0.015416/0.030839. **Refit réel** (mêmes 213k lignes que la tête) :
  **0.005652/0.012735/0.025649** contre **0.005615/0.012700/0.025581** pour la tête, soit un
  avantage réel de **0.3–0.7 %** seulement (et non 7–8 %), avec une meilleure couverture
  (cov90 0.904/0.904/0.904 contre 0.890/0.894/0.889). Par classe à h=20, le GARCH réel **passe
  devant** sur bond, crypto, fx, metal. L'avantage CRPS de la tête est donc marginal, et sa
  couverture reste inférieure à celle du GARCH réel.
- **Re-timer la largeur par σ_GARCH** (Q_r × σ_garch√h/σ_t√h, scalaire global ré-optimisé) :
  CRPS 0.005624/0.012698/0.025514 contre 0.005615/0.012700/0.025581 → −0.3 % au mieux (h=20),
  nul ailleurs : **l'information de volatilité est déjà dans les features** de la tête.

### 1.4 Plafond du recalibrage post-hoc (s11 rolling Y−1→Y, s14, s15)

| h | méthode | CRPS_r | cov90 | coût CRPS vs brut |
|---|---|---|---|---|
| 1 | brut | 0.006429 | 0.8860 | — |
| 1 | échelle globale s (s≈1.03) | 0.006435 | 0.8955 | +0.09 % |
| 1 | CQR 90 % asymétrique | 0.006439 | 0.8985 | +0.16 % |
| 1 | **PIT-map (5 nœuds)** | 0.006435 | **0.8969** | +0.09 % |
| 1 | oracle (shift par classe, in-sample) | 0.006428 | 0.8998 | −0.02 % |
| 5 | brut / échelle / CQR / PIT-map | .014545 / .014558 / .014583 / .014560 | .8893 / .8947 / .8992 / .9052 | +.09 / +.26 / +.10 % |
| 20 | brut / échelle / CQR / PIT-map | .029585 / .029656 / .029814 / .029655 | .8839 / .8935 / .8937 / .8955 | +.24 / +.77 / +.24 % |
| 20 | oracle shift par classe | 0.029109 | 0.8996 | −1.61 % |

Lecture : le recalibrage **rend la couverture 90 % pour +0.1 à +0.25 % de CRPS**, mais **ne corrige pas le PIT** (PIT dev 0.048 → 0.057 : la PIT-map n'est
estimée que sur 5 niveaux marginaux, la forme conditionnelle reste fausse) et le plafond
in-sample est de −0.02/−0.5/−1.6 % de CRPS : **la mauvaise calibration ne coûte presque rien en
CRPS**. Mélanger avec les quantiles inconditionnels `base_qz_*` (λ=0.8 : Q = λ·Q_tête+(1−λ)·base)
donne cov90 0.8916 à CRPS 0.61123 (vs 0.61104) : quasi gratuit, moins efficace que la PIT-map.
PIT h=1 (10 bins, brut) : 8.4 / 9.5 / 11.6 / 9.5 / 10.7 / 10.7 / 9.8 / 11.8 / 9.6 / 8.5 %.

## 2. Littérature & méthodes

- **Scores** : CRPS = 2∫₀¹ pinball dτ (Gneiting & Raftery 2007) — le CRPS exact sur grille
  linéaire vaut 0.611042 en z à h=1 contre 0.611050 pour l'estimateur 201 échantillons de
  `eval_heads` (écart 8e-6 ; queues plates 0.611892) : la grille à 5 nœuds suffit pour le CRPS,
  pas pour un **log-score** (densité implicite en escalier, `s13` : −log p 1.295 tête vs 1.165 t
  → le log-score n'est pas exploitable sans plus de nœuds ; il faudrait ≥ 9-11 quantiles).
- **Calibration** : PIT (Dawid 1982), Gneiting & Katzfuss (2014) ; recalibrage par transformation
  de la PIT = distributional calibration (Kuleshov et al. 2018), isotonic/quantile-map ;
  scalaire par pinball = `scale_calibrator` existant.
- **Conformal** : split conformal (Vovk), CQR (Romano, Patterson & Candès 2019) → garantie de
  couverture marginale, pas de gain de score ; utile comme garde-fou de couverture, à ne pas
  confondre avec un progrès de distribution.
- **Distributions** : Student-t (Bollerslev 1987), skewed-t (Fernández & Steel 1998, Hansen 1994),
  GED ; GARCH/EGARCH, Realized GARCH (Shephard & Sheppard 2010), HAR (Corsi 2009) → la vol
  conditionnelle est déjà captée par rv_5..rv_60, parkinson, garman_klass, atr, vol_of_vol ;
  mesuré ici : σ_GARCH n'ajoute rien à la largeur que la tête ne sache déjà.
- **Distributional forecasting** : quantile regression (Koenker & Bassett), QRF (Meinshausen 2006),
  NGBoost (Duan 2020), processus gaussiens, décomposition μ/σ/ν conditionnelle. Le point clé ici : le pinball à
  5 niveaux optimise **chaque quantile séparément** ; rien ne garantit la cohérence de forme entre
  niveaux, d'où un « cœur juste + queues courtes » (kurt 7-10) — un modèle conjoint (t conditionnel
  ou pinball + contrainte de monotonie/forme) attaque ce défaut par construction.
- **Tests** : Diebold & Mariano / Giacomini-White pour comparer CRPS apparié (la différence tête vs
  GARCH réel, 0.3–0.7 %, est du bon ordre de grandeur de la puissance à n=213k : à tester).

## 3. Approches classées (chiffres mesurés ici ; p = probabilité de succès)

| # | approche | hypothèse | spec (fichier, fonction, hyperparam.) | métrique | coût | p |
|---|---|---|---|---|---|---|
| 1 | **Recalibrage PIT-map déployable** | la PIT dérive de façon stable d'année en année | `src/skuld/calib.py` : `pit_map_calibrator(z, Q, levels, n_grid=5)` (quantiles empiriques de PIT sur Y−1, lignes 42-54 de `s14`), `apply_pit_map(Q, taus)` par interpolation linéaire des 7 nœuds ; brancher dans `scripts/eval_heads.py` après `qz_*` | cov90, PIT dev, CRPS_r | **0** (post-hoc, 30 lignes) | **0.95** (cov90 0.897/0.905/0.896 mesuré, +0.1 % CRPS) |
| 2 | **Shrinkage vers `base_qz_*`** | la tête sur-fit sa largeur conditionnelle | `qz_* ← λ qz_* + (1−λ) base_qz_*`, λ=0.8 (ou λ appris par pinball sur Y−1) ; 1 ligne dans `eval_heads.py` | idem | 0 | 0.80 (cov90 +0.5 pp, CRPS +0.03 %) |
| 3 | **CQR/split conformal par niveau et par classe** | erreurs de queue corrélées par classe | `skuld.calib.conformal_interval` sur (q05,q95) puis (q25,q75), par classe, rolling, shrinkage 0.5 | couverture | 0 | 0.85 pour la couverture, mais CRPS +0.26/+0.77 % → **dominé par 1** |
| 4 | **Re-cible σ_GARCH + niveaux 0.025/0.975** | la cible `z_h` est mal normalisée et les queues ne sont pas des quantiles appris | `labels.py` : `sigma_garch` par instrument (réutiliser `garch_real.parquet` comme cache, sinon refit `s12`), `z_h ← r/(σ_garch√h)` ; `run_heads.py` : `QUANTILE_LEVELS` à 7 niveaux (0.025, 0.05, 0.25, 0.5, 0.75, 0.95, 0.975) + features `σ_garch`, `σ_garch/σ_t` | CRPS_r, cov90, PIT | 1 `run_heads` complet (5 folds × 3 h × 6 cibles) | **0.50** pour −0.5 à −1 % CRPS (mesuré : E[z²] 1.32→0.98, swap −0.3 % au mieux) |
| 5 | **Ensemble multi-seeds (3-5)** | la variance d'estimation des queues domine le biais | moyenner `qz_*` sur 3-5 seeds (ou folds) ; `run_heads.py` `--seed` | CRPS, stabilité 2020/2022 | 3-5× run_heads | 0.60 pour −0.2/−0.5 % CRPS |
| 6 | **Tête Student-t conditionnelle (μ, σ, ν)** | une forme conjointe bat 5 quantiles indépendants | prédire log σ et ν (LightGBM) puis quantiles `t.ppf` ; `models/heads.py` | CRPS, log-score | 1 run | **0.30** (le t inconditionnel perd 1.1-1.9 % de CRPS et couvre 0.81 : il faut un ν et un σ conditionnels) |

## 4. Verdict

- **CRPS** : la tête est déjà à son plancher d'information (elle ne bat qu'un vrai GARCH(1,1)-t
  de 0.3–0.7 %, et le plafond de correction de forme in-sample est de −0.02/−0.5/−1.6 %).
  Réaliste à court terme : **−0.5 à −1.5 %**, soit 0.00624/0.01415/0.02845 (h=1/5/20), et
  seulement si l'approche 4 passe (cible σ_GARCH + queues 0.025/0.975). Sans retrain,
  l'approche 1 ne coûte rien et l'approche 2 est neutre en CRPS.
- **Couverture** : 0.90 est **atteignable immédiatement** (0.897/0.905/0.896 mesuré en roll-forward)
  pour +0.1 à +0.25 % de CRPS ; viser 0.895–0.905, cov50 0.500, et corriger le biais de queue
  droite à h=20 (miss_hi 6.2 % → 5.0 %) via `pit_map` ou un CQR asymétrique.
- **PIT** : ne deviendra pas uniforme — avec n≈230k le KS rejettera toujours, et la PIT-map
  (5 niveaux) laisse PIT dev ≈ 0.05. Cible réaliste : bins à ±1 pp (0.09–0.11), PIT dev ≈ 0.04.
  Le PIT est le bon outil de *diagnostic par classe* (crypto/metal), pas le critère d'arrêt.
- **Prochaine expérience la plus rentable** : l'approche 1 (PIT-map, `calib.py` + branchement
  `eval_heads.py`, coût nul, couverture 0.90 garantie et mesurée) — livrable immédiat, gratuit en CRPS, qui rend
  l'intervalle crédible. Le seul levier de CRPS est
  l'approche 4 (re-cible σ_GARCH, 1 `run_heads`) : à lancer **après** avoir figé 1 pour que le
  avant/après soit lisible.
