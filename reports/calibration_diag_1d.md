# SKULD — Diagnostic de calibration, prédictions 1d

**Périmètre.** Prédictions hors-échantillon `out/preds/1d/h{1,5,20}/f{1..5}_s0.parquet`
(folds walk-forward f1–f5, 2016-01-04 → 2026-12-19 ; 228 703 à 230 470 lignes appariées par
horizon après retrait des labels manquants). Les quantiles de rendement `qz_*` sont en espace
z et `qz_* * scale` en espace r (`r_h ≈ z_h * scale`) ; `qM_*` / `qm_*` sont comparés à
`M_h` / `|m_h|` en unités log-rendement. Le diagnostic est produit par
`D:/SKULD/.venv/Scripts/python.exe scripts/calib_diag.py` → `reports/calib_diag_1d.json`.

**Méthode** (`skuld.calib.pit_summary`). PIT = CDF quantile linéaire par morceaux avec
extrapolation linéaire des queues ; couverture des intervalles inclusifs `[q05,q95]`
(nominal 0.90) et `[q25,q75]` (nominal 0.50) ; `PIT dev` = distance en variation totale de
l'histogramme PIT à 10 bins à l'uniforme (0 = parfait, 1 = concentré dans un bin) ; test KS
contre Uniform(0,1) ; pinball moyen sur les 5 niveaux (0.05, 0.25, 0.5, 0.75, 0.95). Les
croisements numériques de quantiles (≤ 78 lignes sur 230k pour qM) sont supprimés par
maximum cumulé. Avec n ≈ 230k, le p-value KS rejette dès un écart infime : l'ordre de
grandeur utile est la taille d'effet (PIT dev 4–5 pp, écart de couverture 1–3 pp).

## 1. Calibration brute, folds poolés (avant toute correction)

| h | cible | n | cov90 | cov50 | KS p | PIT dev | pinball moy |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | return_z | 230470 | 0.8868 | 0.4923 | 3.51e-293 | 0.0485 | 0.270762 |
| 1 | return_r | 230470 | 0.8868 | 0.4923 | 3.51e-293 | 0.0485 | 0.002802 |
| 1 | M | 230470 | 0.8795 | 0.4848 | 0 | 0.0408 | 0.001777 |
| 1 | m | 230470 | 0.8699 | 0.4811 | 0 | 0.0489 | 0.001909 |
| 5 | return_z | 230098 | 0.8880 | 0.5016 | 1.94e-301 | 0.0521 | 0.275969 |
| 5 | return_r | 230098 | 0.8880 | 0.5016 | 1.94e-301 | 0.0521 | 0.006346 |
| 5 | M | 230098 | 0.8841 | 0.4814 | 0 | 0.0403 | 0.004102 |
| 5 | m | 230098 | 0.8820 | 0.4902 | 0 | 0.0477 | 0.004381 |
| 20 | return_z | 228703 | 0.8846 | 0.4916 | 0 | 0.0487 | 0.284269 |
| 20 | return_r | 228703 | 0.8846 | 0.4916 | 0 | 0.0487 | 0.012853 |
| 20 | M | 228703 | 0.8821 | 0.4845 | 0 | 0.0355 | 0.008730 |
| 20 | m | 228703 | 0.8842 | 0.4821 | 0 | 0.0467 | 0.008955 |

- **Rendements** : l'intervalle 90 % couvre 0.8846–0.8880 au lieu de 0.90 (−1.2 à −1.5 pp) ;
  l'intervalle 50 % est proche du nominal (0.4916–0.5016). Le problème est donc surtout une
  largeur de queue trop faible, pas un biais de médiane.
- **Excursions** : couverture 90 % de 0.8699 à 0.8842 (−1.6 à −3.0 pp) et couverture 50 %
  de 0.4811 à 0.4902 : queues **et** cœur légèrement trop étroits.
- **PIT** : KS p ≤ 3.5e-293 partout, PIT dev 3.6–5.2 pp. L'histogramme n'est pas qu'un
  défaut de queues : à h=1 (return_z) il est déficitaire dans les déciles extrêmes
  (bin0 0.083, bin9 0.085) et excédentaire vers 0.2–0.3 (0.116) et 0.7–0.8 (0.118) ; le
  motif est stable à h=5 et h=20. Un simple facteur d'échelle ne peut pas corriger cette
  forme.

## 2. Diagnostic `scale_calibrator` — fit 1re année de test, évaluation sur le reste

> **DIAGNOSTIC UNIQUEMENT, pas le protocole final.** Pour chaque fold, `s` est ajusté sur
> les lignes de la **première année de test** du fold (ex. f1 : 2016-01-04→2016-12-30) en
> minimisant le pinball moyen de `médiane + s·(q − médiane)`, puis appliqué aux années de
> test restantes (ex. f1 : 2017). Les métriques ci-dessous sont poolées sur les lignes
> « reste » des 5 folds (chaque fold avec son propre `s`). Ce n'est pas déployable — les
> labels de test ne doivent jamais servir à l'ajustement ; c'est une mesure de la correction
> atteignable et de sa stabilité.

| h | cible | s min–max (folds) | cov90 avant→après | cov50 avant→après | pinball avant→après | Δpinball |
|---|---|---|---:|---:|---:|---:|
| 1 | return_z | 1.007–1.072 | 0.8894→0.9017 | 0.4977→0.5165 | 0.269147→0.269114 | -0.01% |
| 1 | return_r | 0.992–1.093 | 0.8894→0.9003 | 0.4977→0.5141 | 0.002733→0.002733 | -0.02% |
| 1 | M | 0.999–1.039 | 0.8810→0.9091 | 0.4861→0.4980 | 0.001779→0.001777 | -0.07% |
| 1 | m | 1.006–1.088 | 0.8725→0.9158 | 0.4850→0.4994 | 0.001874→0.001874 | +0.01% |
| 5 | return_z | 1.022–1.080 | 0.8968→0.9090 | 0.5092→0.5289 | 0.270647→0.270885 | +0.09% |
| 5 | return_r | 1.021–1.103 | 0.8968→0.9079 | 0.5092→0.5269 | 0.006117→0.006121 | +0.06% |
| 5 | M | 1.016–1.127 | 0.8880→0.9194 | 0.4870→0.5124 | 0.004138→0.004131 | -0.16% |
| 5 | m | 0.996–1.115 | 0.8875→0.9170 | 0.4976→0.5174 | 0.004226→0.004231 | +0.12% |
| 20 | return_z | 1.000–1.173 | 0.8934→0.9082 | 0.4941→0.5175 | 0.275972→0.276510 | +0.20% |
| 20 | return_r | 0.957–1.131 | 0.8934→0.8966 | 0.4941→0.4986 | 0.012345→0.012355 | +0.08% |
| 20 | M | 0.988–1.143 | 0.8870→0.9133 | 0.4879→0.5105 | 0.008854→0.008843 | -0.12% |
| 20 | m | 0.992–1.187 | 0.8892→0.9148 | 0.4920→0.5164 | 0.008479→0.008505 | +0.30% |

- **La correction d'échelle ferme l'essentiel du déficit 90 %** : rendements z 0.889→0.902
  (h1), 0.897→0.909 (h5), 0.893→0.908 (h20) ; r 0.900 / 0.908 / 0.897 ; M/m 0.87–0.89 →
  0.909–0.920. Le `s` optimal est légèrement > 1 (moyennes return_z 1.046–1.071 ; M/m
  1.028–1.069) : les quantiles sont un peu trop étroits de ~3–7 %.
- **Coût en pinball quasi nul** : |Δ pinball| ≤ 0.30 % sur les 12 cas (souvent < 0.1 %) —
  la perte est plate autour de l'optimum, élargir de quelques pourcents est presque gratuit.
- **Overshoot et instabilité** : après correction, certains folds dépassent largement 0.90
  (h20 f3 return_z 0.936, f4 0.941 ; h20 f4 m 0.977 ; h5 f4 m 0.955). À h20, `s`
  (return_z) vaut 1.000, 1.005, **1.169**, **1.173**, 1.005 selon le fold : les premières
  années de test 2020 (f3) et 2022 (f4) ne sont pas représentatives de l'année suivante.
  Un ajustement sur une seule année de test sur-ajuste le régime.
- **Le KS reste ≈ 0 après mise à l'échelle** (return_z h1 : 7.7e-165 → 3.4e-193) : le
  facteur d'échelle corrige la couverture, pas la forme du PIT ni les écarts par classe.

## 3. Dispersion par fold (brut, fold complet)

Couverture 90 % (entre parenthèses 50 %) de `return_z` ; les 5 folds partagent la même
conclusion sur M/m (cov90 par fold entre 0.852 et 0.900 à h1/h5/h20).

| fold | h1 | h5 | h20 |
|---|---:|---:|---:|
| f1 | 0.8999 (0.5070) | 0.8856 (0.5107) | 0.8930 (0.4997) |
| f2 | 0.8830 (0.5001) | 0.8804 (0.5145) | 0.9008 (0.5062) |
| f3 | 0.8790 (0.4827) | 0.8861 (0.5127) | 0.8670 (0.5008) |
| f4 | 0.8819 (0.4775) | 0.8834 (0.4820) | 0.8755 (0.4388) |
| f5 | 0.8902 (0.4958) | 0.8972 (0.4963) | 0.8877 (0.5077) |

Tous les KS p par fold sont ≤ 2.6e-40 (min 1.9e-194). Les pires folds sont f3 à h20
(cov90 0.8670) et f4 (0.8755, cov50 0.4388 pour return_z ; M 0.8870, m 0.8941) ; M/m
descendent jusqu'à 0.8537 (M, f3, h20) et 0.8516 (m, f2, h1).

## 4. Par classe d'actifs (folds poolés, brut)

Couverture de `return_r` (entre parenthèses cov50) ; n indiqué à h1, effectifs légèrement
plus faibles à h5/h20 (labels manquants).

| classe | n (h1) | h1 cov90 (cov50) | h5 cov90 (cov50) | h20 cov90 (cov50) |
|---|---:|---:|---:|---:|
| bond | 6994 | 0.8873 (0.4672) | 0.8891 (0.4856) | 0.8623 (0.4683) |
| commodity | 22922 | 0.8636 (0.4559) | 0.8558 (0.4627) | 0.8591 (0.4626) |
| crypto | 20052 | 0.8587 (0.4744) | 0.8460 (0.4834) | 0.8361 (0.4676) |
| fx | 20013 | 0.8991 (0.5094) | 0.9051 (0.5104) | 0.9059 (0.4859) |
| fx_cross | 110149 | 0.8992 (0.5073) | 0.9058 (0.5192) | 0.9050 (0.5079) |
| index | 39240 | 0.8777 (0.4818) | 0.8818 (0.4945) | 0.8767 (0.4943) |
| metal | 11193 | 0.8729 (0.4738) | 0.8450 (0.4599) | 0.8268 (0.4493) |

- **fx et fx_cross** sont proches du nominal, voire légèrement sur-couverts (0.899–0.906,
  cov50 0.507–0.519) : un facteur `s > 1` global les élargirait inutilement.
- **commodity, crypto, metal** sont systématiquement sous-couverts : crypto 0.836–0.859,
  metal 0.827–0.873 (dégradation avec h), commodity 0.856–0.864. Leur intervalle 50 % est
  aussi trop bas (0.44–0.48) : ce n'est pas seulement un problème de queue, la médiane/le
  biais ou la forme sont en cause.
- **index** intermédiaire (0.877–0.882) ; **bond** se dégrade à h20 (0.8623) et son cov50
  est bas (0.467–0.486).
- Les excursions suivent le même ordre à h20 — M : crypto 0.831, metal 0.817, commodity
  0.851, index 0.887, bond 0.878, fx_cross 0.898, fx 0.910 ; m : crypto 0.851, metal 0.850,
  bond 0.866, index 0.870, commodity 0.878, fx_cross 0.898, fx 0.903. Tous les KS p par
  classe sont ≤ 2.6e-9. **Un `s` unique mondial ne suffit pas** : il survire fx/fx_cross
  tout en laissant crypto/metal/commodity sous-couverts.

## 5. Recommandation — correction au moment de l'entraînement

1. **Ajuster le calibrateur sur la tranche de validation interne de chaque fenêtre
   d'entraînement**, jamais sur le test. Dans chaque fenêtre train du walk-forward, utiliser
   le découpage chronologique existant `skuld.splits.inner_val_split` (dernière ~15 % du
   train, purgée de h barres par le purge des labels), produire les prédictions quantiles
   sur cette tranche (ou réutiliser des prédictions out-of-fold internes), puis ajuster
   `scale_calibrator` par horizon et par cible (return en espace z, M, m) en minimisant le
   pinball moyen. Appliquer `médiane + s·(q − médiane)`, puis multiplier par `scale` pour
   l'espace r (ou ajuster séparément en espace r, où le pinball pondère chaque ligne par
   son `scale` : les deux `s` diffèrent jusqu'à ~0.10 à h20).
2. **Stocker le calibrateur dans les preds** : ajouter des colonnes scalaires par fold/h
   (`calib_s_z`, `calib_s_M`, `calib_s_m`, dates de la fenêtre d'ajustement), ou des
   colonnes par ligne si un `s` par classe/instrument est retenu. Le format parquet actuel
   n'a pas de champ calibrateur : l'ajout doit être fait par le pipeline d'entraînement,
   pas par le diagnostic.
3. **Préréférer des calibrateurs par classe avec shrinkage** (le champ `cls` existe déjà) :
   un `s` global est déjà rentable pour les rendements (le 90 % passe de ~0.887 à ~0.90
   sans coût pinball), mais il faut au minimum moduler par classe pour crypto/metal/
   commodity, et borner/shrinker `s` vers 1 (l'expérience h20 montre des `s` jusqu'à 1.17
   sur une seule année, signe de sur-ajustement ; un shrinkage ou un ajustement sur
   plusieurs années de validation interne stabilise).
4. **Si le PIT reste non uniforme** (ce sera le cas : KS p ≈ 0 et PIT dev 4–5 pp après
   simple mise à l'échelle), ajouter en complément `conformal_interval` sur la tranche de
   validation interne pour les bandes 90 % (correction additive asymétrique des bornes),
   ou corriger la forme des têtes (queues plus lourdes, conditionnement par classe) : ni
   `scale_calibrator` ni conformal ne corrige la sous-couverture des médianes de
   commodity/crypto/metal (cov50 ~0.44–0.47), qui relève de l'entraînement.
5. **Contrôles de suivi** : à chaque retrain, vérifier cov90 et pinball par horizon/classe
   sur la validation interne, comparer au test, et refuser un `s` hors d'une plage plausible
   (ex. [0.85, 1.20]) plutôt que de l'appliquer brut.

---

*Fichiers : module `src/skuld/calib.py` (`pit_summary`, `scale_calibrator`, `apply_scale`,
`conformal_interval`, `pit_from_quantiles`), tests `tests/test_calib.py`, script
`scripts/calib_diag.py`, données `reports/calib_diag_1d.json`. Rappel : l'expérience de la
section 2 est un diagnostic de correction atteignable, pas le protocole de production.*
