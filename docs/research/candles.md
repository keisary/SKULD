# Bougies T+H — enveloppe OHLC : mesure, évaluation jointe, approches (SKULD phase 2)

Date 2026-12-21, branche `phase2`. Recherche seule : aucun code de production modifié ; scripts dans `_scratch/research_candles/`. Chaque chiffre renvoie à une commande du §7 (`[s01]`…`[s07]`, sorties `s0x_out.json`). Prédictions : `out/preds/1d/h{1,5,20}/f{1..5}_s0.parquet` (seed 0, 5 folds walk-forward). Lignes valides après retrait des h dernières bougies de f5 (pas de fenêtre future) : h1 230 470, h5 230 098, h20 228 703 [s00]. `scale = rv_20·√h` ; `qM_*`, `qm_*` en log-rendement absolu (× scale) ; `qz_*`, `mu_z` en unités z. M = max_{j≤h} log(High/C_T) ≥ 0, m = min ≤ 0, A = |m| ≥ 0.

## 0. À retenir

1. **Couverture jointe** P(M ≤ qM95 **et** A ≤ qm95) = **0.8827 / 0.8825 / 0.8752** (h1/5/20) contre 0.9025 si les marges étaient indépendantes et calibrées ; en 90/90 : **0.7815 / 0.7937 / 0.7927** contre 0.81. La base inconditionnelle fait mieux en 90/90 : 0.8257 / 0.8124 / 0.8126 [s01].
2. La tête ML ne bat la base que de **4.0 / 2.3 / 1.5 %** en pinball moyen (M) et 3.3 / 1.4 / 0.6 % (A) ; significatif (DM par date) **seulement à h1** (p=1e-7 ; h5 p=0.116 ; h20 p=0.596). Au niveau 0.95 elle est **battue** par la base à h5/h20 (DM p=0.089 / 0.058) [s01, s04].
3. Une **base inconditionnelle normalisée par ATR-14** (au lieu de rv_20) bat la tête à h5 et h20 : pinball M 0.004097 vs 0.004102, 0.008632 vs 0.008730 ; A 0.004318 vs 0.004381, 0.008769 vs 0.008955 ; à h1 la tête garde 1.1 % (M : 0.001777 vs 0.001796) et 0.4 % (A : 0.001909 vs 0.001917) d'avance [s06].
4. M et A sont **fortement dépendants négativement** à vol fixée (Spearman -0.59 / -0.62 / -0.61 ; corr des PIT -0.66 ; E[M/scale | quintile de A/scale] = 1.55→0.42) : l'hypothèse d'indépendance des deux têtes est fausse [s01, s07].
5. La **largeur** R = M+A est pilotée par la vol (R² de log R sur log scale = 0.80 / 0.82 / 0.80 ; θ≈0.91) alors que chaque côté ne l'est presque pas (R² 0.06 / 0.13 / 0.21) ; la position du close dans la barre est quasi uniforme (q10 0.107, q90 0.904) [s06]. C'est le levier structurel.
6. La cohérence K-line médiane tient (0 violation) mais **2.18 % des lignes h5** ont qz95·scale > qM95, et 5.5 % des r_h sortent de l'enveloppe prédite (base 4.4-4.8 %) [s01].

## 1. Où la prédiction est bonne ou mauvaise

### 1.1 Marges (skill = 1 − pinball tête / base ; couv. = P(q05 ≤ Y ≤ q95))

| h | côté | couv. 90 % | P(Y ≤ q95) | KS PIT | pinball moy. | base | skill | base couv. 90 % |
|---|---|---|---|---|---|---|---|---|
| 1 | M | 0.8795 | 0.9414 | 0.041 | 0.001777 | 0.001851 | +4.0 % | 0.9025 |
| 1 | A | 0.8699 | 0.9408 | 0.041 | 0.001909 | 0.001974 | +3.3 % | 0.9034 |
| 5 | M | 0.8841 | 0.9385 | 0.044 | 0.004102 | 0.004200 | +2.3 % | 0.8978 |
| 5 | A | 0.8820 | 0.9433 | 0.040 | 0.004381 | 0.004445 | +1.4 % | 0.8930 |
| 20 | M | 0.8821 | 0.9338 | 0.048 | 0.008730 | 0.008866 | +1.5 % | 0.8961 |
| 20 | A | 0.8842 | 0.9405 | 0.044 | 0.008955 | 0.009013 | +0.6 % | 0.8956 |

[s01] KS PIT p = 0 partout, histogrammes en U, TV 0.036-0.049 ; base = quantiles inconditionnels du train × scale (couv. 90 % = 0.90 par construction). Ecdf de M aux quantiles de la tête (h1) : [0.062, 0.262, 0.512, 0.747, 0.941] → queue haute trop basse. Skill par niveau (q05, q25, q50, q75, q95, %) : M h1 [1.0, 2.0, 4.0, 5.4, 4.9] · h5 [0.5, 1.8, 3.1, 3.3, -0.0] · h20 [0.3, 1.2, 2.1, 2.0, 0.3] ; A h1 [0.8, 1.9, 3.2, 3.8, 5.3] · h5 [0.6, 0.9, 1.5, 1.9, 1.3] · h20 [0.3, 0.9, 1.0, 0.3, 0.4] [s01].
DM par date (stat, p) : M moyenne h1 -5.32 (1e-7), h5 -1.57 (0.116), h20 -0.53 (0.596) ; A h1 -2.46 (0.014), h5 +0.14 (0.887), h20 +0.28 (0.778) ; M q95 : -1.10 (0.270), +1.70 (0.089), +1.89 (0.058) ; M q50 : -6.75 (1e-11), -3.42 (6e-4), -2.96 (0.003) [s04].

### 1.2 Asymétrie M vs A

M/scale moyen 0.887 / 0.925 / 1.009, A/scale 0.856 / 0.876 / 0.896 ; part M=0 : 3.27 / 1.43 / 0.67 %, A=0 : 5.33 / 2.45 / 1.31 % [s01]. Biais haussier 2016-2026 (z moyen 0.015 / 0.034 / 0.074) : M croît avec h plus vite que A. La masse en 0 vient des gaps : bond 11.2 %, index 7.3 %, commodity 6.0 % à h1 (crypto 1.8 %, fx_cross 1.4 %) [s04]. Le skill de A décroche plus vite : +0.6 vs +1.5 % au pinball moyen h20, et au q75 h20 0.3 vs 2.0 % [s01].

### 1.3 Dépendance M / A, croisements, cohérence

- Pearson(M,A) = +0.093 / +0.081 / +0.076 (effet vol commun) ; Spearman brut -0.057 / -0.014 / -0.005 ; Spearman des variables normalisées **-0.592 / -0.617 / -0.613**, et encore -0.54 à -0.65 dans chaque quintile de vol [s01, s06]. E[M/scale | quintile de A/scale] (h1) = 1.55, 1.10, 0.78, 0.59, 0.42 [s01].
- Corr des PIT (M, A) = -0.66 / -0.66 / -0.64. P(M>qM95 et A>qm95) = 0.06 / 0.07 / 0.09 % contre 0.35 / 0.35 / 0.39 % sous indépendance ; P(M>qM95 seul) = 5.81 / 6.09 / 6.53 % [s01, s07].
- Croisements de quantiles : qM 0.03 / 0 / 0 %, qm 0.26 / 0 / 0 % (base 0), qz 0.02 / 0.07 / 0 % [s01].
- Cohérence : qz95·scale > qM95 dans 0.66 / 2.18 / 0.96 % ; qz05·scale < -qm95 dans 0.56 / 0.40 / 0.42 % ; qz50 jamais hors [qM95, -qm95] ; r_h hors enveloppe prédite 5.45 / 5.62 / 5.49 % (base 4.38 / 4.77 / 4.76 %) → défaut de queue, pas de médiane [s01].

### 1.4 Strates (classe, vol, année, fold)

- Classe, couv. 90 % M à h20 : metal 0.817, crypto 0.831, commodity 0.851, bond 0.878, index 0.887, fx_cross 0.898, fx 0.910 ; base : metal 0.849, crypto 0.854, fx 0.918, index 0.927. La base est déjà miscalibrée par classe (quantiles poolés) et la tête ajoute -3 à -4 pp sur metal/crypto [s02, s07]. q95/scale empirique h20 : crypto 3.00, metal 3.12, fx_cross 2.55 contre index 2.07, fx 2.09 ; la tête prédit 2.25 / 2.08 / 2.44 / 1.92 / 2.23 (elle écrase l'écart) [s03].
- Vol : couv. 90 % M du quintile Q1 au Q5 de scale — h1 0.893→0.869, h5 0.899→0.861, h20 0.887→0.858 ; élasticité θ(log M ~ log scale) = 0.886 / 0.906 / 0.911 (R² 0.420 / 0.426 / 0.419) → rv_20 sur-disperse les jours à forte vol [s04].
- Fold : skill M h5 f1 +0.6, f2 +2.4, f3 -0.4, f4 +2.7, f5 +2.4 % ; h20 f3 -1.3 % ; A h5 f2 -1.3 % [s02].
- Année : skill M h20 2017 -1.4 %, 2020 -0.5 %, 2021 -2.4 % ; M/scale moyen h20 = 1.73 en 2025 contre 0.83-1.05 les autres années (h1 2025 : 1.05) → la normalisation casse en régime de tendance [s02].
- Features : corr. de rang résiduelle (M/scale − qM50/scale) avec 14 features OHLC/vol ≤ 0.042 (gap 0.005, upper_wick 0.002) → peu de signal neuf [s05].

### 1.5 Structure de la barre (le fait porteur)

- R = M+A ; R/scale aux quantiles .1/.25/.5/.75/.9/.95/.99 (h1) = 0.87, 1.13, 1.52, 2.06, 2.75, 3.31, 5.02 ; θ(log R ~ log scale) = 0.901 / 0.920 / 0.919 ; R² = 0.797 / 0.816 / 0.803 ; R²(log M) = 0.062 / 0.131 / 0.206 ; R²(log A) = 0.059 / 0.105 / 0.151 [s06].
- p = M/R : moyenne 0.512 / 0.510 / 0.513, écart-type 0.32 ; ρ(p, R/scale) = -0.041 / -0.033 / -0.013 ; p moyen par classe 0.473-0.548 [s06, s07].
- Position du close dans [low, high] : (r+A)/R moyenne 0.508 / 0.518 / 0.528 ; quantiles .05/.1/.25/.5/.75/.9/.95 = 0.055, 0.107, 0.248, 0.510, 0.772, 0.904, 0.949 ; 10.4 / 12.2 / 13.7 % dans le top 10 %, 9.3 / 9.6 / 9.4 % dans le bottom 10 % → quasi uniforme [s06].

## 2. Évaluation correcte d'une prévision de bougies — et chiffres

`eval_heads._candle_block` ne mesure que : pinball moyen (5 niveaux), couverture [q05, q95] marginale, PIT marginal par interpolation. Il manque le joint, la cohérence et le score de barre. Proposition :

1. **Pinball par niveau** + DM par date (moyenne cross-sectionnelle des pertes) : la moyenne masque le renversement de signe au q95 à h5/h20 (§1.1).
2. **CRPS des excursions** (`samples_from_quantiles`) : M 0.004008 / 0.009215 / 0.019559 vs base 0.004209 / 0.009523 / 0.020008 ; A 0.004299 / 0.009839 / 0.020086 vs 0.004474 / 0.010044 / 0.020363 [s01].
3. **Couverture jointe** P(M ≤ qM95 et A ≤ qm95) vs 0.95² et 90/90 vs 0.9², comparée au **produit des marges empiriques** (pas seulement au nominal, puisque les marges sont fausses).
4. **Energy score bivarié** sur (M, A) : ES = E‖X−y‖ − ½E‖X−X'‖, 32 tirages stratifiés par marge, couplage indépendant ; variantes comonotone / contre-monotone pour mesurer la sensibilité au couplage. Plus le **CRPS de la largeur** R = M+A.
5. **Barre reconstruite** : high = C·exp(qM95), low = C·exp(−qm95), close = C·exp(qz50·scale) ; contenance, MAE (bps), direction (acc., F1), part de « haussier » prédits vs réalisés.
6. **PIT marginal** (KS) **et PIT joint** : la corrélation des PIT (-0.66) est le diagnostic de copule ; sous indépendance u_M·u_A n'est pas uniforme.

| h | joint 95/95 | prod. marges | joint 90/90 | prod. marges | base 90/90 | ES tête | ES base | gain | ES contre-mon. | ES comono. | CRPS(R) tête | CRPS(R) base |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.8827 | 0.8856 | 0.7815 | 0.7651 | 0.8257 | 0.006653 | 0.006917 | +3.8 % | 0.006596 | 0.007202 | 0.004835 | 0.005450 |
| 5 | 0.8825 | 0.8853 | 0.7937 | 0.7797 | 0.8124 | 0.015338 | 0.015658 | +2.0 % | 0.015208 | 0.016553 | 0.011226 | 0.012131 |
| 20 | 0.8752 | 0.8783 | 0.7927 | 0.7800 | 0.8126 | 0.032048 | 0.032463 | +1.3 % | 0.031876 | 0.034497 | 0.023926 | 0.025250 |

[s01, s03] unités log absolues par ligne ; nominal 95/95 = 0.9025, 90/90 = 0.81. CRPS(R) contre-monotone 0.004976 / 0.011544 / 0.024760 (gain vs base 8.7 / 4.8 / 1.9 %) ; couplage comono. 8 % pire que l'indépendance pour l'ES (h1), contre-monotone 0.9 % meilleur → le couplage change le score de 0.9 à 8 %.

| h | MAE high bps (base) | MAE low | MAE close | barre contenue (base) | close réalisé dans l'env. | acc. dir. | F1 up | part up prédite (réalisée) |
|---|---|---|---|---|---|---|---|---|
| 1 | 139.9 (178.7) | 152.2 | 85.4 | 0.8827 (0.9030) | 0.9455 | 0.524 | 0.546 | 0.539 (0.510) |
| 5 | 311.2 (389.6) | 354.7 | 192.5 | 0.8825 (0.8971) | 0.9438 | 0.516 | 0.601 | 0.694 (0.519) |
| 20 | 672.3 (811.5) | 729.6 | 389.3 | 0.8752 (0.8937) | 0.9451 | 0.522 | 0.634 | 0.780 (0.527) |

[s03] médiane du rapport largeur prédite / réalisée = 2.82 / 2.84 / 2.85 : l'enveloppe est large en moyenne et trop étroite en queue ; direction du close au taux de base, mais 78 % de « haussier » prédits à h20 contre 52.7 % réalisés (rétrécissement vers une constante positive).

### 2.1 Référence paramétrique : maximum d'un mouvement brownien

BM de volatilité σ sur h barres : P(max ≤ x) = 2Φ(x/(σ√h)) − 1 sans dérive ; avec dérive μ : Φ((x−μh)/(σ√h)) − exp(2μx/σ²)·Φ((−x−μh)/(σ√h)) (réflexion). Quantiles sans dérive aux niveaux .05/.25/.5/.75/.95 : 0.063, 0.319, 0.675, 1.150, 1.960 ; empiriques (M/scale) h1 : 0.031, 0.314, 0.674, 1.195, 2.306 ; h20 : 0.070, 0.336, 0.705, 1.236, 2.464 [s01, s03]. Le BM colle au centre, sous-estime la queue 0.95 de 18 % (h1) à 26 % (h20) et ignore la masse en 0 [s01]. Pinball M de BM0 : 0.001844 / 0.004190 / 0.008860 ≈ base 0.001851 / 0.004200 / 0.008866 ; couverture 90 % 0.848 / 0.864 / 0.861. Avec dérive mu_z : 0.001848 / 0.004198 / 0.008881, couverture 0.849 / 0.865 / 0.863 ; corr(mu_z, z_h) = 0.054 / 0.016 / 0.044 → la dérive prédite n'apporte rien [s03].

## 3. Littérature (courte)

- **Scores propres, calibration** : Gneiting & Raftery (2007, JASA) ; Gneiting & Katzfuss (2014, ARSA) ; PIT Diebold, Gunther & Tay (1998, IER) ; tests de couverture Christoffersen (1998, IER). Le score d'énergie (Gneiting, Stanberry, Grimsby, Schubert & Walz, 2008, TEST) est strictement propre pour une loi multivariée : c'est le score bivarié de référence pour (M, A) ; il exige un couplage explicite.
- **Quantile regression forests** : Meinshausen (2006, JMLR) — distribution conditionnelle complète via les poids de feuilles ; alternative aux 5 régressions pinball indépendantes, voie vers un joint par échantillonnage, coût plus élevé.
- **Conformal** : CQR Romano, Patterson & Candès (2019) ; séries temporelles Stankeviciute, Alaa & van der Schaar (2021) ; multivarié par copule Messoudi, Destercke & Rousseau (2021, PRL). Cadre naturel pour la couverture jointe 0.90 ; score joint = max des dépassements normalisés, car marges dépendantes.
- **Maximum de brownien** : principe de réflexion (Feller 1965 ; Karatzas & Shreve 1991 ; Harrison 1985, §1.8) ; vol range-based : Parkinson (1980), Garman & Klass (1980, JB), Alizadeh, Brandt & Diebold (2002, JF) — d'où ATR/Parkinson comme meilleur normalisateur que rv_20 (§1.4, [s05]).
- **OHLC / intervalles** : Gonzalez-Rivera, Luo & Ruiz (2020, JAE 35:373-390) : régions de prédiction bivariées (centre/log-range) transformées en bornes haute/basse ; Huang & Hsu (2020, REVSTAT 18:131-151) : ARMA-GARCH bivarié sur les excursions définies comme M et m, cohérence par min/max (8 inversions sur 15 000) ; Yu et al. (2026, arXiv:2607.26792) nomment « quantile crossing » et « K-line crossing » (low > open/close, high < open/close) et proposent une projection post-hoc.
- **Manque** : aucune évaluation jointe (couverture jointe, ES) de l'enveloppe T+H dans ces travaux ; les articles OHLC évaluent les bornes marginalement — c'est le trou que §2 comble.

## 4. Approches classées

Probabilité = P(gain OOS significatif sur la métrique cible, protocole 5 folds / seed 0 inchangé).

**A1 — Meilleure échelle de volatilité + calibration (h, classe) — p ≈ 0.85.** Hyp. : l'edge de la tête est la normalisation par la vol ; rv_20 est bruité et mean-reverting (θ≈0.9) ; ATR-14 est meilleur et les quantiles poolés écrasent les classes (§1.4). Spec : `scale = atr_14_pct·√h` dans `models/baselines.py` + `run_heads.py` (cible y/scale), puis facteur s(h, classe) via `calib.scale_calibrator` sur folds train. Métrique : pinball par h/niveau, couv. 90 par classe, joint 95/95, ES. Coût 1 j. Mesuré : bat déjà la tête en pinball à h5/h20 [s06].
**A2 — Conformal par (h, classe) sur les queues, joint — p ≈ 0.80 (couverture) / 0.25 (pinball).** Hyp. : le déficit de couverture est un problème de queue, hétérogène par classe. Spec : score s = max(qM95−M, M−qM05)/scale (et symétrique pour A), quantile (1−α) sur fold de calibration, facteur multiplicatif par (h, classe) ; joint : score max{(M−qM95)⁺, (A−qm95)⁺}/scale avec α/2 (Bonferroni) ou copule. `calib.conformal_interval` existe (additif) ; préférer le multiplicatif normalisé. Métrique : couverture jointe, pinball (quasi inchangé), ES. Coût 0.5 j, sans ré-entraînement.
**A3 — Reparamétrisation largeur + position (R, p) — p ≈ 0.60.** Hyp. : R est expliqué par la vol (R² 0.80), p est quasi indépendant de R (ρ −0.04) et le close est quasi uniforme dans la barre (§1.5). Spec : tête R sur les quantiles de R/scale, tête position ; reconstruire M = R·p, A = R·(1−p) avec p ≥ r/R si r>0 ; ouverts : `labels.py` (R_h, p_h), bloc ③ de `run_heads.py`. Métrique : ES, CRPS_R, couverture jointe, cohérence par construction. Coût 2-3 j.
**A4 — Tête jointe (M, A, r) par copule / multi-sorties — p ≈ 0.45.** Hyp. : les trois têtes sont indépendantes alors que la copule est fortement négative (corr PIT −0.66 ; dépassements hauts simultanés 6× plus rares que l'indépendance). Spec : copule empirique des 3 PIT sur folds train (strates vol×classe), 64 tirages, M ≥ max(r,0), A ≥ max(−r,0) imposés. Métrique : ES, joint, CRPS_R, croisements. Coût 3-5 j.
**A5 — Quantiles paramétriques BM à dérive — p ≈ 0.35.** Hyp. : loi d'excursion du BM = prior sans variance d'estimation. Spec : q_k = scale·F⁻¹_BM(k ; μ=mu_z), formule de réflexion (testée, `bm_max_cdf`), + facteur de volatilité / composante de saut pour la queue. Métrique : pinball, couverture, ES. Coût 0.25 j. Mesuré : BM0 = base en pinball mais couverture 0.85-0.86, queue 18-26 % trop basse ; à garder comme prior/plancher, pas comme modèle final [s03].
**A6 — Features dédiées (vol intraday, gap, wick J−1, saisonnalité) — p ≈ 0.20.** Hyp. : la forme de la bougie précédente prédit l'excursion au-delà des 46 features. Spec : ajouter RV intraday 1h, gap overnight, ratios de mèches ; ré-entraîner ③. Métrique : pinball, ES. Coût 2-3 j. Mesuré : corr. résiduelles ≤ 0.042, gap 0.005, upper_wick 0.002 ; ces features sont déjà dans `FEATURE_COLS` [s05].

## 5. Verdict

- **Atteignable** : couverture jointe ≈ 0.90 et cohérence K-line par construction à coût quasi nul (A2 + projection) ; une meilleure échelle de vol, qui à elle seule bat la tête ML en pinball à h5/h20 (A1 : 0.004097 vs 0.004102 ; 0.008632 vs 0.008730) ; une enveloppe jointe largeur+position exploitant la structure mesurée (A3).
- **Non atteignable en l'état** : un edge ML sur les excursions au-delà de la normalisation par la vol. Le pinball n'est significatif qu'à h1 (DM p=1e-7), pas à h5/h20 (p=0.116 / 0.596) ; au q95 la tête est battue par la base à h5/h20 (p=0.089 / 0.058) ; la direction du close est au taux de base (0.516-0.524) et le head de dérive n'apporte rien (corr 0.054 / 0.016 / 0.044) ; 5.5 % des r_h sortent de l'enveloppe prédite, contre 4.4-4.8 % pour la base.
- **Prochaine expérience la plus utile** : (1) refaire baseline **et** tête avec `scale = atr_14_pct·√h` et un facteur conforme (h, classe) ; évaluer la grille du §2 (joint 95/95, ES, CRPS_R, pinball q95) — 1 à 2 jours, sans nouvelle feature ; (2) seulement ensuite, la tête (R, p) jointe. Ne pas investir dans de nouvelles features ni dans un modèle de dérive tant que (1) n'est pas fait.

## 6. Limites

Couplage des marges quantiles pour l'ES non identifié par les données (indép. vs contre-monotone : 1-9 % d'écart) ; base OOF de [s06] ajustée sur les 4 autres folds de test et non sur le train complet (biais jugé négligeable à 230k lignes) ; un seul seed (0) ; la stabilité temporelle de la copule n'est pas testée.

## 7. Commandes (chaque chiffre ci-dessus)

```bash
cd D:/SKULD/_scratch/research_candles
../../.venv/Scripts/python.exe s00_audit.py        # lignes valides, NaNs
../../.venv/Scripts/python.exe s01_marginal.py     # marges, dépendance, joint, cohérence, PIT -> s01_out.json
../../.venv/Scripts/python.exe s02_strata.py       # classe, année, volQ, fold -> s02_out.json
../../.venv/Scripts/python.exe s03_joint.py        # ES bivarié head/base/BM, CRPS(R), barre, BM0 -> s03_out.json
../../.venv/Scripts/python.exe s04_bias_dm.py      # DM, élasticité, biais du close, zéros -> s04_out.json
../../.venv/Scripts/python.exe s05_vol_norm.py     # normalisateurs, corr. résiduelles -> s05_out.json
../../.venv/Scripts/python.exe s06_range_oof.py    # baseline OOF par normalisateur, R/p -> s06_out.json
../../.venv/Scripts/python.exe s07_copula_class.py # couverture base par classe, queue jointe -> s07_out.json
```
