# Audit indépendant de l'évaluation — SKULD phase 2

Périmètre : façon de tester/évaluer (`evalp.py`, `eval_clean.py`, `metrics.py`, `splits.py`, `eval_heads.py`,
`run_heads.py`, `final_strategy.py`). Méthode : lecture + scripts jetables `_scratch/research_eval/s01..s08`
(sorties `s01_out.txt` … `s08_out.txt`). Toute valeur citée sort d'un de ces scripts ou d'un JSON de `reports/` ;
le tag `[sNN]` désigne le script. Rien n'est estimé.

## 1. Verdict (5 lignes)

1. **Le harnais corrigé est fiable en comptabilité** : grille jours ouvrés (98.5 % des pas non-crypto = 5 barres,
   max 5 ; 0 période simple ≤ -1), périodes disjointes sur clôtures réelles, rendements simples, coûts mesurés,
   HAC, bootstrap, permutation ; réplication indépendante 0.9055 vs 0.9072 publié [s03 vs eval_clean_1d.json].
2. **Le résultat économique n'est pas un résultat de skill** : même univers, l'équipondéré long-only passif fait
   Sharpe 0.999 (t_hac 3.63) contre 0.907 ; la stratégie a un bêta de 1.149 (t 9.49) sur ce marché, un alpha de
   t 0.78 et un Sharpe couvert de 0.245 (t 0.87) ; écart stratégie − passif : t HAC 1.55 [s03, s05 §8, s06 §B].
3. **« Dollar-neutral » n'est vrai qu'en notionnel** : bêta jambe longue 2.67 vs 0.26 jambe courte (net 0.92 ;
   permutation 0.00 ± 0.01) ; la jambe longue est 72–75 % du temps quatre indices actions [s07, s08].
4. **Multiplicité sous-comptée** : 173 variantes rapportées (dont 15 baselines), pas 15–30 ; DSR 0.81 à 30,
   0.74 à 60, 0.69 à 93, 0.62 à 173, 0.54 avec la variance inter-essais empirique ; le 0.94 publié tombe à 0.81.
5. **Têtes : skill marginal, mesure honnête** : direction = taux de base à h5/h20 (BSS -0.0001 / -0.0010),
   h1 p 0.016 ne survit pas à 173 essais ; CRPS bat le taux de base de 1.2 % (p 0.037) et GARCH-t recalibré de
   6.8–8.7 % (p ≤ 5e-5) ; couverture 0.885–0.888 < 0.90 et 7.7–8.0 % des |y| hors support des quantiles.
   Restent fragiles même dans le harnais : filtre de spread (0.907 → 0.820), classes post-hoc (0.907 → 0.808),
   pas de SPA/RC, essais codés en dur, bêta non traité, fit/val non purgés.

## 2. Tableau des constats

| # | fichier:ligne | sév. | constat (mesuré) | correction |
|---|---|---|---|---|
| 1 | `final_strategy.py:70` | bloquant | `dates[::5]` sur le calendrier civil : 24.0 % de dates de week-end (crypto seule) ; pas non-crypto 54.7 % <5, 13.1 % =5, 32.2 % >5, max 15 → `r_h5` chevauchants [s03] | grille jours ouvrés, pas de h barres (98.5 % =5) |
| 2 | `final_strategy.py:89-96` | bloquant | P&L = Σ w·`r_h` (log, bar-index) sur dates civiles : durée et rendement incohérents ; somme de logs → 0.808 vs 0.907 [s03] | `expm1` du log-ratio de clôtures réelles asof, périodes disjointes |
| 3 | `final_strategy.py:65`, `data/spreads.csv` | important | filtre spread ≤15 bps mesuré 2023–2026 = test ; 7 noms n'entrent que par cette table (BTC-USD, EUR-CZK, EUR-PLN, EUR-ZAR, USD-DKK, USD-PLN, USSC2000) ; 0 crypto dans la table pré-2016 (60 → 55 noms) [s03] | table pré-test : 0.820, coût/période 9.73e-5 vs 7.68e-5 (+27 %) [eval_clean_pre2016_1d.json] |
| 4 | `final_strategy.py:35` | important | classes gagnantes choisies d'après les IC par classe de la phase 1 (sur le test) ; toutes classes 0.808, q=0.33 0.882, q=0.10 0.805, équipondéré 0.867 [s03] | figer univers/classes avant 2016 ; pré-enregistrer un jeu de paramètres |
| 5 | `final_strategy.py:69,88`, `evalp.py:128` | bloquant (interprétation) | « dollar-neutral » : bêta 1.149 (t 9.49, R² 0.535) à l'EW v1, alpha +2.18e-4/période (t 0.78), Sharpe couverte 0.245 (t 0.87) ; bêta long 2.67 vs short 0.26 [s05 §8, s06 §B, s07] | neutraliser le bêta (w ∝ s/β) ; rapporter alpha HAC + Sharpe couverte ; benchmark EW 0.999 (t_hac 3.63), écart t 1.55 [s03] |
| 6 | `evalp.py:236`, `final_strategy.py:126-128` | important | DSR à n_trials fixes 15/30/50 ; budget réel 173 (93 econ + 15 xsec + 20 xsec_variants + 45 meta) [s04 §7] | compter chaque essai ; DSR 0.876/0.811/0.757/0.737/0.688/0.633 à 15/30/50/60/93/150 [s03] ; 0.617 à 173 |
| 7 | `metrics.py:189-207` | important | la DSR suppose V[SR]=1/(n-1) entre essais ; les 173 essais vont de -0.33 à +0.94 (ann.) et sd/période 0.0454 > 0.0419 [s06 §C] | variance empirique des SR : E[max] 0.808 → 0.877 ann., DSR 0.617 → 0.535 |
| 8 | `econ_xsec.py` (IC), `eval_clean.py:114` | important | IC quotidien h>1 chevauchant avec t naïf : h5 7.77 → HAC(4) 5.32 ; h20 11.36 → HAC(19) 4.31 [s04 §3] | IC sur périodes disjointes (0.0602, t_hac 4.50, n 571) ou HAC lag h-1 |
| 9 | `eval_clean.py:113-114` | important | l'IC publié 0.060 est surtout un effet d'univers : 0.0355 sur 93 noms → 0.0562 sur l'univers v1 (brut) → 0.0609 avec EMA ; lissage = +0.005 [s05 §3b] | publier IC panneau complet ET univers ; dire qu'il est post-sélection |
| 10 | `splits.py:91-100` | mineur | `inner_val_split` ne purge pas fit/val : 0.16–0.28 % des lignes fit (h5), 0.64–1.11 % (h20) ont un label qui atteint la val ; 0 ligne val n'atteint le test ; écart train→test min = h+1 [s05 §4] | purger fit contre val de h barres avant l'early stopping |
| 11 | `run_heads.py:133-135,147,192` | mineur | early stopping (50 rounds) sur les 15 % finaux du train ; ~20 modèles/fold choisis sur la même val, sans refit | val purgée + refit, ou CV interne par blocs |
| 12 | `run_heads.py:131,145` | important | lignes `tb_h=-2` (double touche) exclues de l'entraînement ET de l'évaluation : 7 851 à h1 (3.4 %), 526 à h5, 75 à h20 ; `-3` = sentinelle NaN [s02] | classe « indécis » ou scoring séparé ; publier la part exclue par fold |
| 13 | `labels.py:142-146` | important | `tb_h` défini avec le même σ_t que `z` et `rv_20` : le +4–6 pp de TB mesure la volatilité — h5 TB acc 0.436 vs 0.377 mais log-loss direction = base (p 0.94) ; h20 TB DM p 0.224 [s01] | barrières sur σ_train fixe ; skill TB conditionnel à σ ; ne pas vendre TB comme direction |
| 14 | `labels.py:137` | important | `dir_h = r_h>0` contient la dérive (base 0.5103 / 0.5188 / 0.5267 ; par fold 0.5027 → 0.5064) et aucun seuil de coût : h1, 9.3 % des \|r\| < spread A/R (5.0 % < 0.5 spread) [s04 §6, s02] | label `r_h > c_t` (spread + slippage) et/ou signe conditionnel à la dérive ; skill par fold |
| 15 | `eval_heads.py:67-68` | mineur | `dir_acc_base = max(part)` alors que le modèle est seuillé à 0.5 (AUC 0.535 / 0.530 / 0.569) | seuiller au taux de base d'entraînement ; publier AUC et BSS |
| 16 | `eval_heads.py:177-180` | mineur | DM des bougies sur \|y − médiane\| mais le chiffre publié est la moyenne des pinballs (5 niveaux) : test ≠ métrique | DM sur la perte pinball moyenne par ligne (comme pour r) |
| 17 | `eval_heads.py:137` | mineur (bug) | `pinball_garch_q50 = pinball(yg, sh*0.0, 0.5)` : quantile 0 au lieu du q50 | corriger (champ non utilisé dans les rapports) |
| 18 | `eval_heads.py:172` | mineur | PIT bougies = interpolation linéaire des 5 quantiles (placeholder laissé) | PIT par échantillonnage comme pour r |
| 19 | `metrics.py:63-78`, `eval_heads.py:110` | mineur | CRPS sur 201 pseudo-échantillons : écart vs 2001 = 9e-8 → l'approximation E8 est un non-problème ; mais 7.7–8.0 % des \|y\| hors support [min,max] (p99 0.0727 vs max moyen 0.0198 à h1) [s02, s04 §2] | CRPS = 2∫F dτ sur ≥19 niveaux ou loi à queues lourdes ; déclarer la troncature |
| 20 | `metrics.py:110-127` | mineur | ECE 10 bins sur [0,1] alors que p ∈ [0.274, 0.800] : pooled 0.0053 mais 0.0173 en f2 ; BSS 0.0034 ; couverture 0.885–0.888 [s01] | ECE sur bins quantiles + calibration (pente/intercept) ; ECE n'est pas une score propre |
| 21 | `evalp.py:178-186` | mineur | `w_prev` sur le frame fusionné : une sortie d'univers n'est pas facturée (turnover 0.490 vs 0.499 plein univers [s03]) | turnover sur l'univers complet ; écart ≈ 1.4e-6/période |
| 22 | `evalp.py:101-110` | mineur | clôture asof : 15.7 % des entrées / 12.7 % des sorties sur une clôture antérieure (fériés, trous) → période de durée variable, prix périmé | refuser un close périmé > 3 j ou reporter la rebalance ; publier la staleness |
| 23 | `evalp.py:295-311` | mineur | permutation intra-date correcte (garde turnover/coûts ; mean -0.63, p95 -0.19, max 0.10) mais ne corrige pas la multiplicité | Reality Check / SPA sur la famille de P&L, ou bootstrap best-of-K |
| 24 | `eval_clean_cost2_1d.json` | mineur | coûts ×2 → 0.848, ×3 → 0.786 [s03] ; ni slippage ni impact | stress ×1/×2/×3 + slippage ; publier le coût qui annule l'alpha |
| 25 | `docs/RESULTS.md:115-118` | important | « DSR30 = 0.94 » présenté comme quasi-passe alors que le harnais était bogué, 30 essais sous-estimé, bêta non traité | réécrire §4/§6 avec 0.907, DSR N=173, alpha net de bêta |
| 26 | `docs/RESULTS.md:107-108` | mineur | le passif « 1.01 » est cité en §5 mais jamais opposé au résultat principal (0.999 vs 0.907 ; écart t 1.55) | mettre le benchmark passif dans le tableau principal avec alpha HAC |

## 3. Top 5 corrections par impact chiffré

1. **Bêta marché / alpha** : Sharpe 0.907 (t_hac 3.34) → alpha +2.18e-4/période (t 0.78), Sharpe couverte 0.245
   (t 0.87), benchmark EW long-only 0.999 (t_hac 3.63), écart t 1.55 ; bêta long 2.67 vs short 0.26 [s03, s05,
   s06, s07]. Seule correction qui change le verdict.
2. **Look-ahead de l'univers** (spreads pré-2016, classes figées) : 0.907 → 0.820, coût/période +27 %, 60 → 55
   noms, crypto supprimée (BTC-USD n'existe que par la table 2023-26) ; l'IC headline 0.060 → 0.0355 sur 93 noms.
3. **Compter les essais** : DSR 0.81 (30) → 0.62 (N=173) → 0.54 (variance empirique) ; le p 0.016 de la direction
   h1 devient 2.77 en Bonferroni ; publier N et un SPA/RC [s04 §7, s06 §C, s01].
4. **Grille + rendements simples** (déjà dans `evalp`) : 1.124 → 0.907 (−0.217), 0.808 en somme de logs ; folds
   f2 2.13 → 1.16, f3 1.60 → 0.86, f4 -0.15 → 0.44 ; 2022 -12.3 % → -5.5 % [s03].
5. **Recalibrer le benchmark avant de conclure G2** : GARCH-t couvre 93.1–93.9 % (nominal 90) ; recalibré ×0.83–0.85,
   CRPS 0.00681/0.01525/0.03063 → 0.00665/0.01490/0.02990 ; l'écart avec la tête passe de ≈10–11 % à 8.7/7.8/6.8 %
   (DM -16.2/-10.4/-4.05, p ≤ 5e-5) : G2 tient, marge réduite [s06 §A].

## 4. Protocole d'évaluation corrigé (à suivre par l'implémentation)

**Splits.** Folds expanding f1..f5 (2016-17 … 2024-26) ; purge par instrument `ix ≤ first_test_ix − h − 1`
(vérifié : écart min = h+1 ; 0 ligne train dont le label atteint le test [s05 §4]) ; **purger aussi fit/val** ;
une val = une décision par famille. Features CS par date (vérifié : recalcul sur panneau tronqué → diff max 0.0
sur 20 features [s04 §5] ; `code`/`cls` catégorielles = apprentissage du drift du train, à documenter).
**Labels.** `r_h = log(C_{t+h}/C_t)` ; `z = r_h/(σ_t√h)`, σ_t = std 20 des log-rendements ≤ t ; `dir = 1[r_h > c_t]`,
c_t = spread_t + 2·slippage ; `tb` avec barrières sur σ_train fixe (casse la circularité).
**Métriques.** Pinball par niveau 5/25/50/75/95 ; `CRPS = 2∫₀¹ ρ_τ(y, q_τ) dτ` sur ≥19 niveaux ; DM sur pertes
moyennes par date (moyenne cross-section) avec HAC lag h−1 ; baselines = quantiles inconditionnels du train,
GARCH(1,1)-t **recalibré à 90 %**, quantiles glissants 250 j ; rapporter couverture 50/90, PIT (KS + histogramme),
ECE (bins quantiles), BSS, log-loss skill, AUC, **par fold**. Direction : log-loss vs base, Brier, ECE, reliability,
AUC, seuil au taux de base, test de calibration y~p (pente 1, intercept 0).
**Économie.** `R_k = Σ_i w_{i,k}(C_{i,k+1}/C_{i,k} − 1) − Σ_i |w_{i,k} − w_{i,k−1}|·0.5·s_i·1e-4·m`, périodes
disjointes (`next_ts(k)=ts(k+1)`), w figé à t_k ; turnover `Σ|Δw|` ≤ 2 par construction (publier le max) ;
m ∈ {1,2,3} + slippage ; **benchmarks obligatoires** : EW long-only même univers + alpha HAC (lag 5) + Sharpe
couverte ; critère de passage : alpha t > 2 **et** Sharpe couverte > 0.5.
**Inférence.** t HAC (lag h−1), bootstrap blocs 13/26/52, permutation intra-date, DSR avec N compté et V empirique,
SPA/Reality Check sur la famille, PBO si sélection ; p-values ajustées (Holm). **Stationnarité** : Sharpe par fold
et sous-périodes 2016-19 / 2020-22 / 2023-26 (test de Bai-Perron ou CUSUM sur le P&L). **Bougies** : score conjoint
sur l'enveloppe (M, −m, r) contraint par M ≥ r ≥ m (1.2–2.6 % de violations à la bande 95 %, 0 au médian [s02] ;
m seul : p 0.72 / 0.86). **Sanity** : injecter un signal synthétique à 2 SNR pour vérifier que la chaîne apprend
(test absent aujourd'hui).

## 5. Erreurs fréquentes et références

- Grille de rebalance sur calendrier civil → périodes qui se chevauchent → faux Sharpe (ici 1.124 → 0.907).
- Somme de log-rendements pour un portefeuille (0.907 → 0.808) ; période mesurée ≠ horizon du label.
- Univers, classes ou spreads estimés sur la période de test (ici 0.907 → 0.820, coût +27 %).
- Compter les essais « ronds » ; DSR sans comptage ; pas de SPA/Reality Check ; p-value unique comme preuve.
- t naïfs sur IC chevauchants ; DM sans HAC ; p-values sur 230 k lignes corrélées (h5 : 7.77 → 5.32).
- Benchmarks faibles présentés comme confirmation (GARCH non calibré à 93 % ; taux de base ; EW passif ignoré).
- Ignorer le bêta d'une stratégie « dollar-neutral » (bêta 1.149 ; alpha t 0.78 ; Sharpe couverte 0.245).
- Label binaire avec dérive et sans seuil de coût ; triple-barrière circulaire avec le σ de normalisation.
- Early stopping sur la fin du train sans purge ; même val réutilisée pour ~20 modèles.
- CRPS par échantillons de quantiles sans déclarer la troncature (7.7–8.0 % des |y| hors support).

Références : López de Prado (2018) *Advances in Financial Machine Learning* (purging/embargo, DSR) ;
Bailey & López de Prado (2012) *PSR*, (2014) *Deflated Sharpe Ratio* ; Bailey, Borwein, López de Prado & Zhu
(2017) *PBO* ; White (2000) *Reality Check* ; Hansen (2005) *SPA* ; Romano & Wolf (2005) ; Diebold & Mariano
(1995) ; Newey & West (1987) ; Politis & Romano (1994) bootstrap par blocs ; Gneiting & Raftery (2007) CRPS ;
Harvey, Liu & Zhu (2016) multiplicité ; Fama & MacBeth (1973) facteurs.

## Sources exécutées

`s01_reports.py`→`s01_out.txt` (JSON de `reports/`) · `s02_preds.py`→`s02_out.txt` (prédictions) ·
`s03_backtest.py`→`s03_out4.txt` (harnais corrigé vs v1, univers, B&H, DSR, folds) ·
`s04_audit.py`→`s04_out.txt` (IC, purge, CS, labels, essais) · `s05_fixes.py`→`s05_out.txt` (IC par univers,
purge, alpha/bêta) · `s06_garch_beta_dsr.py`→`s06_out.txt` (GARCH recalibré, bêta par fold, DSR empirique) ·
`s07_beta_check.py`→`s07_out.txt` (bêta des jambes, permutation) · `s08_stability.py`→`s08_out.txt` (stabilité
de la sélection). Rapports : `reports/eval_clean_1d.json`, `eval_clean_pre2016_1d.json`, `eval_clean_cost2_1d.json`.
