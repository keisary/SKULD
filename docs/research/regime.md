# Régimes de marché et P&L des portefeuilles cross-sectionnels P1/P3
Question : le P&L (et l'IC) de P1/P3 (vague C, `docs/EXP_PORTFOLIO_V2.md`) dépend-il d'un régime de
volatilité, de dispersion, de breadth ou de tendance, mesuré avec l'information ≤ t ? Réponse courte :
**non pour le P&L net** (dépendance faible, instable, nulle intra-demi-échantillon), **oui pour l'IC**
(meilleur en vol/dispersion élevées, facteur 1.6 à 4.5 entre terciles extrêmes, stable sur les deux
moitiés) ; les portes testées **dégradent** le Sharpe. Chiffres : `_scratch/regime_measure.py` →
`_scratch/regime_results.json` (scripts non commités) ; chaque valeur citée en sort.
## 1. Données et méthode
- P1 (score `cs`) et P3 (score `v0`), poids `proj_beta_cls`, q=0.15, hl=5, coûts ×1, 59 instruments
  (spread pré-2016 ≤ 15 bp) : reconstruction exacte de `scripts/exp_portfolio_v2.py` (import du module).
  Contrôle : h=5, 571 périodes, P1 Sharpe 1.676 / t_hac 4.73, P3 1.665 / 5.15 (identiques au rapport) ;
  h=20, 142 périodes, P1 1.374 / 6.48, P3 1.386 / 6.05 (identiques à `robustness_portfolio_v2.json`).
  Périodes : 2016-01-04 → 2026-12-08 (h=5), → 2026-10-27 (h=20).
- Régime à chaque date de rebalance t, calculé sur le panneau quotidien (93 instruments) avec les
  définitions de `src/skuld/features_cs.py` : `cs_mkt_vol_20` = moyenne de `rv_20` ; `med_rv` =
  médiane de `rv_20` ; `cs_disp_20` = écart-type cross-sectionnel (ddof=1) de `ret_20` ; `cs_breadth_20`
  = part des `ret_20 > 0` ; `cs_mkt_ret_20` = moyenne de `ret_20` ; `cs_mkt_ret_1` = moyenne de `ret_1`.
  Toutes sont trailing à t (aucune information > t) ; elles sont constantes par date dans le panneau.
- Découpes : terciles/quintiles **plein échantillon** (quantiles in-sample, descriptifs) ; par cellule :
  rendement moyen/période, Sharpe annualisé (√(252/h)), t HAC (lag h−1), part, n, IC Spearman moyen
  (score vs rendement log de la période). Stabilité : moitiés temporelles (H1/H2) et folds f1–f5.
- Portes : seuil = médiane roulante 252 jours de bourse de la variable (incluant t, min. 126 obs),
  calculée sur la série quotidienne ; décision à t, appliquée au P&L de la période [t, t+h].
## 2. P&L par tercile de régime — h=5 (cellule = Sharpe / IC moyen ; n = 190/190/191)
| variable | P1 q1 | P1 q2 | P1 q3 | P3 q1 | P3 q2 | P3 q3 |
|---|---|---|---|---|---|---|
| vol (`cs_mkt_vol_20`) | 0.82 / .050 | 1.91 / .047 | 2.26 / .088 | 0.98 / .044 | 2.54 / .045 | 1.44 / .079 |
| dispersion (`cs_disp_20`) | 1.27 / .033 | 1.71 / .058 | 2.07 / .095 | 1.92 / .021 | 1.49 / .051 | 1.58 / .095 |
| breadth (`cs_breadth_20`) | 0.96 / .063 | 1.88 / .051 | 2.24 / .073 | 1.27 / .059 | 1.99 / .053 | 1.78 / .055 |
| tendance (`cs_mkt_ret_20`) | 1.48 / .081 | 1.19 / .027 | 2.39 / .078 | 1.13 / .073 | 2.56 / .038 | 1.37 / .057 |

Base h=5 : P1 6.44 bp/période, SR 1.68, t 4.73, vol 1.94 %, ann 3.28 % ; P3 5.70 bp, SR 1.67, t 5.15, vol 1.73 %, ann 2.90 %.
## 3. P&L par tercile de régime — h=20 (n = 47/47/48)
| variable | P1 q1 | P1 q2 | P1 q3 | P3 q1 | P3 q2 | P3 q3 |
|---|---|---|---|---|---|---|
| vol | 1.14 / .078 | 1.42 / .047 | 1.55 / .164 | 1.59 / .087 | 1.41 / .041 | 1.23 / .141 |
| dispersion | 1.38 / .047 | 1.41 / .082 | 1.37 / .159 | 1.43 / .037 | 1.56 / .081 | 1.20 / .151 |
| breadth | 1.61 / .096 | 1.40 / .085 | 1.16 / .108 | 1.31 / .099 | 1.72 / .068 | 1.18 / .103 |
| tendance | 1.77 / .062 | 1.23 / .135 | 1.15 / .092 | 1.70 / .056 | 1.21 / .126 | 1.20 / .089 |

Base h=20 : P1 26.60 bp, SR 1.37, t 6.48, vol 2.44 %, ann 3.37 % ; P3 25.38 bp, SR 1.39, t 6.05, vol 2.31 %, ann 3.22 %.
**Lecture P&L.** Aucun bucket n'a de rendement moyen négatif (min. quintile : 1.9 bp h=5, 2.7 bp h=20).
Les motifs de Sharpe par tercile ne sont ni monotones ni stables : P1 h=5 vol 0.82→2.26 mais P3
0.98→2.54→1.44 ; h=20 P1 dispersion 1.38/1.41/1.37 et breadth décroît 1.61→1.16. Corrélations de
Spearman P&L~vol : +0.08 (P1 h5), +0.01 (P3 h5), +0.06/−0.05 (h20) ; **dans les demi-échantillons
elles tombent à +0.01/−0.03 (P1 h5) et −0.02/−0.10 (P3 h5)** ; la corrélation plein-échantillon
(+0.15 Pearson P1 h5) reflète la dérive temporelle (H2 SR 2.41 vs H1 0.98), pas un effet de régime.
Terciles P1 h5 vol : H1 1.25/0.22/1.38, H2 2.62/1.78/2.83 ; folds f1 1.1/1.1/−0.3, f2 1.1/1.2/−1.6,
f4 −0.2/3.0/4.0, f5 3.0/2.4/1.9. Conclusion : pas de dépendance robuste du P&L au régime.
## 4. Qualité du signal (IC) : dépendance nette à la vol et à la dispersion
- IC~vol (Spearman) : +0.09 (P1 h5), +0.09 (P3 h5), +0.17 (P1 h20), +0.13 (P3 h20) ; IC~dispersion :
  +0.11, +0.13, +0.16, +0.16 ; IC~breadth ≈ 0 (−0.03 à +0.01) ; IC~tendance instable (−0.05 h5, +0.06 h20).
- IC croît du tercile bas au tercile haut pour vol et dispersion (sauf P1 vol, q1≥q2), aux deux horizons
  et portefeuilles (tableaux §2–3) : ex. h20 P1 vol .078/.047/.164, dispersion .047/.082/.159 ; P3
  h20 dispersion .037/.081/.151 ; P1 h5 dispersion .033/.058/.095 ; P3 h5 dispersion .021/.051/.095.
- Stable sur les moitiés (Spearman IC~vol, H1/H2) : P1 h5 +0.11/+0.07, P3 h5 +0.09/+0.08 ;
  P1 h20 +0.17/+0.07, P3 h20 +0.18/+0.04. IC~dispersion : +0.14/+0.09, +0.14/+0.13 ; +0.23/+0.06,
  +0.23/+0.10. Interprétation : plus de dispersion/vol = plus d'opportunités cross-sectionnelles
  (cf. de Silva et al. 2001), mais l'amélioration de l'IC ne se traduit pas par un Sharpe supérieur
  stable ; l'IC plus élevé en vol haute ne suffit donc pas à construire une porte rentable.
## 5. Portes exploratoires (seuil = médiane roulante 252 j incluant t ; seuil causal)
| porte | part tradée h5 / h20 | P1 h5 | P3 h5 | P1 h20 | P3 h20 |
|---|---|---|---|---|---|
| G0 aucune (base) | 100 % | 1.676 (t 4.73) | 1.665 (t 5.15) | 1.374 (t 6.48) | 1.386 (t 6.05) |
| G1 `cs_mkt_vol_20` < méd. roul. | 63.9 % / 66.2 % | 1.474 (4.37) | 1.136 (3.44) | 1.233 (5.40) | 1.035 (3.70) |
| G2 `cs_disp_20` > méd. roul. | 44.3 % / 41.5 % | 0.907 (2.62) | 0.777 (2.41) | 0.550 (2.22) | 0.640 (1.94) |
| G3 G1 et G2 | 20.5 % / 21.8 % | 0.557 (1.84) | 0.160 (0.51) | 0.473 (1.52) | 0.372 (1.13) |

Sharpe conditionnel aux seules périodes tradées : G1 P1 h5 1.866 (P3 1.431) ; G2 1.375 / 1.175 ;
G3 1.241 / 0.353. G1 améliore le Sharpe conditionnel de P1 seulement (1.87 vs 1.68 ; P3 1.43 < 1.67),
et mettre 36 % des périodes à zéro (toutes à espérance positive) fait chuter la série complète :
**aucune porte n'améliore G0**. Ces tests sont **exploratoires** : 3 portes × 2 portefeuilles ×
2 horizons = 12 essais, à ajouter au registre (N 183 → 195) avant toute adoption.
## 6. Proposition de porte pré-enregistrable
Défaut recommandé : **aucune porte** (exposition continue). Seule candidate méritant un pré-enregistrement
(amélioration faible et non robuste en h, donc à ne pas adopter sur ces données) :

- Formule : `m_t = 0.5` si `cs_breadth_20(t) < median_{s ∈ [t-251, t]} cs_breadth_20(s)`, sinon `m_t = 1` ;
  `w_t ← m_t · w_t` (brut 0.5 au lieu de 1, poids relatifs inchangés), à chaque date de rebalance.
  Seuil causal : médiane des 252 derniers jours de bourse jusqu'à t inclus (min. 126 obs) ; toutes les
  features sont trailing à t (`cs_breadth_20` = part des `ret_20 > 0`).
- Effet exploratoire : h5 P1 1.676→1.785 (t 5.24), P3 1.665→1.697 (t 5.23) ; h20 P1 1.374→1.273,
  P3 1.386→1.438. Fraction à demi-exposition : 47.8 % (h5) / 52.1 % (h20) ; maxDD h5 P1 −2.48→−2.09 %.
- Pré-enregistrement : figer la formule avant toute nouvelle donnée ; tester en walk-forward ou sur
  données futures, une seule fois ; critère de passage proposé : hausse du Sharpe net h=5 sur P1 **et**
  P3, t_hac de la différence > 2, DSR recalculé au N mis à jour ; sinon conserver G0.
- Essais à compter : porte candidate = 4 essais (2 portefeuilles × 2 horizons), N 183→187. En comptant
  toute l'exploration de cette note (12 portes + 48 variantes de sizing sur 6 conditions × 2
  multiplicateurs × 4), N = 183 + 60 = 243 ; le DSR publié à 183 n'est pas valide sans cette mise à jour.
## 7. Littérature courte et annotée (transposable / non transposable)
1. **Moreira & Muir (2017, JF 72(4))**, volatility-managed portfolios : scaling par 1/vol réalisée
   améliore le Sharpe des facteurs action. Non transposable : portefeuille bêta-neutre et IC plus
   élevé en vol haute (l'inverse de la prémisse vol-managed).
2. **Barroso & Santa-Clara (2015, JFE 116(1))**, momentum has its moments : le vol-scaling aide le
   momentum car celui-ci crashe en vol haute. Non transposable : nos buckets vol haute sont les
   meilleurs (pas de crash), le mécanisme est absent.
3. **Daniel & Moskowitz (2016, JFE 122(2))**, momentum crashes : rebonds après panique. Utile pour
   distinguer un vrai risque de régime d'un artefact ; P7 momentum est négatif dans la vague C.
4. **Hamilton (1989, Econometrica 57(2))**, Markov-switching : régimes latents estimés sur les
   rendements. Transposable comme diagnostic, pas comme porte simple (estimation, look-ahead, 571 obs).
5. **Ang & Timmermann (2012, ARFE 4)**, revue des régimes (moyennes, vols, corrélations) : motive les
   tests de régime mais porte sur l'espérance de marché, pas sur un L/S dollar-neutre.
6. **de Silva, Sapra & Thorley (2001, FAJ 57(5))**, dispersion et gestion active : la dispersion
   cross-sectionnelle crée l'opportunité active. Directement transposable ; cohérent avec IC↑ quand
   `cs_disp_20`↑ (notre résultat).
7. **Moskowitz, Ooi & Pedersen (2012, JFE 104(2))**, time-series momentum : tendance et crisis alpha.
   Non transposable : `cs_mkt_ret_20` est un état de marché, pas un signal, et le portefeuille est
   cross-sectionnel bêta-neutre ; aucune dépendance monotone à la tendance n'est trouvée.
## 8. Limites
- Découpes par quantiles plein échantillon = descriptives (in-sample) ; seules les portes utilisent un
  seuil roulant causal, mais elles restent testées sur le même échantillon (2016–2026, N=571 h5 / 142 h20).
- P1 et P3 partagent les mêmes features et folds (ce ne sont pas deux découvertes indépendantes) et
  `fx_cross` porte ~70–78 % du P&L (vague C) : un effet de régime pourrait être un effet de classe.
- Variables de régime calculées sur le panneau 93 instruments (définition `features_cs`) alors que
  l'univers tradé est de 59 noms ; pas de régimes latents/HMM ni de SPA/Reality Check.
- Les portes à exposition nulle ne facturent pas le turnover de sortie/ré-entrée : leur Sharpe est
  surestimé ; les 60 essais exploratoires ne sont pas intégrés au DSR de la vague C.
