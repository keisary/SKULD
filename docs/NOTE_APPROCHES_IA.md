# Réponse — les approches IA au regard du recadrage « chemin à T+H »

## 1. Verdict sur les familles d'algorithmes déjà choisies

Elles sont **standard et adaptées** au problème (tabulaire, cross-sectionnel, daily) — le problème
n'est pas la famille de modèles, c'est **les cibles** et **l'architecture** :

| Brique | Ce qu'on a | Standard industrie | Recherche / émergent | Verdict |
|---|---|---|---|---|
| Modèle tabulaire | LightGBM (Huber, quantile, multiclasse, binaire), 42 features + 20 CS | GBDT (LightGBM/XGBoost) sur features cross-sectionnelles, cibles en rang ; régression linéaire/Fama-MacBeth en robustesse | TabNet, NODE, ensembles multi-niveaux ; pour les séries : TCN, PatchTST, TimesNet | ✅ correct (GBDT = état de l'art du tabulaire) |
| Distribution | quantiles LightGBM 5 niveaux, pinball, CRPS exact, PIT-map rolling, conformal | GARCH(1,1)/GJR, HAR-RV, filtered historical simulation, EVT pour les queues | NGBoost, QRF, CQR / ACI (conformal adaptatif), distributional RL | ✅ familles correctes ; module vol à passer à **HAR-RV + GJR/EGARCH** |
| Enveloppe / chemin | quantiles M et |m| séparés, conformal (h, classe), projection K-line | (peu de littérature directe) ; quantiles paramétriques du max brownien (formule de réflexion), copules pour la dépendance M/|m| | ⚠️ partiel : la **dépendance conjointe** et l'**ordre de touche** manquent |
| Course de barrières + temps | triple-barrière 3 classes (BULL/BEAR/HOLD), utilisé comme classification sans calibration par paire | barrier options pricing (Brownien avec dérive), triple-barrière (López de Prado) | **analyse de survie / hazard** (Cox, discrete-time hazard, deep survival), first-passage time, modèles de durée | ❌ **absent — c'est le target manquant** |
| Sélection relative | GBDT sur cibles CS (mu_z_cs, p_dir_cs) + facteurs (ret_5/20/60) | facteurs cross-sectionnels (momentum, reversal, carry), IC en rang, Fama-MacBeth | neural rankers, learning-to-rank | ✅ et c'est le **seul signal mesuré réel** (IC 0.036–0.052, t 4.4–5.7) |
| Décision / portefeuille | top/bottom 15 % inv-vol, projection min-norme β+classes, coûts, EMA | optimisation sous contraintes (β, classes, turnover), sizing Kelly fractionnaire, vol-targeting | RL pour l'exécution/sizing (rarement robuste), optimization différentiable | ✅ (projeté β+classes = SR 1.68, α t 4.6) |
| Régime / contexte | features de vol dans les modèles, pas de modèle de régime | HMM / Markov-switching, GARCH-MIDAS, change-points | détection de ruptures en ligne, régime-conditioned ensembles | ❌ absent (gate de régime à ajouter) |
| Validation | folds purgés, embargo, walk-forward, DSR/permutation, benchmark EW | purged walk-forward, coûts réalistes, SPA/Reality Check | — | ✅ (manque SPA et slippage) |

**Ce qui serait une erreur** : remplacer cette pile par un modèle unique « magique » (transformer de
séquence, modèle de fondation type Chronos/TimesFM, RL). En tabulaire cross-sectionnel daily, le GBDT
domine ; les modèles de séquence et de fondation n'ont pas d'avantage mesuré ici (et le 1h n'est même
pas entraîné). L'erreur inverse — garder les 3 têtes telles quelles — a déjà été démontrée : deux
cibles sur trois ne répondent pas à la question du trader.

## 2. L'architecture spécialisée (schéma)

::preview{file="D:/SKULD/docs/architecture_v3.html"}

Lecture : chaque bloc produit **une quantité** dont le bloc suivant dépend, et rien n'est dupliqué.

- **A (échelle)** → σ_{T+H} : normalise B (rendement en z), fixe les barrières de D (coût-aware),
  sert au sizing de F. C'est la brique qui « tient » déjà (≈ GARCH).
- **B (distribution)** → q(r_h) calibrés par PIT-map : donne l'amplitude, les queues → E[net] de F.
- **C (enveloppe)** → M_h, |m_h| + copule + conformal : donne le stop et le take-profit → barrières de D
  et contrainte de cohérence de l'enveloppe.
- **D (course de barrières & temps — neuro/nouveau)** → P(haute avant basse) et temps de touche :
  c'est **le** pari du trader ; se calcule à partir de (μ, σ) de A+B ou s'apprend par classifieur /
  modèle de survie sur les barrières ±k·σ.
- **E (sélection relative)** → score par actif/date (le seul alpha mesuré).
- **F (décision)** → E[net edge] = Σ p·gain − coûts, sizing edge/variance, projection β+classes,
  turnover, gate de régime → positions ; c'est ce que valide le harnais.

**La synergie** : A+B sans E/F = de la description ; E sans A/B = un signal sans risque ni taille ;
F sans D = pas de stop/target probabiliste. Le tout = une **distribution du chemin** commune
(rendement + enveloppe + course de barrières), dont le portefeuille est une fonction.

## 3. Ce que je propose de construire (ordre)

1. **Module D** — labels de course de barrières (haute vs basse, barrières à ±k·σ_{T+H} avec k
   calibré sur le coût), classifieur LightGBM + modèle de survie discret pour le temps de touche ;
   éval : Brier/log-loss calibré, courbe coverage, puis P&L d'une règle « entrer si P > seuil,
   stop/target = barrières ».
2. **Module A** — passer la volatilité de GARCH(1,1) à HAR-RV + GJR : c'est la seule brique dont
   tout dépend (barrières, distribution, sizing) et on a mesuré qu'elle est le plafond actuel.
3. **Pipeline `skuld_v3`** — brancher A→B→C→D→E→F avec un seul point d'entrée, sortie par
   (actif, date) : σ, quantiles, enveloppe, P(barrière), score, poids ; CS heads en seed 0 et 1.
4. Ensuite seulement : données externes (carry/taux) pour E, 1h pour le timing, gate de régime.

On reste sur la règle : un worktree par module, commits atomiques, harnais propre comme juge.
