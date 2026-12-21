# Vague C — portefeuilles cross-sectionnels neutralisés bêta + classes (wt/exp-portfolio)

État : branche `wt/exp-portfolio` mergée dans `phase2` (3725e6e). Code : `src/skuld/evalp.py`
(`project_weights`, `run_weight_portfolio`), `scripts/exp_portfolio_v2.py`,
`scripts/robustness_portfolio_v2.py`, `tests/test_portfolio_v2.py` (5 tests).
Rapports : `reports/exp_portfolio_v2.json`, `reports/robustness_portfolio_v2.json`.

## 1. Hypothèse

Après l'audit (phase 2, vague A/B) : le protocole cross-sectionnel de phase 1 (score = rangs de `mu_z`
h5+h20, top/bottom 15 %, inv-vol, dollar-neutre) était un **pari de bêta** (bêta 1.146, alpha t 0.78,
Sharpe couvert 0.25) et la variante V1 (division par bêta) échouait (Sharpe −0.33). Mais le signal
cross-sectionnel existe (IC 0.036–0.052, t 4.4–5.7). Question : le signal survit-il à une
neutralisation **propre** du bêta et des classes ?

## 2. Construction

- Univers : table spread pré-2016 (`data/spreads_pre2016.csv`), `spread_bps_med ≤ 15`, **toutes classes**
  (59 noms : fx_cross 35, index 13, fx 7, commodity 3, metal 1). Aucune classe choisie après coup.
- Score : rang percentile par date − 0.5, EMA 5 j par instrument :
  `v0` = ½(rang mu_z h5 + rang mu_z h20) (phase 1) ; `cs` = ½(rang mu_z_cs h5 + rang mu_z_cs h20)
  (têtes CS h5/h20 5 folds de la vague B) ; `dir_cs` (p_dir_cs), `rev20` (−ret_20), `mom60` (ret_60).
- Poids par date de rebalance (grille jours ouvrés, h=5) : `w0` = top/bottom 15 % inv-vol (comme V0),
  puis **projection de norme minimale** hors de l'espace des contraintes :
  `w = w0 − X·lstsq(X, w0)`, avec `X = [1, β]` (mode `proj_beta`) ou `X = [1, β, dummies de classe]`
  (mode `proj_beta_cls`) → Σw = 0, Σw·β = 0, Σ_{i∈c} w_i = 0 par classe ; exposition brute 1.
  β = OLS 250 j des rendements quotidiens de l'instrument sur le marché EW du panneau (≥ 60 obs, plancher 0.10).
- Harnais propre (evalp) : rendements de période disjoints, coûts demi-spread par mouvement (table
  pré-2016), HAC lag 4, benchmark EW passif, alpha/bêta HAC, Sharpe couvert roulant, DSR à N compté.
- **8 variantes pré-enregistrées (P1–P8), N = 175 + 8 = 183** ; critère de passage (identique à l'audit) :
  **alpha t_hac > 2 ET Sharpe couvert roulant > 0.5**. P0 = réplication V0 (non comptée).

## 3. Résultats (seed 0, 571 périodes, coûts ×1)

| var | score | poids | Sharpe | t_hac | bêta (t) | alpha t | Sh. couvert | DSR@183 | turn | IC | verdict |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| P0 | v0 | plain (V0) | +0.806 | +2.96 | +0.96 (8.1) | +0.74 | 0.096 | – | 0.49 | 0.056 | réplication |
| **P1** | cs | proj_beta_cls | **+1.676** | +4.73 | −0.005 (−0.18) | **+4.64** | **+1.692** | **0.999** | 0.50 | 0.062 | **PASSE** |
| P2 | cs | proj_beta | +1.181 | +3.76 | +0.006 (0.10) | +3.77 | +1.234 | 0.892 | 0.48 | 0.062 | passe |
| **P3** | v0 | proj_beta_cls | **+1.665** | +5.15 | −0.038 (−1.64) | **+5.37** | **+1.740** | **0.999** | 0.51 | 0.056 | **PASSE** |
| P4 | v0 | proj_beta | +0.779 | +2.68 | −0.06 (−1.04) | +3.08 | +0.902 | 0.457 | 0.48 | 0.056 | passe |
| P5 | cs | rank_beta_cls | +1.295 | +3.99 | +0.018 (0.59) | +3.95 | +1.233 | 0.960 | 0.31 | 0.062 | passe |
| P6 | rev20 | proj_beta_cls | −0.773 | −2.76 | +0.02 | −2.85 | −0.864 | 0.000 | 0.76 | 0.005 | non |
| P7 | mom60 | proj_beta_cls | −0.049 | −0.16 | +0.01 | −0.19 | +0.089 | 0.002 | 0.53 | 0.000 | non |
| P8 | dir_cs | proj_beta_cls | +0.860 | +2.73 | −0.03 | +2.85 | +0.769 | 0.562 | 0.52 | 0.070 | passe |

- **Le levier = la neutralité de classe** : `proj_beta` seul laisse P4 à 0.78 (alpha t 3.1) ; ajouter les
  dummies de classe fait passer P3 à 1.67 (alpha t 5.4). P1/P3 : bêta ≈ 0, maxDD −2.5/−2.8 %, vol 1.7–1.9 %,
  rendement annualisé +2.9/+3.3 %.
- Années : P1 positive **11/11** (+0.4 % à +6.9 %) ; P3 positive 10/11 (2016 −1.0 %) ; folds P1
  0.62 / 0.27 / 2.46 / 2.20 / 2.42 ; P3 0.66 / 1.76 / 1.44 / 1.61 / 2.67.
- Attribution par classe (part du P&L) : P1 fx_cross 78 %, index 20 %, fx 2 % ; P3 fx_cross 71 %,
  index 22 %, commodity 5 %, fx 3 %. Le métal (classe à 1 nom) est mécaniquement neutralisé (poids 0).
- Concentration : |w| max par date médiane 0.12, p99 0.38, max 0.42.

## 4. Robustesse (`reports/robustness_portfolio_v2.json`)

| check | P1 | P3 |
|---|---|---|
| null permutation (100 tirages, score mélangé par date) | moyenne −1.09, p95 −0.56, max **−0.45** vs obs 1.68 | moyenne −1.06, p95 −0.59, max **−0.42** vs obs 1.67 |
| coûts ×2 | SR 1.401 (t 3.95, alpha t 3.88, DSR 0.980) | 1.357 (t 4.20, alpha t 4.43) |
| coûts ×3 | SR 1.125 (t 3.17, alpha t 3.13, DSR 0.862) | 1.050 (t 3.25, alpha t 3.49) |
| q ∈ {0.10, 0.20} | 1.761 / 1.558 | 1.324 / 1.712 |
| halflife ∈ {2, 10} | 1.612 / 1.921 | 1.391 / 1.740 |
| h ∈ {10, 20} | 1.669 / 1.374 (alpha t 5.0 / 5.9) | 1.506 / 1.386 (alpha t 5.2 / 5.8) |
| lookback β ∈ {120, 500} | 1.690 / 1.655 | 1.723 / 1.682 |
| clip β ∈ {0.05, 0.25} | 1.676 / 1.665 | 1.665 / 1.607 |
| seed 1 (v0) | – | SR 1.813 (t 6.17, alpha t 6.02) |
| ensemble seeds 0+1 (v0) | – | **SR 1.978** (t 6.34, alpha t 6.30, couvert 1.968, DSR 1.000) |

## 5. Limites

- Le score CS (`cs`) n'existe qu'en seed 0 (preds_v2) ; le v0 a été validé sur 2 seeds + ensemble.
- P1 et P3 reposent sur des scores très corrélés (mêmes features, mêmes folds) — ce n'est pas
  deux découvertes indépendantes.
- fx_cross porte ~70–78 % du P&L : le résultat est concentré sur une classe (35 noms).
- Pas de SPA/Reality Check ; DSR@183 iid 0.999 (0.98 à coûts ×2) ; variance empirique non recalculée
  pour cette famille (SR_SD_EMP = 0.0454 repris de la famille h=5 précédente).
- Pas de slippage/impact ; le coût ×3 reste profitable (SR 1.05–1.13).
- La projection peut donner des poids hors du top/bottom 15 % (ajustement minimal) et le
  `proj_beta_cls` transforme le portefeuille en long/short intra-classe.

## 6. Verdict

**Premier résultat qui satisfait le critère pré-enregistré sur le harnais propre** : le signal
cross-sectionnel, neutralisé bêta **et** classes par projection de norme minimale, donne un alpha
net de bêta (α t 4.6–5.4), un Sharpe couvert de 1.69–1.74, un DSR@183 de 0.999, hors du null de
permutation (max −0.42), robuste aux coûts ×3 et à toutes les variations de paramètres testées.
P3 ensemble seeds 0+1 : Sharpe 1.98.

Commandes :
`python scripts/exp_portfolio_v2.py --root D:/SKULD`
`python scripts/robustness_portfolio_v2.py --root D:/SKULD --perms 100 --seed1`
`pytest tests -q` (178 tests).
