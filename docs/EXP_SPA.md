# Robustesse vague C — multiplicité (White RC / Hansen SPA) + slippage (wt/exp-spa)

État : branche `wt/exp-spa` (depuis phase2). Code : `src/skuld/multiple_testing.py`,
`scripts/exp_spa.py`, paramètre `slippage_bps` dans `src/skuld/evalp.py`.
Rapport : `reports/exp_spa.json`. Tests : `tests/test_multiple_testing.py` (5) +
`tests/test_evalp.py::test_slippage_bps_cost_formula_and_zero_default` (suite : 195 tests).

**Aucun nouvel essai de sélection : N reste 187** (`docs/TRIALS.md`). Test de robustesse des 8
variantes pré-enregistrées P1–P8 de `docs/EXP_PORTFOLIO_V2.md`, pas une nouvelle sélection.

## 1. Méthode

- Séries P&L par période (571 périodes, h=5, 59 noms, grille et coûts identiques à
  `exp_portfolio_v2.py`, fonctions importées) reconstruites pour P1–P8.
- `reality_check` (White 2000) et `spa_test` (Hansen 2005) sur la matrice T×8 : d_k = P&L_k −
  benchmark, H0 : max_k E[d_k] ≤ 0. Bootstrap stationnaire (blocs circulaires, longueurs
  géométriques, bloc moyen 13 périodes), B=2000, seed 0, mêmes indices pour les 8 variantes.
- SPA : studentisation par l'écart-type ddof=1 de d_k (pas de variance longue HAC) ; p_consistent
  (recentrage avec seuil −σ√(2 log log T)), p_upper (recentrage à zéro pour tous, conservateur),
  p_lower (seules les moyennes positives recentrées). p Monte-Carlo = (1+#{V*≥V})/(B+1),
  plancher 0.0005.

## 2. Multiplicité (571 périodes × 8 variantes)

| benchmark | test | stat | p | meilleure variante |
|---|---|---:|---:|---|
| EW passif | Reality Check | −0.0036 | 0.928 | P2 (excès −1.50 bp/période) |
| EW passif | SPA (p_consistent / upper / lower) | 0.000 | 1.000 / 1.000 / 1.000 | P2 (t étudiant −0.48) |
| zéro | Reality Check | +0.0163 | **0.0010** | P2 |
| zéro | SPA (p_consistent / upper / lower) | +5.642 | **0.0005** / 0.0005 / 0.0005 | P1 (t 5.64) |

- **vs 0 : le résultat survit à la multiplicité** — la meilleure des 8 a un t naïf de 5.64 (P1)
  et SPA p_consistent = 0.0005 (borne Monte-Carlo), RC p = 0.001.
- **vs EW en P&L moyen brut : non** — toutes les variantes ont un excès moyen négatif face à l'EW
  long-only (P2 : −1.50 bp/période, t −0.48) ; RC p 0.928, SPA p 1.000. L'EW est long-only et
  capte la dérive du marché (+4.18 %/an brut, Sharpe 0.93), alors que P1/P3 sont dollar-neutres
  (+3.28/+2.90 %/an, Sharpe 1.68/1.66). La supériorité de P1/P3 est **risquée-ajustée** (Sharpe,
  alpha t 4.64/5.37 vs EW dans `EXP_PORTFOLIO_V2.md`), pas en rendement moyen brut.

## 3. Slippage (P1, P3 ; coût = turnover × (0.5×spread + slippage) × 1e-4 × cost_mult)

| var | slippage bps/côté | Sharpe | t_hac | DSR@187 | ann. | maxDD | coût/période |
|---|---:|---:|---:|---:|---:|---:|---:|
| P1 | 0.0 | +1.676 | +4.73 | 0.999 | +3.28 % | −2.48 % | 1.05 bp |
| P1 | 0.5 | +1.610 | +4.54 | 0.997 | +3.15 % | −2.71 % | 1.31 bp |
| P1 | 1.0 | +1.544 | +4.35 | 0.995 | +3.01 % | −2.95 % | 1.56 bp |
| P1 | 2.0 | +1.411 | +3.98 | 0.982 | +2.75 % | −3.69 % | 2.06 bp |
| P3 | 0.0 | +1.665 | +5.15 | 0.999 | +2.90 % | −2.81 % | 1.05 bp |
| P3 | 0.5 | +1.590 | +4.92 | 0.997 | +2.77 % | −2.89 % | 1.30 bp |
| P3 | 1.0 | +1.515 | +4.69 | 0.993 | +2.63 % | −2.96 % | 1.56 bp |
| P3 | 2.0 | +1.364 | +4.22 | 0.973 | +2.37 % | −3.12 % | 2.07 bp |

- Référence EW aux mêmes coûts : Sharpe 0.929 → 0.926, ann. +4.18 % → +4.17 % (turnover 0.011 ;
  le slippage ne la touche quasiment pas). DSR empirique (sr_sd 0.0454) : P1 0.997 → 0.968,
  P3 0.997 → 0.955.
- À 2 bps/côté, P1/P3 gardent Sharpe 1.41/1.36, t_hac 3.98/4.22, DSR@187 0.982/0.973 et un
  rendement annuel +2.75/+2.37 % ; turnover 0.50/0.51 par période de 5 j.

## 4. Limites et verdict

- Le test vs EW porte sur la différence de P&L moyen par période ; pour des portefeuilles sans
  bêta, la comparaison risquée-ajustée (Sharpe ou alpha de régression) reste la mesure pertinente.
- SPA utilise l'écart-type ddof=1 (pas de variance longue HAC) ; B=2000 fixe la résolution des
  p-values à 5e-4. L'impact de marché / la taille des ordres ne sont pas modélisés.
- **Verdict** : (1) face à zéro, le max des 8 variantes survit à RC/SPA (p ≤ 0.001) et le DSR@187
  reste ≥ 0.97 avec slippage ; face à l'EW brut, non (P&L moyen inférieur dû à la dérive long-only
  de l'EW), mais P1/P3 dominent en Sharpe/alpha. (2) le rendement survit à 2 bps/côté de slippage
  (Sharpe 1.36–1.41, t_hac ≥ 3.98, DSR ≥ 0.97).

Commandes : `python scripts/exp_spa.py --root D:/SKULD` · `pytest tests -q -p no:warnings`.
