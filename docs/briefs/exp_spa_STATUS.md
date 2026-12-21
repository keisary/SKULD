# STATUS — chantier wt/exp-spa (multiplicité White RC / Hansen SPA + slippage)

Branche : `wt/exp-spa` (depuis phase2). Worktree : `D:/SKULD_wt/exp-spa`.
Python : `D:/SKULD/.venv/Scripts/python.exe` uniquement.

## Fait (terminé)
- Module `src/skuld/multiple_testing.py` (`reality_check`, `spa_test` : p_consistent, p_upper,
  p_lower ; bootstrap stationnaire) + 5 tests `tests/test_multiple_testing.py`.
- Slippage optionnel `slippage_bps` (défaut 0) dans `src/skuld/evalp.py` : `_pnl_from_weights`,
  `run_weight_portfolio`, `run_cs_portfolio`, `ew_benchmark` ; test de non-régression dans
  `tests/test_evalp.py`.
- `scripts/exp_spa.py` -> `reports/exp_spa.json` -> `docs/EXP_SPA.md` (70 lignes, FR).
  Résultats clés (571 périodes, 8 variantes, B=2000, bloc 13, N reste 187) :
  - vs 0 : RC p=0.0010, SPA p_consistent=0.0005 (meilleure : P1, t 5.64) -> survit.
  - vs EW brut : RC p=0.928, SPA p=1.000 (excès moyen négatif vs EW long-only) -> non ;
    dominance de P1/P3 en Sharpe/alpha seulement.
  - slippage 2 bps/côté : P1 Sharpe 1.411 t_hac 3.98 DSR 0.982 ann +2.75 % ; P3 1.364 / 4.22 /
    0.973 / +2.37 % -> survit.
- Suite complète : 195 tests OK.

## Suite
- Rien : chantier clos. Commit final script + rapport + doc + STATUS.

## Commande de reprise
```
cd /d/SKULD_wt/exp-spa && git log --oneline -5 && git status
D:/SKULD/.venv/Scripts/python.exe -m pytest tests -q -p no:warnings
D:/SKULD/.venv/Scripts/python.exe scripts/exp_spa.py --root D:/SKULD
```
