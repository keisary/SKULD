# STATUS — chantier wt/exp-spa (multiplicité White RC / Hansen SPA + slippage)

Branche : `wt/exp-spa` (depuis phase2). Worktree : `D:/SKULD_wt/exp-spa`.
Python : `D:/SKULD/.venv/Scripts/python.exe` uniquement.

## Fait
- Module `src/skuld/multiple_testing.py` (`reality_check`, `spa_test` : p_consistent, p_upper,
  p_lower) + 5 tests `tests/test_multiple_testing.py`.
- Slippage optionnel `slippage_bps` (défaut 0) dans `src/skuld/evalp.py` : `_pnl_from_weights`,
  `run_weight_portfolio`, `run_cs_portfolio`, `ew_benchmark` ; coût =
  turnover*(0.5*spread_bps + slippage_bps)*1e-4*cost_mult ; test de non-régression dans
  `tests/test_evalp.py`. Suite complète 195 tests OK.

## Suite
- `scripts/exp_spa.py` -> `reports/exp_spa.json` -> `docs/EXP_SPA.md` (≤70 lignes, FR).
- Commit final script + rapport + doc.

## Commande de reprise
```
cd /d/SKULD_wt/exp-spa && git log --oneline -5 && git status
D:/SKULD/.venv/Scripts/python.exe -m pytest tests -q -p no:warnings
D:/SKULD/.venv/Scripts/python.exe scripts/exp_spa.py --root D:/SKULD
```
