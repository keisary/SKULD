# STATUS — chantier wt/exp-spa (multiplicité White RC / Hansen SPA + slippage)

Branche : `wt/exp-spa` (depuis phase2). Worktree : `D:/SKULD_wt/exp-spa`.
Python : `D:/SKULD/.venv/Scripts/python.exe` uniquement.

## Fait
- Lecture evalp.py, metrics.py, exp_portfolio_v2.py, test_evalp.py, docs/EXP_PORTFOLIO_V2.md,
  docs/TRIALS.md (N compté = 187).
- Module `src/skuld/multiple_testing.py` (`reality_check`, `spa_test` : p_consistent, p_upper,
  p_lower) + 5 tests `tests/test_multiple_testing.py` — pytest OK (suite complète 194 tests).

## Suite
- Slippage optionnel `slippage_bps` dans evalp (`_pnl_from_weights`, `run_weight_portfolio`,
  `run_cs_portfolio`, `ew_benchmark`) + test de non-régression.
- `scripts/exp_spa.py` -> `reports/exp_spa.json` -> `docs/EXP_SPA.md` (≤70 lignes, FR).
- Commits atomiques par étape.

## Commande de reprise
```
cd /d/SKULD_wt/exp-spa && git log --oneline -5 && git status
D:/SKULD/.venv/Scripts/python.exe -m pytest tests -q -p no:warnings
D:/SKULD/.venv/Scripts/python.exe scripts/exp_spa.py --root D:/SKULD
```
