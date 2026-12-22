# Brief — W5a (relance) : construction de portefeuille (hystérésis, vol-targeting, score/σ)

Worktree : `D:/SKULD_wt/w5-portfolio`, branche `wt/w5-portfolio` (depuis phase2 `20cd525`).
Objectif : améliorer le Sharpe NET de P1 (score CS inchangé, 1.676 h5) par la construction de
portefeuille : (V1) hystérésis de turnover, (V2) vol-targeting sur vol réalisée, (V3) pondération
score/σ_combo. 3 essais pré-enregistrés → N 192→195.

## État

| étape | état | détail |
|---|---|---|
| 1. lecture code (`exp_cs_seed1.py`, `exp_portfolio_v2.py`, `evalp.py`, `skuld_v3.py`, refs JSON/doc) | FAIT | P1 h5 : SR 1.6762 / t 4.7265 / α t 4.6365 / couvert 1.6917 / turn 0.505 ; h20 : SR 1.3735 / couvert 1.7710 / turn 0.927 |
| 2. `scripts/exp_portfolio_w5.py` (V1 hystérésis q_hold=0.20 ; V2 vol-target 2 % ann, fenêtre 60, cap 1.5 ; V3 score/σ_combo) | EN COURS | paramètres fixés a priori, harnais identique P1 (59 noms, folds/costs ×1) |
| 3. `reports/exp_portfolio_w5.json` | À FAIRE | |
| 4. `docs/EXP_PORTFOLIO_W5.md` (≤70 lignes) | À FAIRE | |
| 5. `docs/TRIALS.md` (N 192→195) + commits atomiques | À FAIRE | |

## Paramètres pré-enregistrés

- V1 : bande de maintien q_hold = 0.20 (entrée top/bottom 15 %, sortie hors top/bottom 20 %),
  poids inv-vol par jambe puis projection {1, β, classes} inchangée.
- V2 : échelle = min(1.5, cible 2.0 % ann. / vol réalisée nette de P1 sur les 60 dernières
  périodes, passé seulement, < 60 obs → 1.0) ; appliquée aux poids P1 (coûts sur le turnover mis à l'échelle).
- V3 : raw = ½(rang(cs5/σ_combo5) + rang(cs20/σ_combo20)) par date, EMA_5 par code,
  puis sélection q = 0.15 identique.
- Comptés à h5 uniquement (3 essais) ; h20 rapporté non recompté (convention vague C / cs_seed1).

## Commande

```bash
D:/SKULD/.venv/Scripts/python.exe scripts/exp_portfolio_w5.py --root D:/SKULD
D:/SKULD/.venv/Scripts/python.exe -m pytest tests -q -p no:warnings
```
