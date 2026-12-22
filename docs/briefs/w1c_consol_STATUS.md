# W1c — consolidation de P1_rank (wt/w1c-consol) — STATUS

## Fait
- Lecture de `scripts/exp_rank_cs.py`, `scripts/exp_cs_seed1.py`, `scripts/exp_portfolio_w5.py`,
  `src/skuld/multiple_testing.py`, `scripts/exp_spa.py`, `docs/EXP_RANK_CS.md`, `docs/EXP_PORTFOLIO_W5.md`.
- `scripts/exp_rank_consol.py` écrit : (a) réentraînement seed 0/1 par sous-processus
  (`exp_rank_cs.py --skip-portfolio --out out/rank_train_sS.json`, le JSON imbriqué va dans `out/`),
  (b) P1_rank s0 (réplication 2.288) / s1 / ensemble {0,1} / V1 hystérésis q_hold=0.20 sur rang s0,
  (c) stress coûts ×2/×3 sur P1_rank s0 (h5, h20), (d) RC/SPA B=2000 bloc 13 seed 0 vs EW et vs zéro.

## En cours
- Lancement du run complet (`--root D:/SKULD`).

## Reprise
```
cd D:/SKULD_wt/w1c-consol
D:/SKULD/.venv/Scripts/python.exe scripts/exp_rank_consol.py --root D:/SKULD --skip-train
```
(les prédictions réentraînées sont dans `out/preds_rank_s0/1d` et `out/preds_rank_s1/1d`, gitignoré)
