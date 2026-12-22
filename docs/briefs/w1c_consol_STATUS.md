# W1c — consolidation de P1_rank (wt/w1c-consol) — STATUS

## Fait (terminé)
- `scripts/exp_rank_consol.py` : réentraînement seed 0/1 par sous-processus `exp_rank_cs.py
  --skip-portfolio --out out/rank_train_sS.json` → `out/preds_rank_s0`, `out/preds_rank_s1`
  (79 s / 94 s) ; évaluation Harness (h5, h20) ; stress coûts ×2/×3 ; RC/SPA B=2000 bloc 13 seed 0.
- Réplication seed 0 : Sharpe 2.287682 (publié 2.288 ; écart 1.8e-5 = arrondi, 0 vs `Harness.run`).
- Résultats h5 : seed 1 **2.038** (t 6.03, α t 5.60, couvert 2.026, DSR@199 1.000, folds 5/5) ;
  ensemble {0,1} **2.220** (α t 5.78, couvert 2.261) ; V1 hystérésis sur score rank **2.261**
  (−0.027 vs s0, turnover 0.25). h20 : 1.746 / 1.598 / 1.694 (vs 1.658).
- Coûts ×2/×3 (s0, h5) : 2.078 / 1.868 ; h20 : 1.589 / 1.521 ; folds 5/5 partout.
- SPA/RC vs zéro : RC stat +0.0166 p 0.0005 ; SPA 7.700 p 0.0005. vs EW passif : non rejetés
  (EW long-only Sharpe 0.929, excès moyen −0.0139 %/période, t naïf −0.51) — attendu, benchmark
  non pertinent pour un portefeuille somme-nulle.
- `reports/exp_rank_consol.json`, `docs/EXP_RANK_CONSOL.md` (60 lignes), `docs/TRIALS.md` N 196→199.
- `pytest tests -q -p no:warnings` : 197 passed.
- Commits : cd1590c (script), fca549f (bench stats EW), 45c289c (JSON + docs + TRIALS).

## En cours
- Rien.

## Reprise
```
cd D:/SKULD_wt/w1c-consol
D:/SKULD/.venv/Scripts/python.exe scripts/exp_rank_consol.py --root D:/SKULD --skip-train
```
(prédictions réentraînées dans `out/preds_rank_s0/1d`, `out/preds_rank_s1/1d` — gitignoré)
