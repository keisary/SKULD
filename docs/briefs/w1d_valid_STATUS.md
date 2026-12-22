# W1d — validation finale de P1_rank (wt/w1d-valid) — STATUS

## Fait (terminé)
- `scripts/exp_rank_validate.py` : réentraînement seed 0 par sous-processus
  (`exp_rank_cs.py --seed 0 --out-preds out/preds_rank_s0 --skip-portfolio`, 79 s) si prédictions
  absentes ; réplication Harness ; null permutation 100 tirages ; sensibilité q ∈ {0.10, 0.20} et
  hl ∈ {3, 10} via `exp_rank_consol.eval_variant` (N=203).
- Réplication : Sharpe 2.287682 vs 2.288 publié (écart 1.8e-5 = arrondi ; 0 vs chemin Harness).
- Null permutation h5 (score EMA_5 mélangé par date sur 572 dates × 59 noms = 33 046 lignes,
  graines 1000+i, poids `proj_beta_cls` q=0.15 reconstruits, coûts ×1 ; méthode
  `robustness_portfolio_v2.py`, pas `evalp.permutation_null` qui reste en `invvol`) :
  moyenne −1.061, sd 0.299, p95 −0.572, min −1.955, **max −0.279** vs obs 2.288 ; 0/100 ≥ obs ;
  obs au-dessus du null max de +2.566.
- Sensibilité h5 (comptée, DSR@203 1.000, folds 5/5 partout, critère passe 4/4) :
  q=0.10 **2.515** (+0.228) · q=0.20 **1.997** (−0.291) · hl=3 **2.286** (−0.002) ·
  hl=10 **2.380** (+0.093). → **3/4 variantes > 2** ; q=0.20 seule sous 2 mais α t 5.51,
  couvert 2.049.
- `reports/exp_rank_validate.json`, `docs/EXP_RANK_VALIDATE.md` (46 lignes), `docs/TRIALS.md`
  N 199→203.

## En cours
- Rien.

## Reprise
```
cd D:/SKULD_wt/w1d-valid
D:/SKULD/.venv/Scripts/python.exe scripts/exp_rank_validate.py --root D:/SKULD --skip-train
```
(prédictions dans `out/preds_rank_s0/1d` — gitignoré ; run complet 187 s, `--skip-train` ≈ 108 s)
