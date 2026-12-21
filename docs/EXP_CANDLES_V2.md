# Expérience bougies v2 — baseline ATR-14 et conformal des queues (wt/exp-candles)

État : branche `wt/exp-candles` (depuis phase2). Code : `src/skuld/eval_candles.py` (+30 tests),
branchement dans `scripts/eval_heads.py::_candle_block` (`reports/exp_candles_eval.json`),
expérience `scripts/exp_candles_v2.py` (`reports/exp_candles_v2.json`). Prédictions phase 1,
seed 0, 5 folds, lignes valides (h1 230 470 / h5 230 098 / h20 228 703 ; ~93 lignes sans ATR écartées).

## 1. Évaluation jointe (rappel mesuré sur les prédictions phase 1)

- Couverture jointe 95/95 : **0.8827 / 0.8825 / 0.8752** (h1/5/20) contre 0.9025 nominal et
  0.8856 / 0.8853 / 0.8783 (produit des marges); joint 90/90 : **0.7815 / 0.7937 / 0.7927**
  contre 0.81 (base inconditionnelle rv20 : 0.8257 / 0.8124 / 0.8126).
- Corrélation des PIT (M, |m|) = −0.66 : les deux têtes indépendantes ignorent la dépendance.
- Cohérence K-line : `qz95·scale > qM95` dans 0.66 / 2.18 / 0.96 % ; `qz05·scale < −qm95` dans
  0.56 / 0.40 / 0.42 % ; r_h hors enveloppe 5.45 / 5.62 / 5.49 % contre 4.38 / 4.77 / 4.76 % base.
- ES bivarié tête 0.006653 / 0.015338 / 0.032048 vs base 0.006917 / 0.015658 / 0.032463
  (+3.8 / +2.0 / +1.3 %); CRPS(R) tête 0.004835 / 0.011226 / 0.023926 vs base 0.005450 / 0.012131 / 0.025250.

## 2. A1 — baseline inconditionnelle à échelle ATR-14 (`scale = atr_14_pct·√h`, quantiles train-only par fold purgé)

| h | pinball M tête | base rv20 | **ATR-14** | pinball A tête | base rv20 | **ATR-14** |
|---|---|---|---|---|---|---|
| 1 | 0.001777 | 0.001851 | 0.001796 | 0.001909 | 0.001974 | 0.001918 |
| 5 | 0.004102 | 0.004200 | **0.004095** | 0.004381 | 0.004445 | **0.004320** |
| 20 | 0.008730 | 0.008866 | **0.008619** | 0.008955 | 0.009013 | **0.008766** |

→ Confirmé : une baseline **sans ML** normalisée par ATR-14 bat la tête LightGBM à h=5 (M de 0.17 %,
A de 1.4 %) et h=20 (M de 1.3 %, A de 2.1 %) ; à h=1 la tête reste devant (de 1.1 % / 0.5 %).
L'edge ML sur les excursions au-delà de la normalisation par la volatilité n'existe pas à h≥5.

## 3. A2 — conformal multiplicatif par (h, classe), roll-forward sur l'année Y−1 + projection de cohérence

Score `(y − q95)/scale_atr` (α=0.05 par borne, haute et basse, M et A), facteur estimé par
(h, classe, année) sur les prédictions OOS de Y−1 (repli pooled si <100 lignes ; 2016 sans année
précédente → inchangé), puis `qM95 ← max(qM95, qz95·scale)`, `qA95 ← max(qA95, −qz05·scale)`.

| h | joint 95/95 avant → après | joint 90/90 avant → après | ES avant → après | CRPS(R) avant → après | pinball M/A après |
|---|---|---|---|---|---|
| 1 | 0.8827 → **0.8982** | 0.7815 → **0.8181** | 0.006653 → 0.006626 | 0.004835 → 0.004879 (+0.9 %) | 0.001775 / 0.001903 |
| 5 | 0.8825 → **0.8988** | 0.7937 → **0.8196** | 0.015338 → 0.015261 | 0.011226 → 0.011363 (+1.2 %) | 0.004092 / 0.004370 |
| 20 | 0.8752 → **0.8909** | 0.7927 → **0.8082** | 0.032048 → 0.032042 | 0.023926 → 0.024382 (+1.9 %) | 0.008752 / 0.009011 |

(lignes avec année de calibration : joint 95/95 0.8824→0.8991 / 0.8835→0.9011 / 0.8751→0.8920.)
→ La couverture jointe revient à ~0.90 / ~0.81 pour **+1 à +2 % de CRPS(R)**, pinball inchangé
(−0.1 % à +0.3 %), ES inchangé à −0.5 %. Coût quasi nul, cohérence K-line par construction.

## 4. Limites et prochaine étape

- 2016 n'a pas d'année de calibration (non traité) ; facteurs pooled si classe trop petite.
- Le conformal corrige la couverture, pas le classement (pinball/ES inchangés).
- Non fait : ré-entraîner les têtes avec `scale = atr_14_pct·√h` (A1 suggère que la tête y
  perdrait encore) ; tête jointe (R, position) ou copule (A3/A4 du rapport) restent la vraie
  piste d'amélioration du pinball.
- **Recommandation** : adopter la baseline ATR-14 comme référence officielle des bougies et
  intégrer le conformal (h, classe) + projection de cohérence dans `eval_heads.py`.

Commandes :
`D:/SKULD/.venv/Scripts/python.exe scripts/exp_candles_v2.py --horizons 1 5 20`
· `pytest tests -q` (147 tests) · `eval_heads.py --tf 1d --horizons 1 5 20`.
