# Module D2 (vague D2) — barrières ±k·σ_combo, proba de course recalibrée, P&L sortie barrière de P1 (wt/exp-barrier2)

Branche `wt/exp-barrier2` (depuis phase2). Code : `src/skuld/barriers.py` (+
`barrier_race_from_barrier`, +1 test), `scripts/exp_barrier2.py`. Rapport : `reports/exp_barrier2.json`.
**N=191** (187 + 2 nouveaux essais : P1 sortie barrière h5, h20 — `docs/TRIALS.md`).

## 1. Construction

- Barrières `±b`, `b = max(k·σ_combo_h, plancher de coût)` avec k=1.0, σ_combo_h = σ HAR × GJR du
  module A (train du fold seulement), plancher = demi-spread médian pré-2016 ; labels
  `barrier_race_from_barrier` (side, tau, payoffs long/short). Folds purgés 2016-2026, n = 180 041
  (h5) / 179 066 (h20).
- Proba de course `P(haut le premier | course décidée)` depuis `p_tb_bull/(p_tb_bull+p_tb_bear)` ;
  recalibration **isotonic** et **Platt (logistique sur logit)** ajustées sur l'année civile
  précédente (décidées OOS uniquement).
- Décision : poids **P1** de la vague C (score `mu_z_cs` composite rang+EMA_5, `proj_beta_cls`,
  q=0.15, univers 59) payés avec les **payoffs de sortie barrière** σ_combo, coûts compris ;
  close-à-close sur les mêmes poids en référence.

## 2. Labels (σ_combo vs rv_20)

| h | n valides | décidées | aucune | ambiguës | τ moyen (décidées) |
|---|---:|---:|---:|---:|---:|
| 5 | 180 041 | **0.609** | 0.389 | 0.002 | 2.75 |
| 20 | 179 066 | **0.560** | 0.440 | 0.000 | 9.63 |

(σ_combo est plus serré que rv_20·√h → davantage de courses tranchées que le module D1 : 48.9 % →
60.9 % à h5.)

## 3. Proba de course recalibrée (lignes décidées, années calibrées)

| h | variante | log-loss | Brier | Brier skill | AUC | ECE |
|---|---|---:|---:|---:|---:|---:|
| 5 | brute | 0.6953 | 0.2510 | −0.0047 | 0.5295 | 0.0329 |
| 5 | isotonic | 0.6997 | 0.2498 | +0.0000 | 0.5224 | 0.0096 |
| 5 | **Platt** | **0.6920** | **0.2494** | **+0.0015** | 0.5233 | **0.0061** |
| 20 | brute | 0.6950 | 0.2508 | −0.0057 | 0.5300 | 0.0314 |
| 20 | isotonic | 0.8298 | 0.2564 | −0.0283 | 0.5027 | 0.0579 |
| 20 | Platt | 0.6996 | 0.2531 | −0.0150 | 0.4962 | 0.0477 |

- La recalibration **corrige la surconfiance** (ECE 0.033 → 0.006 au mieux) mais **n'ajoute pas de
  pouvoir discriminant** (AUC ~0.52–0.53, identique au plafond directionnel connu).
- À h5, Platt rend le Brier skill marginalement positif (+0.0015) ; à h20 la recalibration
  **dégrade** (l'information de cours est quasi nulle, la pente apprise sur l'année précédente est
  du bruit). → Garder la proba **brute comme score de classement** ; si probabilité affichée
  exigée, Platt h5 seulement.

## 4. P&L : P1 avec sortie barrière vs close-à-close

| h | P&L | Sharpe | t_hac | maxDD | turnover | DSR@191 | folds |
|---|---|---:|---:|---:|---:|---:|---|
| 5 | **sortie barrière σ_combo** | +0.917 | +3.49 | −4.9 % | – | 0.634 | – |
| 5 | close-à-close (mêmes poids) | **+1.676** | +4.73 | −2.5 % | 0.50 | 0.999@183 | 5/5 |
| 20 | **sortie barrière σ_combo** | +1.042 | +3.17 | −4.1 % | – | 0.782 | – |
| 20 | close-à-close | **+1.374** | +6.48 | – | 0.93 | – | – |

- **La sortie barrière dégrade le P1** aux deux horizons (−45 % de Sharpe à h5, −24 % à h20) :
  couper la position au premier toucher ampute la continuation favorable du signal CS.
- Conclusion : P1/P3 restent à sortie **horizon (close-à-close)** ; les barrières σ_combo servent
  d'**outil de probabilité/risque** (P(toucher), τ) et non de règle de sortie.

## 5. Verdict D2

- Labels barrière sur σ_combo : opérationnels, cohérents, τ faiblement prévisible (comme D1).
- Proba de course : plafonnée à AUC ~0.53 ; calibration utile seulement pour l'affichage (Platt h5).
- Décision : sortie barrière **rejetée** pour P1/P3 → le portefeuille reste close-à-close.
- Prochaine étape : pipeline `skuld_v3` (A→B→C→D→E→F) + rapport unifié, puis 1h.

Commande : `python scripts/exp_barrier2.py --root D:/SKULD --horizons 5 20` (≈ 1 min).
