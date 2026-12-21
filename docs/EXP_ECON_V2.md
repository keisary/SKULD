# SKULD phase 2 — Économie expérimentale : benchmark, bêta/alpha, DSR comptée, V1

Date : 2026-12-21. Tous les chiffres sortent de `reports/eval_clean_diag_1d.json` (harnais par
défaut, table de spread `spreads.csv`) et `reports/exp_econ_v2_1d.json` (variante pré-enregistrée,
filtre `spreads_pre2016.csv`). Rien n'est estimé.

## 1. Harnais étendu (`src/skuld/evalp.py`, `scripts/eval_clean.py`, CLI par défaut inchangée)

- `ew_benchmark` : équipondéré long-only du même univers filtré, poids 1/N par date de rebalance,
  même formule de coût de rotation (turnover × 0,5 × spread × 1e-4 × cost_mult).
- `hac_ols` / `regression_diagnostics` : OLS avec constante P&L stratégie ~ P&L benchmark, erreurs
  HAC Newey-West (lag h-1 = 4, Bartlett) ; alpha/bêta globaux et par fold ; Sharpe couvert.
  **Sharpe couvert principal = bêta en roulement** : pour chaque période t, bêta estimé par OLS
  extensif sur les rendements de période strictement antérieurs à t (minimum 26 périodes, soit
  6 mois), couvert_t = stratégie_t − bêta_t × benchmark_t, 26 premières périodes exclues
  (n=545). Diagnostic : couvert à bêta pleine période (in-sample, n=571).
- `estimate_daily_betas`, `build_weights(..., weight_mode="beta_neutral")` : bêtas V1 (ci-dessous).
- DSR : `--n-trials` (défaut 173, registre `docs/TRIALS.md`), `metrics.deflated_sharpe_ratio(...,
  sr_sd=...)` pour la variance inter-essais empirique (46 variantes h=5, sd 0,0454/période) ;
  champs `dsr_counted` et `dsr_counted_emp`.

## 2. Diagnostic sur la référence publiée (seed 0, spread ≤ 15 bps, 571 périodes)

| run | Sharpe | t_hac | ann. | vol | maxDD | bêta (t) | alpha/pér. (t) | couvert roul. | couvert plein | DSR@173 | DSR@173 emp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| passif EW | 0,982 | 3,45 | +4,11 % | 4,2 % | −8,8 % | – | – | – | – | – | – |
| stratégie | 0,907 | 3,34 | +5,90 % | 6,6 % | −12,5 % | 1,146 (9,58) | +2,46e-4 (0,87) | 0,130 (t 0,45) | 0,277 (t 0,98) | 0,619 | 0,537 |

Reproduit l'audit (bêta 1,149 ; alpha t 0,78 ; couvert plein 0,245 ; DSR 0,617/0,535).
Ensemble seeds {0,1} : Sharpe 0,933, bêta 1,146, alpha t 0,98, couvert roulant 0,169,
DSR@173 0,645 (emp 0,567). Le passif bat la stratégie en Sharpe et en t.

## 3. Variante pré-enregistrée V1 (neutralisation du bêta)

- Bêta_i,t : OLS du rendement quotidien simple de l'instrument sur le rendement quotidien du
  marché EW du panneau (moyenne cross-sectionnelle des 93 instruments, dates du panneau), sur les
  250 dernières dates ≤ t (t inclus), minimum 60 observations communes, |bêta| plancher 0,10
  (signe conservé, 0 → +0,10), bêta manquant → 1,0. Aucun bêta manquant sur l'univers (55 noms).
- Poids : sélection top/bottom 15 % et poids inv-vol signés V0 inchangés (a_i), puis
  w_i = a_i / bêta_i sur ce support ; correction orthogonale minimale dans span{1, bêta} pour
  imposer Σw = 0 en gardant Σw·bêta = Σa = 0, puis exposition brute ramenée à 1.
  *Choix tranché* : le brief dit « rang_signé_i / bêta_i » ET « inv-vol inchangé » ; on garde les
  poids inv-vol signés V0 (le rang ne sert qu'à la sélection) et on applique la division par bêta
  sur ce support. La projection est le moyen minimal d'obtenir à la fois somme nulle, bêta nul et
  brut 1 (les trois ne tiennent pas avec la seule division).
- Mêmes top/bottom 15 %, EMA 5 j, rebalance 5 j, filtre pré-2016, coûts ×1 ; V0 et V1 déclarées :
  **N = 173 + 2 = 175**. Critère pré-enregistré : alpha t > 2 ET Sharpe couvert (roulant) > 0,5.

| run (seed 0) | Sharpe | t_hac | ann. | bêta (t) | alpha/pér. (t) | couvert roul. | couvert plein | DSR@175 | DSR@175 emp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| passif EW | 0,874 | 3,27 | +3,49 % | – | – | – | – | 0,581 | 0,496 |
| V0 référence | 0,820 | 3,08 | +5,21 % | 1,184 (9,29) | +2,24e-4 (0,79) | 0,086 | 0,259 | 0,513 | 0,430 |
| V1 bêta-neutre | −0,330 | −0,98 | −0,88 % | 0,017 (0,48) | −1,81e-4 (−1,05) | −0,386 | −0,353 | 0,000 | 0,000 |

Seed 1 : V0 0,773 (bêta 1,173 ; alpha t 0,57 ; couvert roulant 0,102 ; DSR 0,457) ; V1 −0,665
(bêta 0,023 ; alpha t −2,34 ; couvert −0,640). Ensemble : V0 0,885 (alpha t 1,09 ; couvert 0,205 ;
DSR 0,591) ; V1 −0,439 (alpha t −1,56 ; couvert −0,523).

## 4. Verdict

**V1 ÉCHOUE** au critère pré-enregistré sur tous les runs : alpha t = −1,05 et Sharpe couvert
roulant −0,386 (seed 0) ; le bêta résiduel est bien ≈ 0 (0,017), mais le rendement devient négatif.
V0 échoue aussi le critère (alpha t 0,79 ; couvert roulant 0,086), et le passif EW (Sharpe 0,874)
fait mieux que V0 (0,820) sur l'univers pré-2016. Aucune des deux variantes n'est un résultat de
skill net de bêta.

## 5. Limites

- V1 est très concentré : poids max absolu médian 0,286 et > 0,30 sur 45 % des dates (contre
  0,149 et 14 % pour V0) ; la division par un bêta plancher 0,10 sur des croisés FX quasi fixes
  (EUR-DKK, USD-CNH, USD-HKD) donne jusqu'à 50 % du brut à un seul nom ; 36 % des bêtas
  (date × code) sont négatifs (changement de signe des positions).
- Bêta estimé sur le panneau complet (93 instruments, dates du panneau incluant les week-ends
  crypto) alors que l'évaluation est sur l'univers filtré (55 noms) : facteur de marché plus large
  que le benchmark de diagnostic ; le bêta réalisé n'est pas nul par construction (0,017).
- Couvert roulant démarré après 26 périodes (n=545) ; le couvert pleine période est in-sample.
- Coûts = demi-spread seulement, pas de slippage/impact ; 2022 reste la pire année (V0).
- DSR : variance empirique calculée sur la famille h=5 seulement ; pas de SPA/Reality Check ; le
  critère porte sur alpha t et Sharpe couvert, sans test formel d'égalité au passif ; un seul essai
  V1 pré-enregistré, mais la multiplicité totale (N=175) reste la référence pour toute conclusion.
