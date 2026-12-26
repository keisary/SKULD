# SKULD v3 — Rapport des 4 chantiers d'amélioration (26/12/2026)

Point de départ : HEAD `5305a4e`, **N = 63**. Fin : **N = 71** (8 essais comptés : T64–T71).
Scripts : `scripts/ch0_diag.py`, `scripts/ch1_specialists.py`, `scripts/ch_eval.py`, `scripts/ch_hybrid.py`,
`scripts/ch_table.py`, `scripts/eval_with_exness_costs.py`. JSON : `reports/SKULD_V3_4CHANTIERS_REPORT.json`,
`reports/ch0_diag.json`, `reports/ch_all_variants_table.json`, `reports/ch1_T*_eval71.json`, `reports/ch2_T*_eval71.json`.
Aucun fichier existant écrasé (`out/night2_A1`, `out/preds_v3_spec_s0`, `reports/snapshot_d70_metrics.json` intacts).

---

## 1. Verdict (ce qui est réellement gagné)

| question | réponse |
|---|---|
| D70 a-t-il un SR robuste de 1,184 ? | **Non.** 1,184 est la **meilleure des 20 phases de rebalancement** (k=0) ; min 0,476, médiane 0,748, moyenne **0,769**, std 0,153 ; en **tranché 1/20 par jour : 0,717** (ann 4,6 %, maxDD −12,1 %). |
| Qui porte l'alpha de D70 ? | **S (specialists_pooled)** : net index +0,428 / FX −0,274 ; β EW 0,447 (sp500 corr 0,74, β 0,351, t 6,32). **T (A1) est market-neutral** (β −0,008, sp500 R² 0,00). D70 hérite → sp500 corr 0,50, β 0,179 (t 2,16), R² 0,245. |
| Un essai du Chantier 1 ou 2 bat-il D70 ? | **Non.** T64–T70 sont tous ≤ A1 en tranché (max 0,553 = T68 vs A1 0,577 ; D70 0,718) et ≤ D70 en ::20. T71 = D70 à l'identique (le « meilleur » reste A1 + specialists historique). |
| Gain robuste ? | **Aucun.** Seule combinaison marginalement supérieure en tranché : T71b = 0,7·T68 + 0,3·S (0,725 vs 0,718) → **bruit** (écart 0,007). |
| DSR ? | D70 : 0,927@63 → **0,920@71** ; A1 0,719@71. Gate 0,95 **non franchi**. |
| Coûts Exness ? | Template + script + test livrés ; **aucune valeur réelle** (ABSENT) — à relever sur MT5 (8 actifs prioritaires, §6). |

---

## 2. Tableau comparatif unique (ensembles 5 seeds sauf mention ; `::20` = harnais, `tranché` = 1/20 par jour)

| variante | `::20` SR | `tranché` SR | α t (`::20`) | β (`::20`) | sp500 R² | index_net | S1 / S2 / S3 (`::20`) | DSR@71 | IC |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| **D70 (= T71)** | **1,184** | **0,718** | 3,18 | 0,215 | 0,245 | 0,417 | 0,941 / 0,814 / 0,635 | **0,920** | 0,0794 |
| T71b (hors budget, exploratoire) | 1,125 | 0,725 | 3,33 | 0,232 | 0,275 | 0,413 | 0,863 / 0,727 / 0,536 | 0,879 | 0,0841 |
| **A1** (réf. Transformer 54 f.) | 0,933 | 0,577 | 2,60 | −0,008 | 0,000 | 0,242 | 0,734 / 0,628 / 0,474 | 0,719 | 0,0598 |
| T67 = 0,7·T64 + 0,3·T66 | 0,807 | 0,502 | 2,59 | 0,542 | 0,718 | 0,436 | 0,613 / 0,506 / 0,356 | 0,551 | 0,0769 |
| S_old = specialists_pooled (réf.) | 0,760 | 0,492 | 1,67 | 0,447 | 0,545 | 0,428 | 0,548 / 0,443 / 0,302 | 0,516† | 0,0767 |
| T70 = A1, L=2 blocs, do 0,1, cos | 0,701 | 0,357 | 1,40 | 0,324 | 0,337 | 0,271 | 0,481 / 0,358 / 0,177 | 0,427 | 0,0566 |
| T68 = A1, dropout 0,1 + cosine | 0,699 | 0,553 | 2,09 | 0,077 | 0,028 | 0,253 | 0,475 / 0,358 / 0,191 | 0,422 | 0,0670 |
| T69 = A1, n_heads 2, do 0,1, cos | 0,625 | 0,342 | 1,17 | 0,235 | 0,170 | 0,264 | 0,406 / 0,287 / 0,114 | 0,325 | 0,0459 |
| T64 = A1_clean37 (37 features) | 0,592 | 0,326 | 1,16 | 0,223 | 0,149 | 0,311 | 0,373 / 0,251 / 0,075 | 0,301 | 0,0516 |
| T66 = specialists 5 seeds, l15/mc300 | 0,553 | 0,355 | 0,61 | 0,544 | 0,612 | 0,429 | 0,359 / 0,261 / 0,129 | 0,302 | 0,0746 |
| T65 = specialists 5 seeds, l31/mc200 | 0,482 | 0,299 | 0,50 | 0,484 | 0,464 | 0,424 | 0,290 / 0,197 / 0,070 | 0,226 | 0,0753 |

† S_old évalué à N=63 (0,516). `DSR@71` = DSR Bailey–López de Prado avec N cumulé 71 (sauf †).

**Chantier 0 — ablations de portefeuille (D70, 0 entraînement)** :

| variante | `::20` SR | `::20` S2 | `tranché` SR | `tranché` S2 |
|---|---:|---:|---:|---:|
| D70 baseline | 1,184 | 0,814 | 0,717 | 0,369 |
| beta_neutral | 0,336 | 0,062 | **0,839** | 0,459 |
| class_neutral | 0,386 | 0,067 | 0,369 | 0,011 |
| q = 0,20 | 1,058 | 0,664 | 0,656 | 0,305 |
| q = 0,25 | 0,914 | 0,514 | 0,623 | 0,273 |
| pénalité spread λ=0,5 | 0,832 | 0,491 | 0,626 | 0,273 |
| pénalité spread λ=1,0 | 0,562 | 0,206 | 0,514 | 0,150 |

`beta_neutral` : effondrement en `::20` (0,336) mais 0,839 en tranché → **incohérent entre les deux mesures**,
non retenu comme gain (instabilité de phase). Aucune autre ablation ne bat le baseline.

**Décomposition A1 / S / D70 (`::20`)** :

| | A1 (T) | S | D70 |
|---|---:|---:|---:|
| SR | 0,933 | 0,755 | 1,184 |
| ann_ret / vol / maxDD | 6,8 % / 7,3 % / −8,8 % | 6,1 % / 8,3 % / −15,0 % | 7,5 % / 6,3 % / −7,8 % |
| α t / β | 2,60 / −0,008 | 1,66 / 0,447 | 3,18 / 0,215 |
| exposition nette fx / index / metal | −0,237 / +0,242 / −0,004 | −0,274 / +0,428 / −0,154 | −0,328 / +0,417 / −0,089 |
| net par classe fx / index / metal | −0,001 / +0,523 / +0,171 | +0,046 / +0,663 / −0,074 | +0,046 / +0,705 / +0,007 |
| sp500 / usd_leg / trend_20_60 (β, t) | −0,006 (−0,04) / −0,231 (−1,31) / −0,047 (−0,80) | 0,351 (6,32) / −0,270 (−1,62) / −0,309 (−2,55) | 0,179 (2,16) / −0,268 (−1,72) / −0,222 (−3,42) |

**Robustesse de phase (D70, 20 phases k=0..19, `::20`)** : min 0,476 · p25 0,688 · médiane 0,748 ·
moyenne 0,769 · p75 0,838 · max 1,184 · std 0,153 · 20/20 phases > 0. Le SR 1,184 annoncé est la **phase k=0**.
**Tranché 1/20** (20 tranches chevauchantes, coûts turnover quotidien réel) : SR 0,717, ann 4,6 %, vol 6,5 %,
maxDD −12,1 %, turnover 0,063/j (≈1,26/20 j), S1 0,489 / S2 0,369 / S3 0,198, expositions moyennes nette 0 / brute 0,984.

---

## 3. Chantier 1 — hygiène des features & specialists multi-seed (T64–T67)

- **T64 — A1_clean37** (37 = 54 − 15 `cs_*` − `dow`,`month`, 5 seeds, mêmes hyperparams) :
  ::20 SR **0,592** (vs A1 0,933), IC 0,0516 (vs 0,0598), tranché 0,326 (vs 0,577), 4/5 folds positifs.
  → **retirer les doublons `cs_*` et les constantes dégrade** : ces features portent du signal.
- **T65 — specialists_pooled 5 seeds, num_leaves 31, min_child 200** : ::20 SR 0,482, IC 0,0753, tranché 0,299.
  (seed 0 seule : SR 0,698, IC 0,0804) → sous l'ancien specialists (leaves 63 : 0,760 / IC 0,0767).
- **T66 — specialists_pooled 5 seeds, num_leaves 15, min_child 300** : ::20 SR 0,553, IC 0,0746, tranché 0,355.
  → meilleur que T65 mais toujours **sous S_old**.
- **T67 — D70_clean = 0,7·rang(T64) + 0,3·rang(T66)** : ::20 SR 0,807, α t 2,59, β 0,542, IC 0,0769,
  tranché 0,502, S1/S2/S3 0,613/0,506/0,356, DSR@71 0,551, folds 0,07/0,84/0,75/1,22/1,82 →
  **sous D70 (1,184 / 0,718)** et sous le tranché d'A1.

## 4. Chantier 2 — régularisation & capacité légère (T68–T71)

Entrée retenue : **A1 (54 features)** — T64 (37 f.) étant le moins bon (0,326 tranché) n'est pas retenu.
- **T68 — A1_do01_cos** : ::20 SR 0,699, IC **0,0670** (+0,0072 vs A1), tranché 0,553, DSR@71 0,422, folds 5/5.
- **T69 — A1_h2 (n_heads 2, d_model 16)** : ::20 SR 0,625, IC 0,0459, tranché 0,342, DSR 0,325.
  Implémentation : attention temporelle multi-têtes (`_temporal`), 6 065 paramètres identiques.
- **T70 — A1_L2 (2 blocs temporels, d_model 16)** : ::20 SR 0,701, IC 0,0566, tranché 0,357, DSR 0,427, folds 4/5.
- **T71 — D70_best** = 0,7·rang(meilleur Transformer) + 0,3·rang(meilleur specialists) : avec la règle
  « meilleur en tranché 1/20 », le meilleur Transformer est **A1** (0,577) et le meilleur specialists est
  **S_old** (0,492) → **T71 = D70 à l'identique** (::20 1,184, tranché 0,718, DSR@71 0,920).
  → **aucun modèle des Chantiers 1–2 ne bat D70** ; aucun gain à retenir.
- *(hors budget, exploratoire)* **T71b = 0,7·T68 + 0,3·S_old** : ::20 1,125, tranché 0,725, IC 0,0841, DSR@71 0,879.
  Écart tranché +0,007 vs D70 → non concluant ; **non compté** (si retenu : N = 72).

## 5. Ce qui est un gain robuste vs bruit / bêta caché

- **Bêta caché** : S (et donc D70) porte un **bêta marché réel** : sp500 β 0,351 (t 6,32) pour S, 0,179 (t 2,16)
  pour D70 ; R² sp500 0,545 (S) / 0,245 (D70) vs **0,000 pour A1**. Le R² sp500 est encore plus fort pour
  T65/T66/T67 (0,46–0,72) → les specialists captent surtout le facteur marché. **A1 est le seul market-neutral.**
- **Bruit de phase** : l'écart 1,184 ↔ 0,72–0,77 est entièrement un effet de phase (k=0 vs moyenne).
  Toute comparaison de pochets doit se faire en tranché 1/20 ou sur les 20 phases.
- **Vrais apports du jour** : Chantier 0 (diagnostic), template+script+tests Exness, code n_heads/n_layers,
  et la confirmation négative des 8 essais.
- Verdict de sélection : **D70 (ou A1 pour une version market-neutral) reste le candidat ; SR attendu réaliste ≈ 0,72
  (tranché), gate DSR non franchi.** Pour du paper : D70 uniquement avec la conscience de ce bêta et du S2.

## 6. Chantier 3 — coûts réels Exness (préparation, 0 entraînement)

- **`data/exness_costs_template.csv`** : 31 lignes (les 31 instruments SKULD), colonnes `code, cls, priority,
  spread_bps_standard, spread_bps_raw, commission_bps_rt, swap_long_bps_day, swap_short_bps_day,
  triple_swap_day, source_date` ; tout à `NON_MESURE` ; `priority = 1` pour les 8 actifs les plus lourds de D70.
- **`scripts/eval_with_exness_costs.py`** : lit le CSV ; `standard` → `0,5·spread_bps_standard` par côté ;
  `raw` → `0,5·spread_bps_raw + 0,5·commission_bps_rt` ; swaps signés (`swap_long` si w>0, `swap_short` sinon)
  × jours calendaires détenus avec **triple swap** (3× le jour choisi, ex. mercredi) ; compare au proxy
  (spread Dukascopy / grilles S1-S2-S3). Si le CSV est vide : s'arrête proprement.
- **`tests/test_exness_costs.py`** : 4 tests verts (loader NON_MESURE, jours de swap / mercredi triple, coût
  standard et raw, template 31 lignes / 8 priorités).
- **8 priorités à relever sur MT5 Exness** (proxy Dukascopy actuel) : USA500 (2,47 bps), USA30 (1,42),
  JPN.IDX-JPY (5,38), EUS.IDX-EUR (6,49), USATECH (2,73), XAU-USD (5,05), EUR-USD (0,79), USD-JPY (1,55).

## 7. Fichiers livrés

- `reports/SKULD_CH0_DIAG.md` + `reports/ch0_diag.json`
- `reports/SKULD_V3_4CHANTIERS_REPORT.md` + `reports/SKULD_V3_4CHANTIERS_REPORT.json`
- `reports/ch1_T64_eval71.json`, `ch1_T65_eval71.json`, `ch1_T66_eval71.json`, `ch1_T67_eval71.json`,
  `ch2_T68_eval71.json`, `ch2_T69_eval71.json`, `ch2_T70_eval71.json`, `ch2_T71_eval.json`, `ch2_T71b_eval.json`,
  `reports/ch_all_variants_table.json`
- `docs/TRIALS_V3.md` → **N = 71** (8 essais ajoutés : T64–T71)
- `data/exness_costs_template.csv`, `scripts/eval_with_exness_costs.py`, `tests/test_exness_costs.py`
