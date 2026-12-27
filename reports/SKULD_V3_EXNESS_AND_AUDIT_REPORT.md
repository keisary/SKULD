# SKULD v3 — Coûts réels Exness + audit beta_neutral + ablation `cs_*` (27/12/2026)

État : **N_cumule = 71 → 72** (1 nouvel essai : T72). `N_era = 0` (aucune remise à zéro). `N_forward = 0`.
**Métrique officielle de portefeuille : `tranché 1/20`** (20 tranches chevauchantes, coûts sur turnover
quotidien réel). Le harnais `::20 (k=0)` n'est conservé qu'à titre historique.
Aucun fichier existant écrasé (`out/night2_A1`, `out/preds_v3_spec_s0`, rapports antérieurs intacts).

Fichiers : `data/exness_costs_dec2026.csv`, `scripts/eval_with_exness_costs.py` (étendu),
`scripts/ch4_phase_audit.py`, `scripts/night_tf.py` (`--features clean37_sqrt2`), `scripts/ch_eval.py` (`ic_neutral`),
`reports/exness_tranched_eval.json`, `reports/ch4_phase_audit.json`, `reports/ch4_T72_eval.json`,
`reports/SKULD_V3_EXNESS_AND_AUDIT_REPORT.json`.

---

## 1. Conversion exacte des 8 coûts Exness (décembre 2026)

Prix de référence = **dernier close du panel v3, 2026-12-18** (`data/panel_v3/1d/<code>.parquet`).

**Formules**
- coût en unités de prix (points/pips) → `bps = unités / prix × 1e4`
- coût en dollars → `bps = $ / (cs × prix) × 1e4` (notionnel du lot en devise cotée), avec conversion devise
  pour les instruments cotés en JPY (USDJPY = 161,736) ou en EUR (EURUSD = 1,0666)
- swap : `bps/jour = pips × taille_du_pip / prix × 1e4`
- **convention de signe** : dans le CSV, **négatif = le trader paie** ; 0 = gratuit ; positif = reçoit
- scénario stressé : `−3 %/an = −3,0/365 × 100 = −0,8219 bps/jour calendaire`

| code | Exness | cs | prix réf. | spread Std (bps) | spread Raw (bps) | comm Raw rt (bps) | swap long (bps/j) | swap short (bps/j) | triple swap |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| USA500.IDX-USD | US500 | 1 | 7 305,865 | **NON_MESURE** | 0,041 | 0,342 | −2,178 | 0 | vendredi (4) |
| USA30.IDX-USD | US30 | 1 | 49 609,199 | 0,2016 | 0,0151 | 0,126 | −0,212 | 0 | vendredi (4) |
| USATECH.IDX-USD | USTEC | 1 | 27 838,808 | 0,4023 | 0,0233 | 0,2245 | −2,294 | **NON_MESURE** | vendredi (4) |
| JPN.IDX-JPY | JP225 | 1 | 61 347,417 | 0,5143 | **NON_MESURE** | 0,0011 | −0,569 | 0 | vendredi (4) |
| EUS.IDX-EUR | STOXX50 | 1 | 6 119,489 | 3,9219 | 3,1375 | 0,9576 | **NON_MESURE** | **NON_MESURE** | vendredi (4) |
| XAU-USD | XAUUSD | 100 oz | 3 657,095 | 0,5975 | 0,2133 | 0,1914 | **NON_MESURE** (0 / stress) | **NON_MESURE** (0 / stress) | mercredi (2) |
| EUR-USD | EURUSD | 100k | 1,0666 | 0,8251 | 0,0375 | 0,4688 | **NON_MESURE** (0 / stress) | **NON_MESURE** (0 / stress) | mercredi (2) |
| USD-JPY | USDJPY | 100k | 161,736 | 0,6616 | 0,0371 | 0,5000 | 0 | −1,0635 | mercredi (2) |

**Calculs ligne à ligne (exemples)**
- USA30 Std : 1,00 pt / 49 609,199 × 1e4 = **0,2016 bps** ; (le source donne aussi `$1.21/lot` → 0,2439 bps : écart ~20 %,
  le chiffre « points » est retenu). Raw all-in `$0.70/lot` = 0,1411 bps − comm rt 0,625 $ = 0,1260 bps → spread raw
  résiduel **0,0151 bps**.
- USATECH Std `$1.12/lot` = 1,12 / 27 838,808 × 1e4 = **0,4023 bps** ; raw all-in `$0.69/lot` = 0,2479 bps − comm
  rt 0,625 $ (0,2245 bps) → spread raw 0,0233 bps.
- USA500 Raw : `$0.28/lot all-in` = 0,28 / 7 305,865 × 1e4 = **0,3832 bps** ; comm rt 0,25 $ = 0,3422 bps →
  spread raw **0,0408 bps**. ⚠ le source mentionne aussi `0.40–0.50 pt` (= 0,616 bps au point médian 0,45 pt) :
  les deux chiffres sont incompatibles ; le `$/lot` (all-in) est retenu, l'alternative est signalée.
- JPN : std 3,155 pt (milieu de 3,1–3,21) → 0,5143 bps ; comm `$0.02/side` = 0,04 $ × 161,736 = 6,47 JPY →
  6,47 / 61 347,417 × 1e4 = 0,0011 bps. Swap −3,49 pips (pip=1) → −3,49 pt / 61 347,417 × 1e4 = −0,569 bps/j.
- EUS : std 2,40 pt → 3,9219 bps ; raw 1,92 pt → 3,1375 bps ; comm rt 0,625 $ / 1,0666 = 0,586 EUR → 0,9576 bps.
- XAU : std 0,2185 $/oz (milieu 0,20–0,237) → 0,5975 bps ; raw 0,078 $/oz → 0,2133 bps ; comm rt 7 $/lot
  (100 oz × 3 657,095 = 365 709,5 $) → 0,1914 bps ; total raw 0,405 bps = `$14.84/lot` ✔ (cohérent).
- EURUSD : std 0,88 pip (0,0001) → 0,8251 bps ; raw 0,04 pip → 0,0375 bps ; comm rt 5 $ (2,50 $/side) →
  5 / 106 660 × 1e4 = 0,4688 bps (max 3,50 $/side → 0,6563 bps, non utilisé).
- USDJPY : std 1,07 pip (milieu 1,00–1,14) → 0,6616 bps ; raw 0,06 pip → 0,0371 bps ; comm rt 5 $ → 0,5000 bps ;
  swap short −1,72 pips → 0,01 × 1,72 / 161,736 × 1e4 = −1,0635 bps/j.
- Swaps indices : USA500 −15,91 pips × 0,1 / 7 305,865 × 1e4 = −2,178 bps/j ; USA30 −10,5 × 0,1 → −0,212 ;
  USATECH −63,87 × 0,1 → −2,294.

**Replis utilisés dans l'évaluation** (documentés)
- mode **Exness Standard** : `spread = spread_bps_standard` ; si NON_MESURE → all-in raw (spread raw + comm rt)
  si dispo (USA500 → 0,383 bps), sinon proxy Dukascopy.
- mode **Exness Raw** : `eff = 0,5×spread_raw + 0,5×comm_rt` ; si spread raw NON_MESURE → spread standard si dispo
  (JPN → 0,514 bps + comm), sinon proxy Dukascopy ; comm NON_MESURE → 0.
- **hors 8 priorités (23 instruments)** : spread = proxy Dukascopy (médiane `data/spreads_v3.csv`), comm = 0,
  swap = 0 en swap-free et **−3 %/an (0,8219 bps/j) sur chaque jambe** en stress.
- **scénario stressé** : swaps mesurés conservés ; toute jambe NON_MESURE (dont XAU, EURUSD, USATECH short,
  EUS, les 23 non prioritaires) = −3 %/an ; triple swap par défaut = mercredi pour les non mesurés.

---

## 2. Tableau comparatif — **tranché 1/20 uniquement**

| portefeuille | modèle de coûts | scénario swap | **SR** | ann_ret | vol | maxDD | spread (bps/j) | swap (bps/j) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| A1 pur | proxy Dukascopy | swap-free | 0,577 | 2,97 % | 6,9 % | −11,6 % | 0,128 | 0 |
| A1 pur | Exness Standard | swap-free | 0,588 | 3,03 % | 6,9 % | −11,5 % | 0,127 | 0 |
| A1 pur | Exness Raw | swap-free | 0,588 | 3,03 % | 6,9 % | −11,5 % | 0,127 | 0 |
| A1 pur | proxy Dukascopy | stressé | 0,036 | 0,05 % | 6,9 % | −20,7 % | 0,128 | 1,143 |
| A1 pur | Exness Standard | stressé | 0,046 | 0,11 % | 6,9 % | −20,5 % | 0,127 | 1,143 |
| A1 pur | Exness Raw | stressé | 0,047 | 0,11 % | 6,9 % | −20,4 % | 0,127 | 1,143 |
| D70 | proxy Dukascopy | swap-free | 0,717 | 4,56 % | 6,5 % | −12,1 % | 0,128 | 0 |
| D70 | Exness Standard | swap-free | 0,726 | 4,62 % | 6,5 % | −12,1 % | 0,127 | 0 |
| D70 | Exness Raw | swap-free | 0,726 | 4,62 % | 6,5 % | −12,0 % | 0,127 | 0 |
| D70 | proxy Dukascopy | stressé | 0,239 | 1,36 % | 6,5 % | −17,7 % | 0,128 | 1,236 |
| D70 | Exness Standard | stressé | 0,247 | 1,41 % | 6,5 % | −17,6 % | 0,127 | 1,236 |
| D70 | Exness Raw | stressé | 0,248 | 1,41 % | 6,5 % | −17,5 % | 0,127 | 1,236 |
| **D70 beta_neutral** | proxy Dukascopy | swap-free | 0,839 | 3,42 % | 4,1 % | −5,6 % | 0,179 | 0 |
| **D70 beta_neutral** | Exness Standard | swap-free | **0,853** | 3,47 % | 4,1 % | −5,6 % | 0,156 | 0 |
| **D70 beta_neutral** | Exness Raw | swap-free | **0,854** | 3,48 % | 4,1 % | −5,6 % | 0,155 | 0 |
| **D70 beta_neutral** | proxy Dukascopy | stressé | 0,253 | 0,96 % | 4,1 % | −8,1 % | 0,179 | 0,955 |
| **D70 beta_neutral** | Exness Standard | stressé | **0,266** | 1,01 % | 4,1 % | −8,0 % | 0,156 | 0,955 |
| **D70 beta_neutral** | Exness Raw | stressé | **0,267** | 1,02 % | 4,1 % | −8,0 % | 0,155 | 0,955 |

Lecture : les coûts de transaction **spread+commission** Exness (Standard ou Raw) sont ≪ au proxy Dukascopy
(0,13 bps/j dans les deux cas) : **le spread n'est pas le problème**. Ce sont les **swaps** (financing) qui
détruisent l'edge : −0,82 à −2,3 bps/jour selon l'actif → en scénario stressé, tous les portefeuilles tombent
entre **SR 0,05 et 0,27** (ann_ret ≈ 0,1–1,4 %). **Le scénario swap-free est irréaliste pour un swing 20 jours.**

---

## 3. Audit `beta_neutral` — distribution des 20 phases (`::20`, k=0..19, portefeuille standard)

| portefeuille | min | p25 | médiane | moyenne | p75 | max | std | % > 0 | α t moyen | β sp500 moyen (t moyen) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A1 | 0,124 | 0,352 | 0,520 | 0,536 | 0,766 | 0,933 | 0,238 | 100 % | 1,32 | 0,102 (1,22) |
| D70 | 0,476 | 0,688 | 0,748 | **0,769** | 0,838 | 1,184 | 0,153 | 100 % | 1,71 | 0,262 (9,40) |
| D70 beta_neutral | 0,262 | 0,362 | 0,511 | 0,540 | 0,694 | 0,932 | 0,213 | 100 % | **2,14** | **0,023** (0,74) |

**Verdict : `beta_neutral` n'est pas plus robuste que D70 au sens de la distribution des phases** — même
moyenne (0,540 vs 0,769), médiane plus basse (0,511 vs 0,748), dispersion plus grande (std 0,213 vs 0,153),
minimum plus bas (0,262 vs 0,476). En revanche son **α t moyen est supérieur (2,14 vs 1,71)** et son **β sp500
est neutralisé (0,023 vs 0,262)**. Avantage confirmé seulement sur la métrique officielle `tranché 1/20`
(SR 0,839 vs 0,717, maxDD −5,6 % vs −12,1 %) : le gain vient de la **volatilité plus basse (4,1 % vs 6,5 %)**
et de la diversification des 20 tranches, pas d'un meilleur rendement (3,4 % vs 4,6 %). Ce n'est pas de la
chance sur le bêta (α t 2,14 stable sur 20 phases, t_beta 0,74), mais ce n'est pas non plus un gain de rendement.

---

## 4. Ablation pondération `cs_*` — T72 (1 seul essai compté, N = 72)

T72 = `clean37` (37 features propres, sans les 15 doublons `cs_*` ni `dow`/`month`) avec **×√2 sur les 15
colonnes uniques** correspondant aux 15 `cs_*` retirés (ret_1, ret_5, ret_20, ret_60, rv_5, rv_10, rv_20,
rv_60, parkinson_20, atr_14_pct, vol_of_vol_20_60, hl_range, zscore_20, drawdown_20, drawup_20). 5 seeds,
mêmes hyperparams que A1 (lr 2e-3, dropout 0, MSE, arrêt MSE, max 30 ép., patience 8).

| variante | IC brut (t) | IC neutre sp500* (t) | tranché 1/20 SR** | maxDD | DSR @ N_cumule |
|---|---:|---:|---:|---:|---:|
| A1 (54 f., réf.) | 0,0598 (3,25) | 0,0344 (2,21) | 0,577 | −11,6 % | 0,719 (@71) |
| T64 = clean37 | 0,0516 (2,57) | 0,0183 (1,09) | 0,326 | −13,9 % | 0,301 (@71) |
| **T72 = clean37 ×√2** | **0,0590** (2,88) | 0,0257 (1,53) | **0,315** | −15,8 % | **0,314 (@72)** |

\* IC neutre sp500 := IC du score résiduel après régression cross-section par date sur `beta_60` (bêta au panier)
— définition implémentée dans `scripts/ch_eval.py::ic_neutral` (champ `ic_neutral_beta`).
\** `tranched` de `ch_eval.py` (20 tranches chevauchantes, coûts proxy sur turnover quotidien réel).

**Verdict** : le re-scaling ×√2 **rétablit l'IC brut au niveau d'A1** (0,0590 vs 0,0598 ; +0,0074 sur T64) mais
**ne rétablit ni l'IC neutre** (0,0257 vs 0,0344) **ni la performance portefeuille** (tranché 0,315 vs 0,577,
maxDD −15,8 % vs −11,6 %). L'écart T64→A1 n'était donc pas qu'un problème de « double comptage » d'échelle :
les 15 doublons `cs_*` portaient aussi du signal de classement non récupéré par un simple facteur √2.

---

## 5. Recommandation (paper trading forward, N_forward = 1)

1. **Candidat retenu : `D70 beta_neutral`** — meilleur sur la seule métrique officielle (tranché 1/20 : proxy
   0,839 ; Exness Standard 0,853 ; Exness Raw 0,854 ; et après swap stressé 0,266–0,267, le moins dégradé),
   bêta marché neutralisé (β sp500 0,023, t 0,74), α t moyen 2,14 (le plus haut des 20 phases), maxDD −5,6 %.
   Réserve explicite : ann_ret bas (3,47 %), et **en scénario de swaps stressé l'edge réel est ≈ 1 %/an** (SR 0,27).
2. **D70 en second** (tranché 0,726) : plus de rendement (4,6 %) mais bêta sp500 0,262 et maxDD −12 %, et il
   tombe à 0,247 en stressé. **A1 pur** : SR 0,588 mais aucun edge net de swaps (0,046) — à écarter de toute
   exécution réelle en swing 20 j avec financing.
3. **Avant tout run live** : relever les swaps réels Exness (tableau MT5) pour les 8 priorités + les 23 autres
   instruments : le choix tourne aujourd'hui sur un **scénario** (swap-free vs −3 %/an), pas sur une mesure.
   Tant que les swaps restent NON_MESURE, la recommandation est un **paper forward avec swaps réels marqués NON_MESURE**.
4. **N_cumule = 72** ; si le paper forward est lancé, poser **N_forward = 1** et figer le modèle à T0.
