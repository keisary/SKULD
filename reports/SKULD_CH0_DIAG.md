# SKULD v3 — CHANTIER 0 : diagnostic sur OOF existants (lecture seule, 0 entraînement)

Source : `scripts/ch0_diag.py` → `reports/ch0_diag.json`. Prédictions OOF (`out/night2_A1`, `out/preds_v3_spec_s0/h20`)
inchangées. N reste **63**.

## 1. Décomposition A1 (T) vs specialists_pooled (S) vs D70 — harnais `::20` (128 périodes)

| | T (A1, 5 seeds) | S (specialists_pooled) | D70 (0,7·T + 0,3·S) |
|---|---:|---:|---:|
| SR net | 0,933 | 0,755 | **1,184** |
| ann_ret | 6,8 % | 6,1 % | 7,5 % |
| ann_vol | 7,3 % | 8,3 % | 6,3 % |
| maxDD | −8,8 % | −15,0 % | −7,8 % |
| Calmar | 0,77 | 0,40 | 0,96 |
| t_hac | 3,64 | 5,87 | 4,27 |
| α t vs EW | 2,60 | 1,66 | 3,18 |
| β vs EW (t) | −0,008 (−0,04) | 0,447 (3,02) | 0,215 (1,97) |
| IC quotidien | 0,0598 | 0,0772 | 0,0794 |
| turnover / période | 1,39 | 1,22 | 1,23 |
| swap S1 / S2 / S3 | 0,734 / 0,628 / 0,474 | 0,543 / 0,439 / 0,298 | 0,941 / 0,814 / 0,635 |
| folds f1..f5 | 0,66/0,80/0,90/1,49/2,08 | 0,61/0,35/0,88/1,44/1,54 | 0,40/1,42/1,34/1,32/1,59 |

**Exposition moyenne nette / brute par classe** :

| | T net (brut) | S net (brut) | D70 net (brut) |
|---|---:|---:|---:|
| fx | −0,237 (0,449) | −0,274 (0,274) | −0,328 (0,403) |
| index | +0,242 (0,426) | +0,428 (0,557) | +0,417 (0,468) |
| metal | −0,004 (0,125) | −0,154 (0,169) | −0,089 (0,128) |

**Net cumulé par classe** (128 périodes) : T index +0,523 / metal +0,171 / fx −0,001 ;
S index +0,663 / metal −0,074 / fx +0,046 ; D70 index +0,705 / metal +0,007 / fx +0,046.

→ **Le pari « Long Index / Short FX » vient de S (specialists)**, pas de T : c'est S seul qui a un net
index +0,428 et un β EW de 0,447 (sp500 corr 0,74, β 0,351, t 6,32). T est équilibré (β ≈ 0) ;
D70 hérite de ~60 % de l'exposition de S en net par classe (0,7·0,242 + 0,3·0,428 ≈ 0,298 attendu, 0,417 observé
— le mélange des rangs amplifie la sélection).

### Régression factorielle HAC (lag 19 ; 128 obs) — corr / β / t_β

| facteur | T | S | D70 |
|---|---|---|
| ew_long | −0,01 / −0,008 / −0,04 | 0,56 / 0,447 / 3,02 | 0,36 / 0,215 / 1,97 |
| sp500 | −0,01 / −0,006 / −0,04 | 0,74 / 0,351 / **6,32** | 0,50 / 0,179 / 2,16 |
| usd_leg | −0,17 / −0,231 / −1,31 | −0,18 / −0,270 / −1,62 | −0,23 / −0,268 / −1,72 |
| gold | 0,03 / 0,014 / 0,20 | 0,00 / 0,002 / 0,03 | 0,04 / 0,015 / 0,34 |
| lowvol | 0,03 / 0,017 / 0,15 | −0,36 / −0,250 / −1,61 | −0,18 / −0,096 / −1,73 |
| trend_20_60 | −0,06 / −0,047 / −0,80 | −0,37 / −0,309 / −2,55 | −0,35 / −0,222 / **−3,42** |
| mom_12_1 | −0,20 / −0,131 / −0,90 | 0,17 / 0,124 / 0,95 | −0,02 / −0,010 / −0,12 |
| meanrev_5 | 0,29 / 0,219 / 2,02 | −0,15 / −0,130 / −0,91 | 0,23 / 0,153 / 1,95 |

→ D70 = 0,36·EW + 0,50·sp500 en corrélation : **une part notable du SR vient du bêta marché**
(sp500 β 0,179, t 2,16 ; trend contraire β −0,222, t −3,42). T seul est le seul réellement market-neutral.

## 2. Robustesse à la phase de rebalancement

**D70, 20 phases k = 0..19 (rebalancements `dates[k::20]`)** — SR net par phase :

| min | p25 | médiane | moyenne | p75 | max | std | phases > 0 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0,476 | 0,688 | 0,748 | 0,769 | 0,838 | **1,184** | 0,153 | 20/20 |

→ **le SR 1,184 titré est la meilleure des 20 phases (k=0)** ; la médiane est 0,748, la moyenne 0,769
(std 0,153). Le chiffre honnête est ~0,75–0,77.

**Portefeuille tranché 1/20 par jour** (20 tranches chevauchantes, coûts sur turnover quotidien réel,
P&L quotidien, 2 579 jours du 2017-01-27 au 2026-12-17) :

| SR net | ann_ret | ann_vol | maxDD | Calmar | turnover/jour | swap S1 / S2 / S3 |
|---:|---:|---:|---:|---:|---:|---|
| **0,717** | 4,6 % | 6,5 % | −12,1 % | 0,38 | 0,063 | 0,489 / 0,369 / 0,198 |

→ cohérent avec la moyenne des phases (~0,77) : **le SR « réellement réplicable » de D70 est ~0,7–0,8**,
pas 1,18. (Exposition brute moyenne 0,984, nette 0.)

## 3. Ablations de construction de portefeuille (D70, 0 entraînement)

| variante | `::20` SR | `::20` α t | `::20` β | `::20` S2 | `tranché` SR | `tranché` ann_ret | `tranché` mdd | `tranché` S2 | `tranché` turnover/j |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **D70 baseline** (q=0,15, invvol) | **1,184** | 3,18 | 0,215 | 0,814 | 0,717 | 4,6 % | −12,1 % | 0,369 | 0,063 |
| beta_neutral | 0,336 | 2,07 | −0,172 | 0,062 | **0,839** | 3,4 % | −5,6 % | 0,459 | 0,077 |
| class_neutral (k par classe) | 0,386 | 1,40 | 0,045 | 0,067 | 0,369 | 2,3 % | −10,5 % | 0,011 | 0,077 |
| q = 0,20 | 1,058 | 3,03 | 0,304 | 0,664 | 0,656 | 3,9 % | −13,9 % | 0,305 | 0,056 |
| q = 0,25 | 0,914 | 2,74 | 0,330 | 0,514 | 0,623 | 3,6 % | −13,3 % | 0,273 | 0,052 |
| pénalité spread λ = 0,5 | 0,832 | 4,15 | 0,184 | 0,491 | 0,626 | 4,0 % | −11,1 % | 0,273 | 0,063 |
| pénalité spread λ = 1,0 | 0,562 | 2,78 | 0,132 | 0,206 | 0,514 | 3,3 % | −10,1 % | 0,150 | 0,064 |

Lecture : en `::20` **aucune** ablation ne bat le D70 baseline ; en `tranché` le **beta_neutral**
(0,839) dépasse le baseline (0,717) mais son `::20` s'effondre à 0,336 — instabilité de phase
extrême → à traiter comme non concluant (à revérifier). class_neutral, q ↑, pénalité spread : tous
dégradent. **Conclusion Chantier 0 : le SR 1,184 est un pic de phase ; la performance robuste de
D70 est SR ≈ 0,72–0,77 ; la composante S porte le pari index-long/fx-short et un bêta marché (0,447).**
