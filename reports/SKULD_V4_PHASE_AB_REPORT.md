# SKULD v4.0 — Rapport Phases A & B (audit forensique, coûts MT5, double univers & pipeline TS/CS/Contexte)

Date : 2026-12-29 · branche `v4/phase-a-b` · tags `v3-final` (avant), `v4.0-phase-a`, `v4.0-phase-b`
**0 essai consommé** : `N_cumule = 72`, `N_eff = 73` (borne T71b), `N_era = 0`, `N_forward = 0`.
Provenance des chiffres : `VERIFIE` (calculé dans cette session), `HERITE` (v3), `HYPOTHESE`, `NON_MESURE`.

---

## 1. Résumé exécutif — GO / FIX / PIVOT

### Phase A

| point | verdict | raison courte |
|---|---|---|
| Registre `trials_registry.jsonl` | **GO** | chaîne de hachage vérifiée (`verify().ok`), 3 entrées meta, `N_cumule=72`, `N_eff=73`, T71b enregistré `legacy_exploratory_unregistered` |
| **D1** `USA30` pip 1.0 | **FIX corrigé** | swap long `−0,2117 → −2,1165 bps/j` (`−7,725 %/an`), aligné sur USA500/USATECH |
| **USA500** contradiction | **FIX documenté** | `$0.28/lot` (0,383 bps) ≠ `0,40–0,50 pt` (0,616 bps) → `$/lot` retenu, contradiction écrite dans `notes` |
| Collecteur MT5 | **GO code / NON_MESURE données** | `mt5.initialize()` → `(−10005, 'IPC timeout')` ; **0/31 mesuré**, 31/31 `NON_MESURE` (jamais 0) |
| Financement *point-in-time* | **GO** | taux 3 m par devise (FRED, retard 1 mois), marges calibrées sur 2026, `None` si NON_MESURE |
| **D5** anomalie `1,55×` `beta_neutral` | **GO — expliqué, pas un bug** | poids `∝ 1/β` clippés (18,1 % de gross sur `|β|≤0,1`), L1 quotidien 0,856 vs 0,567 → la moyenne 1/20 annule ce bruit → vol ÷ 37,5 %, rendement inchangé |
| **D6** lag `t+1, t+2` | **GO — impact faible** | D70 : 0,717 → 0,692 → 0,692 ; `beta_neutral` 0,839 → 0,800 → 0,778 |
| **D7** identité `cs_*` / `dow` / `month` | **GO — identité exacte après rang** | 15/15 paires : `Pr(x_f == x_cs_f) = 1,000`, `max|x−x_cs| = 0,0` ; `dow`/`month` variance intra-date = 0 |
| **D3** DSR sur tranché 1/20 | **VERDICT : gate non franchi** | `DSR@72` : D70 **0,453** (0,451 @73), β-neutral **0,605**, A1 0,285 ; après USA30 corrigé + swaps stressés : 0,184 / 0,230 ; PIT : 0,189 / 0,412 |

### Phase B

| point | verdict | raison courte |
|---|---|---|
| Univers v4 (`config/universe_v4.json`) | **GO** | 31 séries en 9 blocs (`energie` 3, `metal_industriel` 1, `fx_crosses` 6 projetées) ; Livre B : 14 futures, 3 actifs gelés (`ZB, ZW, KC`), `NON_MESURE` |
| Macro *vintage-safe* | **GO** | FRED 8 séries + Cboe 2 + dérivées, CFTC 8 marchés (mardi → dispo vendredi) ; `available_at_utc < t` strict ; 16 391 lignes 1962-01-02 → 2026-12-28 |
| Largeur effective | **GO** | `(Σλ)²/Σλ²` par année ; 2026 = **5,45** pour 31 actifs (ratio 0,176) ; base toutes dates 5,854 |
| Features TS / CS / Contexte | **GO** | 3 flux disjoints, 105 colonnes retenues (26 `ts_`, 26 `cs_`, 26 `csb_`, 27 `ctx_`), 0 doublon, 1 colinéaire retirée |
| Labels `H={5,10,20,60}` | **GO** | entrée `t+1`, `r_raw_bps`, `eps_neut_bps` (3 facteurs, β̂ 252 j strictement passé), `log_RV_h` ; 140 583 lignes, 0 doublon |
| Contrôles Q0 & `pytest` | **GO** | perturbation future `max_abs_diff = 0.0` (TS, CS, contexte, labels), `available_at` strict, 253 tests verts |
| Manifeste | **GO** | `data/v4/manifest.json` : 7 artefacts, SHA256 vérifiés par test |

---

## 2. Preuves chiffrées des audits (Phase A)

### D1 — `USA30` pip size et invariance

`swap long USA30 = −10,5 pips × pip 1.0 / 49 609,199 × 1e4 = −2,1165 bps/j = −7,725 %/an`
(avant correction : pip 0,1 → `−0,2117 bps/j = −0,773 %/an`). `data/exness_costs_dec2026.csv` (v3) non modifié ;
nouveau fichier `data/v4/exness_costs_v4.csv` (colonne `notes` : « D1 FIX: pip size 0.1 -> 1.0 … »).

| indice | swap long (bps/j) | annualisé |
|---|---:|---:|
| USA500.IDX-USD | −2,1777 | −7,949 %/an |
| USA30.IDX-USD | **−2,1165** | **−7,725 %/an** |
| USATECH.IDX-USD | −2,2943 | −8,374 %/an |

**Test d'invariance** : ratio max/min = 8,374 / 7,725 = **1,084 < 2** → PASS (`costs_v4.invariance_check`).
**USA500 (contradiction signalée)** : `$0.28/lot` all-in = 0,28 / 7 305,865 × 1e4 = **0,383 bps** vs `0,40–0,50 pt`
(0,45 pt médian) = **0,616 bps** → écart 0,233 bps. Le `$/lot` est retenu ; l'alternative est écrite dans `notes` et
dans le rapport (rien n'est tranché sans relevé MT5).

### D3 — DSR recalculés sur la métrique officielle (`tranché 1/20`), N = 72 et `N_eff = 73`

| portefeuille | coûts | SR | ann_ret | maxDD | DSR@72 | DSR@73 | swap moyen |
|---|---|---:|---:|---:|---:|---:|---:|
| **A1** | proxy (officiel) | 0,577 | 2,97 % | −11,6 % | **0,285** | 0,283 | 0 |
| A1 | Exness Std swap-free | 0,588 | 3,03 % | −11,5 % | — | — | 0 |
| A1 | Exness Raw swap-free | 0,586 | 3,02 % | −11,5 % | — | — | 0 |
| A1 | stress `−3 %/an` + USA30 fixé | **−0,007** | −0,2 % | −21,6 % | 0,007 | 0,007 | 1,256 bps/j |
| A1 | financement PIT | 0,048 | 0,1 % | −19,0 % | 0,012 | 0,012 | 1,140 bps/j |
| **D70** | proxy (officiel) | 0,717 | 4,56 % | −12,1 % | **0,453** | 0,451 | 0 |
| D70 | Exness Std swap-free | 0,726 | 4,62 % | −12,0 % | — | — | 0 |
| D70 | Exness Raw swap-free | 0,724 | 4,61 % | −12,1 % | — | — | 0 |
| D70 | stress `−3 %/an` + USA30 fixé | **0,184** | 0,99 % | −18,3 % | 0,034 | 0,034 | 1,399 bps/j |
| D70 | financement PIT | 0,189 | 1,02 % | −17,0 % | 0,035 | 0,035 | 1,388 bps/j |
| **D70 beta_neutral** | proxy (officiel) | 0,839 | 3,42 % | −5,6 % | **0,605** | 0,603 | 0 |
| β-neutral | Exness Std swap-free | 0,853 | 3,47 % | −5,6 % | — | — | 0 |
| β-neutral | Exness Raw swap-free | 0,852 | 3,45 % | −5,6 % | — | — | 0 |
| β-neutral | stress `−3 %/an` + USA30 fixé | **0,230** | 0,92 % | −8,2 % | 0,048 | 0,047 | 1,013 bps/j |
| β-neutral | financement PIT | **0,412** | 1,62 % | −7,7 % | 0,139 | 0,138 | 0,718 bps/j |

Lecture : le DSR sur la métrique officielle **s'effondre** (le 0,920@71 v3 était calculé sur `roll20 k=0`).
Aucun portefeuille n'approche 0,95. Le financement PIT (taux réels 2017-2026 + marge 2026) confirme le stress :
D70 0,189 / 1,388 bps/j ≈ stress 1,399 bps/j (contrôle de cohérence OK).

### D5 — origine du `1,55×` de `beta_neutral`

| portefeuille | SR moyen 20 phases (`::20`) | SR tranché 1/20 | ratio | ratio ann | ratio vol | exposition (phase → tranché) | écart μ (pp/an) |
|---|---:|---:|---:|---:|---:|---:|---:|
| A1 | 0,536 | 0,577 | 1,076 | 0,966 | 0,912 | 1,000 → 0,961 | −0,12 |
| D70 | 0,769 | 0,717 | 0,932 | 0,965 | 1,030 | 1,000 → 0,984 | −0,15 |
| **D70 beta_neutral** | 0,540 | 0,839 | **1,555** | 1,029 | **0,625** | 0,996 → 0,817 | −0,04 |

Mécanisme (`d5._mechanism`) : en mode `beta_neutral`, le poids `w ∝ score / β` avec `|β|` clippé à 0,1 →
18,1 % du gross repose sur des β clippés (`|β| ≤ 0,1001`), `|β|` moyen pondéré 0,602, et le **changement L1
quotidien des poids est 0,856 vs 0,567** en mode base (+51 %). La moyenne glissante 1/20 des poids (le tranché)
**moyenne ce bruit de poids** : la volatilité baisse de 37,5 % (ratio vol 0,625) **sans changer le rendement**
(ratio ann 1,029) → SR ×1,55. Ce n'est pas un bug : c'est la métrique `::20` (une seule cohorte) qui pénalise
`beta_neutral`. Réconciliation PnL : écart de μ ≤ 0,15 pp/an (turnover/exposition), cohérent.

### D6 — lag d'exécution `t+1` / `t+2` (prédictions OOF existantes, zéro réentraînement)

| portefeuille | lag 0 (net / brut) | lag 1 | lag 2 |
|---|---|---|---:|
| A1 | 0,577 / 0,657 | 0,577 / 0,657 | 0,603 / 0,683 |
| D70 | 0,717 / 0,775 | 0,692 / 0,750 | 0,692 / 0,750 |
| D70 beta_neutral | 0,839 / 0,949 | 0,800 / 0,908 | 0,778 / 0,884 |

Un jour de retard coûte ~0,03 de SR à D70 (0,025 à beta_neutral) : **l'edge n'est pas un artefact de
l'exécution à `t`** ; l'exécution à `t+1` laisse le candidat viable (D70 0,692).

### D7 — identité `cs_*` et `dow`/`month`

- 15 paires `(feature, cs_feature)` : **après rang** `Pr(x_f == x_cs_f) = 1,000` pour les 15, `max|x_f − x_cs_f| = 0,0`,
  corrélation 1,0 → les `cs_*` de rang sont, une fois le rang appliqué, **exactement identiques** à leur feature d'origine
  (les doublons de la matrice 54 v3). Avant rang : `Pr(equal)` max 1,28e-4, corrélation min 0,508.
- `dow` / `month` : variance intra-date = 0 (brut et rangé) → après rang ils sont **constants par date** (aucune
  information cross-sectionnelle), leur retrait ne coûte donc rien ; ils restent hors flux de rang en v4.

---

## 3. État de la collecte MT5 et du financement point-in-time

- **Collecteur** `src/skuld_v4/mt5_collector.py` (`symbol_info` : `swap_long`, `swap_short`, `swap_mode`,
  `swap_rollover3days`, `point`, `contract_size`, `bid`, `ask`, devise) + test d'invariance (indices USD : ratio
  max/min < 3, sinon flag) + `swap_bps_day(swap_value, swap_mode, point, price)`.
- **Run réel** `scripts/v4_mt5_collect.py` : `mt5.initialize() => (−10005, 'IPC timeout')` (terminal MT5 absent /
  fermé sur la machine) → **`status: NON_MESURE`, 0/31 actifs mesurés**, chaque ligne porte `source: NON_MESURE`
  (jamais 0). Fichier : `data/v4/mt5_symbols.json` (31 lignes vides, horodaté 2026-12-29T17:18:48Z).
- **Tests unitaires** : `tests/test_v4_mt5_collector.py` — 6 tests verts sur fixtures (conversion points→bps,
  invariance qui attrape un bug ×10, mode swap, fallback). **Commande exacte à lancer terminal MT5 ouvert** :
  `D:/SKULD/.venv/Scripts/python.exe scripts/v4_mt5_collect.py`.
- **Financement PIT** `src/skuld_v4/funding_pit.py` : `r_ref(t)` = taux interbancaire 3 m de la devise
  (`IR3TIB01{US,EZ,JP,GB,AU,CA,CH,NZ}M156N`, valeur du mois M disponible au 1er du mois M+1), structure
  indices/énergie `f_L = r_ref + m_L`, `f_S = −r_ref + m_S`, FX `f_L = (r_quote − r_base) + m_L`.
  Marges calibrées sur 2026 (`m_L_pct`) : USA500 3,759 · USA30 3,535 · USATECH 4,184 · USD-JPY 2,337 (m_S 1,545) ·
  EUR-USD `None` · XAU-USD `None` (reste NON_MESURE). Triple swap exact par symbole (vendredi indices, mercredi
  FX/métaux) ; champ `dividend_adj` présent mais NON_MESURE.

---

## 4. Largeur effective, Livre B et sources macro

### Largeur effective `(Σλ)²/Σλ²` (Livre A, 31 séries, rendements log journaliers)

| année | actifs | breadth | ratio / n | | année | actifs | breadth | ratio / n |
|---|---:|---:|---:|---|---|---:|---:|---:|
| 2003 | 11 | 3,78 | 0,34 | | 2015 | 28 | 5,48 | 0,20 |
| 2004 | 12 | 3,68 | 0,31 | | 2016 | 28 | 4,41 | 0,16 |
| 2005 | 12 | 4,33 | 0,36 | | 2017 | 29 | 7,30 | 0,25 |
| 2006 | 13 | 4,55 | 0,35 | | 2018 | 30 | 5,09 | 0,17 |
| 2007 | 13 | 3,68 | 0,28 | | 2019 | 30 | 4,81 | 0,16 |
| 2008 | 13 | 2,93 | 0,23 | | 2020 | 30 | 4,11 | 0,14 |
| 2009 | 13 | 3,42 | 0,26 | | 2021 | 31 | 5,13 | 0,17 |
| 2010 | 13 | 3,92 | 0,30 | | 2022 | 31 | 4,80 | 0,15 |
| 2011 | 15 | 4,06 | 0,27 | | 2023 | 31 | 6,31 | 0,20 |
| 2012 | 26 | 4,12 | 0,16 | | 2024 | 31 | 6,60 | 0,21 |
| 2013 | 27 | 5,87 | 0,22 | | 2025 | 31 | 5,73 | 0,18 |
| 2014 | 28 | 5,94 | 0,21 | | 2026 | 31 | 5,45 | 0,18 |

Base toutes dates (31 actifs) : **5,854**. Le panneau de 31 séries se comporte comme **~5 à 6 paris
indépendants** (ratio 0,14–0,25), pas 31.

**Apport marginal** (Δ breadth en ajoutant la colonne aux 31 rendements) :
- macro : `d_slope_10y_2y` **+0,332** · `d_DFII10` +0,302 · `d_DGS2` +0,274 · `d_DGS10` +0,255 ·
  `d_DTWEXBGS` +0,125 · `d_BAMLH0A0HYM2` +0,116 · `d_vix_term_structure` +0,098 ·
  `d_VIX3M` **−0,119** · `d_VIXCLS` **−0,112** ;
- blocs agrégés : `block_energie` **+0,166** · `block_metal_precieux` +0,090 · `block_metal_industriel` +0,071 ·
  `block_fx_usd_majors` −0,015 · `block_fx_crosses` −0,128 · `block_eq_apac` −0,194 · `block_eq_us` −0,261 ·
  `block_eq_eu` −0,260.
→ les taux (pente, réel, 2Y/10Y) et l'énergie apportent de la dimension ; les indices US/EU en sont déjà le cœur
(les ajouter ne fait que dupliquer).

### Livre B (futures symétriques) — état `NON_MESURE`

Schéma + bloc `symbols` : MES, MNQ, MGC, 6E, 6J, **ZT, ZF, ZN, ZB**, ZC, ZS, ZW, KC, SB ; blocs `rates_short`,
`rates_mid`, `rates_10y`, `rates_long`, `grains`, `softs` ; **actifs gelés** `frozen_holdout_assets = [ZB, ZW, KC]`
(à ne jamais utiliser pour la sélection) ; `data_requirement` : `DATABENTO_API_KEY` + adaptateur (date-visée, roll
calendaire, fill non back-adjusté). Aucune donnée chargée (pas de clé) — reste NON_MESURE.

### Macro `vintage-safe` (récupérée et horodatée)

- FRED : DGS2 (12 638 obs), DGS5 (16 230), DGS10 (16 230), DGS30 (12 460), DFII10 (5 999), DTWEXBGS (5 259),
  BAMLH0A0HYM2 (784), VIXCLS (9 347) — dernier point 2026-12-24/28.
- Cboe : VIXCLS_CBOE (9 346), VIX3M (4 345). Dérivées : `slope_10y_2y`, `vix_term_structure`.
- CFTC hebdo : 6 687 lignes, 8 marchés (S&P 500, USD index, EUR, JPY, GBP, GOLD, SILVER, WTI), `report_date`
  mardi, `available_at_utc` vendredi.
- Table `macro_available_at.parquet` : date de disponibilité par série ; règle `available_at_utc < t` strict
  (testée).

---

## 5. Conformité Q0 & `pytest`

| contrôle | résultat |
|---|---|
| perturbation future TS/CS (`max_abs_diff`) | **0.0** — PASS |
| perturbation future Contexte (`max_abs_diff`) | **0.0** — PASS |
| labels sans look-ahead (entrée `t+1`) | **0.0** — PASS (et entrée `t` diffère : vérifié) |
| `available_at_utc < t` strict | PASS (`test_asof_align_strict`, `test_context_available_at_*`) |
| NaT → série masquée (NaN, jamais 0) | PASS |
| doublons `(ts, code)` | features **0**, labels **0** — PASS |
| flux disjoints | 105 colonnes : 26 `ts_`, 26 `cs_`, 26 `csb_`, 27 `ctx_` + `ctx_staleness_days` — PASS |
| zéro rang de rang | aucun `cs_cs_` — PASS |
| colinéarité `|ρ| ≥ 0,95` | 1 colonne retirée : `ts_garman_klass_20` ≈ `ts_parkinson_20` (ρ = 0,986) ; 105 gardées |
| horizons `H = {5, 10, 20, 60}` | `r_raw_bps_h`, `eps_neut_bps_h`, `log_rv_h` — PASS |
| purge 60 / embargo 312 | splits : f0 2016-05-02→2018-06-15 · f1 2018-06-18→2020-07-31 · f2 2020-08-03→2022-09-19 · f3 2022-09-20→2024-11-04 · f4 2024-11-05→2026-12-18 (train_end ≤ test_start − 61, embargo 312) — PASS |
| manifeste + SHA256 | 7 artefacts, hash recalculés par test — PASS |
| cohérence OHLC (barres 1d EUR-USD) | PASS |
| `pytest tests -q` | **253 tests collectés, 100 % PASS** (23 fichiers, dont `test_v4_phase_a.py` 7, `test_v4_phase_b.py` 14, `test_v4_mt5_collector.py` 6) |

Couverture (part de NaN) des colonnes contexte les plus trouées : `ctx_hy_chg5` 0,832 · `ctx_hy_spread` 0,831 ·
`ctx_cftc_usd_index` 0,723 · `ctx_cftc_*` 0,393 (début des séries) — attendu, pas de remplissage.

---

## 6. Journal Git (`v3-final..HEAD`)

```
3202a7c test(qc): add phase B causality, as-of and Q0 test suite
af9ac8b feat(panel): build v4 features/labels artifacts with QC and sha256 manifest
2527a4d feat(breadth): add effective breadth diagnostic ((sum lambda)^2 / sum lambda^2)
b4a53a7 feat(labels): add multi-horizon labels H={5,10,20,60} with t+1 entry and purge/embargo splits
bb4aa39 feat(features): build disjoint TS, CS and Context as-of pipelines
d54aa9d test(audit): add phase A test suite (registry, costs, funding PIT, audits)
e101bdd feat(universe): add v4 universe config (factor blocks, book B schema, frozen holdout)
d287439 feat(audit): add phase A audits D3/D5/D6/D7 (tranched DSR, beta_neutral, lag, cs_*)
017d3a4 chore(heartbeat): add append-only heartbeat helper with immediate flush
357eb93 feat(funding): add point-in-time funding model (rates + calibrated margins)
333dd37 feat(macro): add point-in-time macro ingest (FRED, Cboe VIX, CFTC weekly)
c45f00d feat(mt5): add symbol_info collector with unit-invariant check
f7e1e26 fix(costs): set US30 pip size to 1.0 in Exness v4 cost table
0b23c70 chore(registry): initialize append-only v4 trials_registry at N_cumule=72
41a68f0 docs(architecture): add SKULD v4.0 fused architecture specification
```
(+ `docs(report): publish SKULD v4 Phase A-B audit and readiness report` = commit du présent rapport)

Tags : `v3-final` (état v3, N=72) · `v4.0-phase-a` · `v4.0-phase-b`.
`git status` : propre. Espace disque `D:` restant : **29 G** (118 G utilisés / 147 G).
Fichiers générés non commités (`.gitignore` = `data/`) : `data/v4/features_v4.parquet` (42,9 Mo),
`labels_v4.parquet` (14,0 Mo), `macro/*.parquet` — couverts par SHA256 dans `data/v4/manifest.json` (commité).

---

## 7. Compteurs

| compteur | valeur |
|---|---:|
| `N_cumule` | **72** |
| `N_eff` (borne conservatrice, T71b) | **73** |
| `N_era` | **0** |
| `N_forward` | **0** |
| essais consommés par cette session | **0** |

Registre vérifié : `registry.verify() → ok`, 3 entrées (init, note T71b, note Phase A).
