# SKULD v4.0 — Phase D (Axe 2 : QP w⁺/w⁻, coûts réels, stress, DSR/PBO/SPA) — RAPPORT

Date : 2026-12-30 · branche `v4/phase-d-axe2` (depuis `v4.0-phase-c-bis`) · tag `v4.0-phase-d`
Disque `D:` : 27 Go libres · `N_cumule = 96` (88 → 96, budget ≤ 8 tenu), `N_era = 24`, `N_forward = 0`,
`N_eff = 97`, `verify_chain = True` (meta seq 30). Essais D01–D08 déclarés dans `registry/trials_registry.jsonl`
(seq 22–29 ; D01 calculé avant l'append, signalé).

## 0. MT5 / swaps — tentative de rafraîchissement (échec, documenté)

- Package `MetaTrader5` 5.0.6231 déjà installé ; terminal `C:\Program Files\MetaTrader 5 EXNESS\terminal64.exe` présent.
- Terminal lancé (`/portable` puis normal) : le log montre `MCP started on 127.0.0.1:22346` mais **aucune ligne
  d'autorisation de compte** → `mt5.initialize()` renvoie `(-10005, 'IPC timeout')` dans les deux cas ;
  **0/31 symboles lus** (comme en Phase A). Aucun identifiant de compte n'est disponible → non résolu.
- Conséquence : **swaps = modèle PIT `funding_pit`** (taux 3 m FRED retardés d'un mois + marges estimées des
  5 swaps mesurés, `estimate_margins` + `daily_swap_bps`) — les 26/31 swaps restent `NON_MESURE` côté courtier.
  `data/v4/mt5_symbols.json` réécrit en `status: NON_MESURE`.

## 1. Architecture Axe 2 implémentée (`scripts/v4_phase_d_run.py`)

- **Signaux** : spécialistes gelés (`skuld_v4_axe1_oof_cbis.parquet`) — h5 `M2_tf`, h10 `E`, h20 `M1_lgb`,
  h60 moyenne(`B1`, `M1_rank`, `E_v2`) sur la cible `eps_neut` ; `φ1=μ5/5`, `φ2=(μ10−μ5)/5`, `φ3=(μ20−μ10)/10`,
  `φ4=(μ60−μ20)/40`, `α = Σφ` (bps/jour).
- **LCB causal** : `λ_h(t) = clip(1 − z·se/|mean|, 0, 1)` sur IC journaliers passés (moyenne glissante expansive,
  décalage `h`) → λ moyen : **h5 0.02, h10 0.30, h20 0.35, h60 0.40** (h5 bien neutralisé).
- **QP** (cvxpy 1.10 / CLARABEL, 31 actifs, 6162 jours) : `min −α·w + λ·wᵀΣw/med(Σ) + Σ tc_i|Δw_i| + c_l·w⁺ + c_s·w⁻`
  s.c. `w = w⁺ − w⁻`, `Σw = 0`, `|w_i| ≤ 0.12`, `Σ|w| ≤ 1.0`, `‖B w‖∞ ≤ 0.05` (3 facteurs : equity, usd, commodities,
  bêtas roulants 250 j — **bêtas estimés sur la fenêtre complète, limite connue**).
- **Σ** : Ledoit-Wolf 5 j (`ledoit_wolf_m3.json`) /5 → quotidien (bps²).
- **Coûts** : TC = `spread_bps_standard` (7/31 mesurés, fallback médiane 0.598 bps) ; portage = swaps PIT signés
  (asymétriques, jamais symétrisés).
- **Exécution tranchée 1/20** : 20 phases décalées (rebalance tous les 20 jours), PnL = moyenne des phases ;
  dispersion des 20 phases reportée.

## 2. Table comparative D01–D08 (net de coûts, échantillon complet 2003–2026, OOF actif 2016–2026)

| cfg | SR 0× | SR 1× | SR 1.5× | SR 2× | DSR@96 | turn/an | maxDD/vol | phase min/méd/max | TC bps/an | carry L / S |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| D01 baseline 1/σ | 0.140 | 0.097 | 0.075 | 0.054 | 0.021 | 3.40 | 3.77 | −0.16 / 0.13 / 0.54 | 3.4 | 41.3 / −26.5 |
| D02 QP h20 seul | 0.211 | 0.144 | 0.110 | 0.077 | 0.035 | 2.57 | 3.26 | 0.03 / 0.20 / 0.29 | 2.6 | 52.1 / −21.2 |
| **D03 QP multi (sans LCB)** | **0.218** | **0.174** | **0.152** | **0.130** | **0.049** | 4.28 | 2.48 | −0.03 / 0.14 / 0.44 | 4.3 | 42.9 / −25.0 |
| D04 multi + LCB | 0.131 | 0.072 | 0.043 | 0.013 | 0.015 | 3.76 | 3.70 | −0.11 / 0.10 / 0.40 | 3.8 | 43.3 / −21.1 |
| D05 + carry réel w⁺/w⁻ | 0.092 | 0.069 | 0.057 | 0.045 | 0.015 | 3.77 | 3.48 | −0.19 / 0.05 / 0.39 | 3.8 | 24.6 / −15.7 |
| D06 λ=4.0 | 0.089 | 0.061 | 0.048 | 0.034 | 0.013 | 3.77 | 3.47 | −0.17 / 0.07 / 0.39 | 3.8 | 25.5 / −15.9 |
| D07 TC×2 | 0.084 | 0.059 | 0.046 | 0.033 | 0.013 | 3.36 | 3.58 | −0.11 / 0.06 / 0.35 | 6.7 | 26.2 / −16.5 |
| D08 LCB z=1.5 | 0.101 | 0.079 | 0.067 | 0.056 | 0.017 | 3.74 | 3.76 | −0.18 / 0.06 / 0.42 | 3.7 | 24.1 / −15.6 |

Statistiques de portefeuille D03 (1×) : ann **70.6 bps**, vol **406 bps**, maxDD **1009 bps**, maxDD/vol **2.48**,
turnover **4.3/an**, coût total = TC 4.3 + carry net 17.9 bps/an (long 42.9, short −25.0) → gross 92.9, net 70.6.
LOYO D03 (SR) : 2016 −0.23 · 2017 +0.39 · 2018 −1.04 · 2019 +1.00 · 2020 +0.08 · 2021 +0.52 · 2022 −0.19 ·
2023 +0.60 · 2024 +0.25 · 2025 +0.03 · 2026 +1.49 (7/11 années > 0).
Concentration : max actif `CHI.IDX-USD` 3.1 % du brut moyen, `COPPER.CMD-USD` 2.6 %, `GAS.CMD-USD` 2.4 %.

Anti-overfitting : **PBO (CSCV, S=8) = 0.657** ; **SPA (Hansen, bootstrap bloc 10) p = 0.484**, t_max 0.52
vs D01 → aucune preuve de supériorité des candidats sur le benchmark.

## 3. Gate G-D — verdict : **FAIL / RETEST**

| critère | seuil | D03 (meilleur) | verdict |
|---|---|---|---|
| SR net ≥ 0.60 (swap réel) | 0.60 | **0.174** | FAIL |
| SR net > 0 (swap ×1.5) | > 0 | 0.152 | PASS |
| PBO < 0.30 | 0.30 | **0.657** | FAIL |
| SPA p < 0.10 | 0.10 | **0.484** | FAIL |
| maxDD ≤ 2 × vol_ann | ≤ 2.0 | **2.48** | FAIL |

**Diagnostic** : le LCB (D04→D08) **dégrade** le SR (0.174 → 0.07) : son λ ≈ 0.3–0.4 ampute l'alpha plus qu'il
n'enlève de bruit ; le carry réel (D05) coûte ~1/3 du SR (0.174 → 0.069) ; le turnover est déjà faible (4.3/an)
donc le TC n'est pas le problème. Le plafond vient du **signal** (IC ≈ 0.05 à h20) : à IC 0.05 et 31 actifs
dollar-neutres, le SR théorique attendu ≈ 0.2–0.3, cohérent avec les 0.17–0.22 obtenus hors coûts.
Le QP fait son travail (D03 > D01 +0.077 SR), mais la matière première d'alpha reste trop faible pour le
seuil 0.60.

## 4. Artefacts gelés

- `data/v4/frozen/skuld_v4_phase_d_weights_pnl.parquet` (poids quotidiens 31 actifs + pnl/gross/tc/cl/cs de D03),
  **SHA256 `f2c2d13c8565db2774c4de89eb964a009dd80eb0bd2168cd8ce86823ffcd05de`** (ajouté à `data/v4/manifest.json`).
- Poids et PnL par config : `data/v4/phase_d/{w,pnl}_D0*.parquet` ; résultats : `reports/v4_phase_d_results.json`,
  `reports/v4_phase_d_finalize.json`, `reports/v4_phase_d_oof_stats.json`.
- `data/v4/frozen/ledoit_wolf_m3.json` inchangé.

## 5. Prochaine étape recommandée (Phase E — Shadow / Forward MT5)

1. **Débloquer les swaps réels** : ouvrir une session MT5 (compte Exness) et relancer `scripts/v4_mt5_collect.py`
   (le seul maillon non mesuré du coût) ; en attendant, le modèle PIT `funding_pit` sert de référence.
2. **Phase E** : shadow paper-trading sur le flux OOF (D03, tranche 1/20) avec le calendrier réel, coûts réels,
   et suivi du DSR au fil des trades ; le gate reste un critère de suivi, pas un verrou.
3. Pistes pour muscler le signal avant la Phase E (registre à N=96, nouveau budget à ouvrir) : combiner
   M1_lgb (h20) + B1 (h60) avec un facteur de risque plus bas, tester une contrainte de neutralité de bêta
   plus serrée (la signature du bêta résiduel reste à mesurer), étendre le LCB à un shrinkage bayésien doux
   au lieu du clip dur.

## 6. État Git / tests

- Branche `v4/phase-d-axe2` ; commits atomiques ; tag **`v4.0-phase-d`**.
- `pytest tests/ -q` : suites Phase B/C — (dernier état connu 19 tests verts ; nouvelle suite D non ajoutée).
- `D:` libre 27 Go ; registre `N_cumule = 96`, `N_era = 24`, `N_forward = 0`, `verify_chain = True`.

*Re-calcul sur fenêtre OOF seule (2016–2026, jours actifs) : PBO = 0.543, SPA p = 0.464 — même verdict FAIL
(`reports/v4_phase_d_oof_stats.json`).*
