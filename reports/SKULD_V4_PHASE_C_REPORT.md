# SKULD v4.0 — Phase C (Axe 1 probabiliste multi-horizons) : rapport

Date : 2026-12-29 · branche `v4/phase-c` (depuis `v4.0-phase-b`) · tag `v4.0-phase-c`
Budget : **9 essais déclarés (C01–C09)** dans `registry/trials_registry.jsonl` (append-only, hash chain) avant exécution
→ `N_cumule = 81` (plafond 88), `N_era = 9` (plafond 16), `N_forward = 0`.
Tout chiffre ci-dessous est `VERIFIE` (sorties de cette session) sauf mention `NON_MESURE`.

## 1. Verdict exécutif — Gate `G-C` : **FIX** (pas GO)

| critère G-C | résultat | verdict |
|---|---|---|
| `IC_neutre ≥ 0.034` et `t_DK ≥ 2.0` | **M1_lgb h=20 eps_neut : IC 0.0596, t_NW 2.62, t_DK 2.16** (h20 seulement) | **PASS** (1 horizon) |
| `ΔIC` apparié vs A1 v3 (0.0344) | +0.0252 (M1_lgb) ; E +0.0195 | **PASS** |
| `CRPS` bat `B0` (IC95 excluant 0) | **FAIL** : B0 158.6 vs meilleur modèle 167.4 (E), 168.0 (M2), 168.2 (B1) | FAIL |
| `E[r²/σ̂²] ∈ [0.9, 1.1]` | **FAIL** : 0.41 (cible eps_neut), 0.78–0.81 (cible r_raw) | FAIL |
| `R²_sp500 ≤ 0.10` (cible neutre) | M1 0.000, E 0.006, M2 0.001 | **PASS** |
| `LOYO` majoritairement > 0 | M1 9/11 années (sans 2020 : 0.065) ; E 9/11 ; B1 9/11 ; M2 7/11 | **PASS** |

**Diagnostic franc** : le signal transversal est là (IC ≈ 0.05–0.06 à h=20 sur `eps_neut`, ~2.6–2.9 ans
t-statistique, 9/11 années positives), mais **la distribution paramétrique t(μ, σ̂, ν=5) détériore le CRPS
par rapport à μ=0** parce que μ est mal dosé (amplitude trop forte, calibration k_cs instable) et parce que
**σ̂ HAR est mal calibré hors échantillon (0.41–0.81 au lieu de 1)**. Le gain de CRPS exigé par G-C viendra de σ̂
(M3 LGB log-RV + Ledoit-Wolf) plus que de μ.

## 2. Ablation `TS` / `CS` / `TS+CS+Contexte` (h=20, `eps_neut`, ridge B1)

| jeu de features | IC | t_NW |
|---|---:|---:|
| `TS` seul (25) | **−0.0164** | −0.63 |
| `CS + CSB` seuls (52) | 0.0407 | 0.19 |
| `TS + CS + Contexte` (105) + one-hot bloc/code | **0.0495** | 1.82 |

→ le signal vient du **cross-section (rangs)**, le TS seul est négatif, le contexte (macro as-of, HMM) ajoute
~0.01 d'IC sans être nécessaire (B2 = B1 + HMM : 0.0484, pas mieux que B1).

## 3. Modèles × horizons (`H = {5, 10, 20, 60}`), cible `eps_neut` (h=20 en détail)

| modèle | IC h20 | t_NW | t_DK | β_sp500 | R²_sp500 | CRPS h20 | cov80 | r2σ | IC h5 | IC h10 | IC h60 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 (μ=0, t σ_HAR) | — | — | — | — | — | **158.6** | 0.94 | 0.41 | — | — | — |
| B1 (ridge EB) | 0.0495 | 1.82 | −0.08 | −0.078 | 0.011 | 168.2 | 0.928 | 0.41 | −0.0183 | 0.0091 | 0.0793 |
| B2 (+ HMM 2 états) | 0.0484 | 1.78 | −0.20 | −0.082 | 0.012 | 168.5 | 0.928 | 0.41 | −0.0182 | 0.0093 | 0.0799 |
| M1_lgb (huber, 2 seeds) | **0.0596** | **2.62** | **2.16** | 0.014 | 0.000 | 169.2 | 0.924 | 0.41 | −0.0201 | 0.0191 | −0.0126 |
| M2_tf (Panel TF, AMP fp16) | 0.0323 | 1.60 | 1.79 | −0.017 | 0.001 | 168.0 | 0.928 | 0.41 | 0.0048 | 0.0259 | 0.0203 |
| **E (stacking OOF)** | 0.0539 | 2.25 | 1.92 | −0.058 | 0.006 | 167.4 | 0.928 | 0.41 | −0.0084 | 0.0264 | 0.0526 |

## 4. M3 et CQR Mondrian

- **σ̂ (M3 partiel)** : `HAR` (log_rv_h sur lags + log_rv_5/20/60) avec **smearing de Duan** puis calibration
  train `E[r²/σ̂²]=1` ; hors échantillon le ratio tombe à **0.41** (eps_neut) et **0.78–0.81** (r_raw) →
  **encore hors de [0.9, 1.1]** → **M3 LGB log-RV et Ledoit-Wolf NON FAITS** (temps épuisé sur la Phase C ;
  laissés pour la reprise).
- **CQR Mondrian** (bloc × tercile σ, repli hiérarchique, délai `h`) sur E : couverture 80 % brute 0.869 →
  **CQR 0.823** (h20 eps), 0.855 → 0.805 (h60) ; largeur moyenne 742 bps (h20), 1149 bps (h60). Le CQR
  ramène la couverture près de la cible 0.80 mais ne sauve pas le CRPS.

## 5. LOYO (IC annuel, h=20 eps_neut)

| année | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 | sans 2020 | > 0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B1 | .126 | .025 | .112 | .048 | .046 | .068 | .002 | −.002 | .073 | .102 | −.059 | 0.050 | 9/11 |
| M1_lgb | −.023 | .060 | .079 | .014 | .009 | .194 | −.015 | .097 | .043 | .010 | .198 | **0.065** | 9/11 |
| M2_tf | −.018 | .096 | .054 | .051 | .062 | .054 | −.012 | −.043 | .059 | −.032 | .082 | 0.029 | 7/11 |
| E | −.001 | .081 | .050 | .039 | −.007 | .105 | .030 | .053 | .061 | .010 | .191 | 0.060 | 9/11 |

## 6. Causalité, artefacts, Git

- **`pytest tests/test_v4_phase_c.py`** (5 tests) : HMM **forward-only** — perturbation future → `max_abs_diff = 0.0` ;
  labels permutés → IC ≈ 0 ; `cs_scale`, CRPS, NW-t vérifiés. Les tests Phase B (perturbation future TS/CS/Contexte
  = 0.0) restent verts.
- **Bug corrigé en Phase C** (`fix(labels)` avant tout entraînement) : `eps_neut_bps` était en **unités log-rendement**
  (facteur 1e4 manquant → corr(raw, eps) = 0.999999) et les facteurs avaient 37 % de NaN (f_eq non ffillé) →
  `eps = r − β̂ᵀ F_h` maintenant × 1e4, facteurs sur grille ffilled (`fillna(0)` avant 2012) ; labels reconstruits,
  manifeste re-haché, `data_manifest_hash` des essais C01–C09 = manifeste **avant** ce fix (hérité, signalé).
- **OOF gelé** : `data/v4/frozen/skuld_v4_axe1_oof.parquet` (140 583 × 54), **SHA256 b008d42c3ec7494df2ab97b9c70b2660a9bff15ec00070c700e99405c9fffc6d**,
  ajouté à `data/v4/manifest.json`.
- **Fichiers** : `src/skuld_v4/phase_c_eval.py`, `phase_c_pipeline.py`, `scripts/v4_phase_c_run.py`, `v4_phase_c_m2.py`,
  `v4_phase_c_stack.py`, `v4_phase_c_evalrun.py`, `v4_phase_c_finalize.py`, `v4_phase_c_register.py`,
  `reports/v4_phase_c_metrics.json`, `v4_phase_c_loyo.json`, `v4_phase_c_cqr.json`, `v4_phase_c_finalize.json`.
- **Essais** : `C01` B0, `C02` B1, `C03` ablation, `C04` B2 HMM, `C05` M1_lgb, `C06` M3 (partiel), `C07` M2_tf,
  `C08` E stacking, `C09` CQR. Compteurs : `N_cumule 81`, `N_era 9`, `N_forward 0`, `N_eff 82`.
- Espace disque `D:` restant : 29 G.

## 7. Préparation de la Phase D (Axe 2)

1. **M3 d'abord** : LGB `log(RV_h)` + smearing → ramener `E[r²/σ̂²]` dans [0.9,1.1] ; Ledoit-Wolf (rendements 5 j
   comme proxy 2 j, faute de série 2 j dans le panneau scellé) → corriger le CRPS (cible : battre B0).
2. **Phase D** : sur les OOF gelés (E, M1_lgb h=20), construire l'optimiseur convexe `w⁺/w⁻` multi-périodes
   `φ1..φ4` (expo 5/10/20/60) avec contraintes de turnover et de bêta, coûts PIT (marges 2026 + taux 3 m),
   évaluation en **tranché 1/20** comme en Phase B.
3. **Règle zéro gel/abandon** : si M3 ne fait pas passer CRPS > B0 (IC95) ni `E[r²/σ²]` dans [0.9,1.1],
   ne pas empiler de modèles supplementaires : figer l'Axe 1 et documenter.
4. Budget restant Phase C : 7 essais (16 − 9) non consommés.
