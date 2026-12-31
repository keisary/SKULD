# SKULD v4.0 — Phase C-bis (C10–C16) — rapport PARTIEL (arrêt sur budget de contexte)

Branche `v4/phase-c-bis` (depuis `v4.0-phase-c`). Essais déclarés **C10–C16** (registry, seq 14–20).
**Exécutés : C10, C11. C12 (M1_lgb_clean) lancé en arrière-plan ; C13–C16 NON EXÉCUTÉS.**
Compteurs registre : `N_cumule = 81`, `N_era = 9` (pas encore incrémentés — à faire au moment de clore C12–C16).

## C10 — M3 : σ̂ = LightGBM log(RV_h) + smearing Duan + calibration train + Ledoit-Wolf

`E[r²/σ̂²]` hors échantillon (OOF, folds 2016–2026) — **σ̂_M3 est PIRE que σ̂_HAR** :

| h | HAR r_raw | HAR eps | M3 r_raw | M3 eps |
|---|---:|---:|---:|---:|
| 5 | 0.588 | 0.316 | 0.427 | 0.232 |
| 10 | 0.634 | 0.343 | 0.531 | 0.291 |
| 20 | 0.778 | 0.409 | 0.701 | 0.372 |
| 60 | 0.814 | 0.430 | 0.826 | 0.447 |

→ **M3 ne corrige pas la calibration** (ratio < 1 : les rendements h-jours ont une autocorrélation négative,
`(Σr)² < Σr²`). Le gate `E[r²/σ̂²] ∈ [0.9, 1.1]` reste **FAIL**.
Ledoit-Wolf (proxy rendements 5 j, 2 j absent) : `shrinkage ≈ 0.03`, matrice 31×31 et corr dans
`data/v4/frozen/ledoit_wolf_m3.json`.

## C11 — Calibration causale k_cs et ν, CRPS(t(μ_cal, σ_M3, ν)) vs B0(μ=0, σ_M3)

ν choisi par max log-vraisemblance sur le passé → **ν = 15** dans presque tous les cas (borne haute) ;
k_cs (shrinking) causal par fold. CRPS comparé sur les lignes appariées au même modèle (Δ = CRPS modèle − B0 ;
négatif = meilleur) :

| h / cible | B0 | B1 | M1_lgb | M2_tf | E |
|---|---:|---:|---:|---:|---:|
| 5 eps | 114.6 | +4.7 | +4.8 | +4.9 | +4.7 |
| 10 eps | 151.0 | +5.2 | +5.0 | +5.1 | +5.0 |
| 20 eps | (≈) | (B1 +6.2 sur r_raw) | *k_cs explosif* | (M2 + ~3) | (E +2.1 sur r_raw) |
| 60 eps | 306.9 | +19.5 | +6.4 | +6.7 | +9.9 |
| 60 r_raw | 399.1 | +2.9 | +68.5 | **−0.4** (CI [−0.2, +1.0]) | +5.7 |

→ **aucun modèle ne bat B0** (IC95 de Δ majoritairement > 0). Cause : σ̂_M3 pire + μ mal dosée ; ν→15.
Un cas instable : **k_cs (M1_lgb h=20 r_raw) a explosé** (CRPS ~1e22) — dénominateur de `Σ_t var_t(μ)` quasi nul
sur un fold ; à plafonner (k ∈ [0, 1]).

## État des essais

| essai | statut |
|---|---|
| C10 M3 | **fait** (report `reports/v4_phase_cbis_c10.json`) |
| C11 calibration μ/ν | **fait** (`reports/v4_phase_cbis_c11.json`) |
| C12 M1_lgb_clean (5 seeds, H=10/20/60, CS+CSB+ctx) | **lancé** (`out/v4_cbis_c12.log`), sortie `oof_M1_lgb_clean.parquet` |
| C13 M1_rank LambdaRank | **non exécuté** (script prêt : `scripts/v4_phase_cbis_m1.py rank`) |
| C14 M2_tf_v2 (gating contexte + loss IC) | **non exécuté** |
| C15 E_v2 horizon-specialist | **non exécuté** |
| C16 CQR final + gel `skuld_v4_axe1_oof_cbis.parquet` | **non exécuté** |

## Verdict Gate `G-C` : **FIX** (inchangé)

PASS : IC (M1_lgb h20 0.0596, t_NW 2.62, t_DK 2.16), ΔIC vs A1 (+0.0252), R²_sp500 ≤ 0.10, LOYO 9/11.
FAIL : CRPS vs B0 (C11 le confirme), E[r²/σ̂²] (C10 : HAR 0.41–0.81, M3 0.23–0.83).

## Prochaines actions (reprise)

1. Attendre C12, l'évaluer (IC, t_NW, t_DK, LOYO, R²_sp500) avec `v4_phase_c_evalrun.py`.
2. C13 (`python scripts/v4_phase_cbis_m1.py rank`), C14 (M2_tf_v2), C15 (E_v2 par horizon), C16 (CQR + gel OOF c-bis + manifeste).
3. Clore le registre : meta `N_cumule = 88`, `N_era = 16` (si les 7 essais sont exécutés), tag `v4.0-phase-c-bis`.
4. Plafonner `k_cs ∈ [0, 1]` avant toute ré-évaluation de CRPS.

## Addendum (reprise) — correctif σ̂_target + k_cs ∈ [0,1] (`scripts/v4_phase_cbis_fix.py`)

- **σ̂_target** (OLS HAR sur `log(y²+ε)`, smearing Duan, calibration train avec délai h) — `E[y²/σ̂²]` OOF :
  - `eps_neut` : h5 0.840 · h10 0.865 · **h20 0.907** · h60 0.881 (h20 dans [0.9,1.1], les autres proches) ;
  - `r_raw` : h5 0.611 · h10 0.649 · h20 0.800 · h60 0.866 (encore < 1).
- **C11 avec k_cs ∈ [0,1]** : plus de blow-up ; Δ CRPS (modèle − B0, IC95) reste ≥ 0 sauf
  **E h10 r_raw = −0.10 [−0.20,−0.01]** (significatif), E h5 r_raw −0.12 [−0.29,+0.08] (NS),
  M1_lgb h10 r_raw −0.11 [−0.42,+0.06] (NS). `h60 r_raw M1_lgb_clean` instable (+359).
- Sorties : `reports/v4_phase_cbis_fix.json`, `data/v4/phase_c/sigma_target_full.parquet`.
- Non exécutés : **C13 (M1_rank), C14 (M2_tf_v2), C15 (E_v2), C16 (CQR + gel c-bis)** ;
  registre : `N_cumule = 81`, `N_era = 9` (C10–C16 déclarés, C10/C11/C12 exécutés).

## Clôture Phase C-bis (C13–C16) — samedi 30/12

**Registre** : `N_cumule = 88`, `N_era = 16`, `N_forward = 0`, `N_eff = 89`, `verify_chain = True` (seq 21).
**Gel** : `data/v4/frozen/skuld_v4_axe1_oof_cbis.parquet` — SHA256 `c84cb5d623d6bd079652427fd965cb7ab36c190ea4784c99904c887093f19647` (manifest ajouté).

### IC `eps_neut` par modèle (OOF, folds 2016–2026)

| modèle | h=10 | h=20 | h=60 |
|---|---:|---:|---:|
| B1 (ridge EB) | 0.0091 | 0.0495 | **0.0793** |
| M1_lgb v1 | 0.0191 | **0.0596** (t_NW 2.62, t_DK 2.16) | −0.0126 |
| M1_lgb_clean (C12, sans TS) | −0.0015 | 0.0270 | −0.0166 |
| M1_rank (C13, LambdaRank) | 0.0180 | 0.0276 | 0.0509 |
| M2_tf v1 | **0.0259** | 0.0323 | 0.0203 |
| M2_tf_v2 (C14, gating + loss IC) | 0.0031 | 0.0130 | 0.0354 |
| E (Phase C) | 0.0264 | 0.0539 | 0.0526 |
| **E_v2** (C15, horizon-specialist) | 0.0084 | 0.0318 | **0.0590** |

`E_v2` sur `r_raw` : h10 0.0313 (t_NW 1.80) · h20 **0.0765 (t_NW 3.15, t_DK 0.37)** · h60 0.0749 (t_NW 2.00, t_DK 1.95).

### CQR Mondrian sur (E_v2, σ̂_target) — voir `reports/v4_phase_cbis_final.json`

### Gate `G-C` final : **FIX** (inchangé)

| critère | résultat | verdict |
|---|---|---|
| IC_neutre ≥ 0.034 & t_DK ≥ 2.0 | M1_lgb h20 : IC 0.0596, t_NW 2.62, t_DK 2.16 (h20 seul) ; E_v2 h20 0.0318 < 0.034 | PASS partiel |
| ΔIC vs A1 v3 (0.0344) | +0.0252 (M1_lgb) | PASS |
| CRPS vs B0 (IC95) | FAIL : seuls E h10 r_raw (fix C11) et cas NS en dessous ; E_v2 Δ ≥ 0 partout (+0.28 à +10.5) | FAIL |
| E[y²/σ̂²] ∈ [0.9,1.1] | eps_neut h20 0.907 ✓ ; h5/10/60 0.840–0.881 ; r_raw 0.611–0.866 | FAIL (partiel) |
| R²_sp500 ≤ 0.10 | PASS | PASS |
| LOYO > 0 majoritaire | M1_lgb 9/11 (sans 2020 0.065) | PASS |

Déviations notées : `M2_tf_v2` sans séquence temporelle (CS+CSB+ctx gating seulement, loss IC+Huber),
`M1_rank` = LambdaRank LightGBM (CatBoost absent), `ν` estimé MLE sature à 15.
