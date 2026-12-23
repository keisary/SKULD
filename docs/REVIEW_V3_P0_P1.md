# Revue SKULD v3 — phases 0 et 1 (23/12/2026)

Revue demandée par Jovanny après la Phase 1 : état factuel, ce qui tient, défauts trouvés (et
corrigés), ce qui reste à corriger avant la Phase 2.

## 1. État factuel

- Git : `main` = `1c86dce` (Phase 1), worktree propre, 201 tests verts
  (`pytest tests -q -p no:warnings`).
- Livrables (commits `6cb0e23`, `3b683e7`, `1c86dce`) :
  - `src/skuld/universe_v3.py` (31 instruments), `features_v3.py` (54 colonnes),
    `splits_v3.py` (folds 2017-2026 + `FOLD_BOUNDS_V3`) ;
  - `scripts/{build_panel_v3, derive_spreads_v3, panel_v3_features, v3_harness_check,
    baselines_v3, exp_vol_v3_31}.py` ; `tests/test_features_v3.py` ;
  - `data/panel_v3/1d/*.parquet` (31 codes, 140 583 lignes, 69 Mo) ;
    `data/spreads_v3.csv` (31 lignes) ;
  - `reports/{panel_v3_audit, panel_v3_features, v3_harness_check, baselines_v3,
    exp_vol_v3_31}.json` ;
  - `docs/{PHASE0_V3_REPORT, EXP_BASELINES_V3, EXP_VOL_V3B}.md`, `ROADMAP_V3_WORK.md` (état).
- Cadrage : swing 1d multi-marché, long/short CFD (Exness en exécution), h principal = 20
  (secondaires 1, 5, 40), filtre dow ≤ 4, 31 instruments (12 FX, 12 indices, 7 métaux/énergie),
  deux approches IA (A1 tabulaire + lambdarank ; A2 réseau panel) après Phase 0-1.

## 2. Ce qui tient (vérifié, pas déclaratif)

| bloc | preuve | verdict |
|---|---|---|
| Panel 31 : 0 doublon, 0 dow ≥ 5, 0 NaN OHLC, couv. min 0.968 (ESP), labels h=20 finis ≥ 0.9695 | `reports/panel_v3_audit.json` | OK (G_data) |
| 54 features : 0 variance nulle, finies ≥ 0.998 après warmup, causalité testée (modif. futur → passé inchangé) | `tests/test_features_v3.py`, `panel_v3_features.json` | OK (G_feat) |
| Folds v3 : f1 2017-18 → f5 2025-26 ; 26/26/26/26/25 dates de rebal. h=20 | `v3_harness_check.json` | OK |
| Harnais : EW long 0.494 (t 2.62) ; score démo `cs_ret_20` −0.17 (le harnais discrimine) | `baselines_v3.json` | OK (G_harness) |
| Baselines : EW 0.494 ; mom 12-1 0.124 ; meanrev5 0.083 ; trend 20/60 −0.142 ; lowvol −0.512 ; toutes dégradent à ×2/×3 | `baselines_v3.json` | le passif est le seul seuil |
| σ_combo (HAR×GJR) : QLIKE 0.440 / 0.295 vs rv20 0.541 / 0.437, **5/5 folds** aux 2 horizons ; CRPS 0.012840 / 0.025350 vs 0.013063 / 0.025897 ; cov90 cal 0.903 / 0.907 | `exp_vol_v3_31.json` | OK (G_vol) |

## 3. Défauts trouvés pendant la revue (corrigés ici)

1. **3 parquets obsolètes dans `data/panel_v3/1d`** (NZD-USD, GBP-JPY, HKG.IDX-HKD), restés du
   premier build avant les substitutions → `panel_v3_features.json` avait été calculé sur
   **34 codes / 153 512 lignes** au lieu de 31 / 140 583. **Corrigé** : fichiers supprimés,
   rapport régénéré sur 31 codes (`n_codes` 31, `n_rows` 140 583) ; top |IC| légèrement décalé
   (`corr_60_cls` 0.081→0.078, `vol_of_vol_20_60` 0.046→0.048, `beta_60` 0.043→0.044) ;
   rapport `PHASE0_V3_REPORT.md` mis à jour.
2. **Critère 0.2 mal formulé** : « 100 % features finies » est faux sur toutes les lignes (NaNs de
   warmup par construction) ; la lecture correcte est « ≥ 99 % finies après `WARMUP_V3` »
   (mesuré : 0.9984 min). À corriger dans la roadmap.
3. **Critère 1.2 « CRPS < GARCH recal » non testé** : le comparatif fait est contre rv20 / HAR
   (t(5) scalé). Le « GARCH recal » (module B phase 2) n'a pas été recalculé sur le panel v3 —
   soit on l'ajoute en Phase 2.4, soit on acte que le seuil est rv20/HAR. Ne pas déclarer ce
   point PASS sans le faire.
4. **Coûts = proxy, pas Exness** : spread = médiane Dukascopy bid/ask pré-2017 ; `commission_bps
   = 0`, `financing_bps_day = 0`. Pour des positions tenues 20 jours, le financement overnight
   manque → **coûts optimistes** pour les stratégies long/short. À remplacer (étape 4.2).
5. **`log(0)` dans le fit HAR** : quelques lignes `fwd_var = 0` (prix plats, ex. XPT) non
   filtrées avant `np.log` → warning ; filtre `y > 0` à ajouter (impact marginal).
6. **`corr_60_cls` = feature au plus fort IC (0.078)** mais hétérogène entre folds :
   f1 0.001, f2 0.088, f3 0.060, f4 0.151, f5 0.091 ; autocorrélation lag 20 j = 0.80 → à
   surveiller en Phase 2 (pourrait être un proxy de tendance/classe plutôt qu'un signal propre).
   `beta_60` (0.044) : même profil (f1 négatif).
7. **Substitutions de panier** : NZD-JPY, CAD-JPY, ESP remplacent 3 codes à trous Dukascopy —
   documenté, mais le panier 31 n'est pas exactement le panier initialement listé.

## 4. Ce qui reste avant la Phase 2 (approches A1 / A2)

- Créer `docs/TRIALS_V3.md` (registre N=0) — pas encore fait.
- Trancher le point 3 (GARCH recal) et reformuler le critère 0.2.
- (optionnel) filtre `y > 0` dans `exp_vol_v3_31.py` (HAR).
- Créer les worktrees `wt/v3-a1` et `wt/v3-a2` depuis `main` + briefs + lancer les 2 agents.

## 5. Verdict global

Phases 0 et 1 **solides** : données/harnais/baselines/vol reproductibles, critiqués, chiffrés.
Un défaut de propreté corrigé (parquets obsolètes), deux points de rigueur à traiter avant la
Phase 2 (critère GARCH recal ; coûts de financement réels), une feature à surveiller
(`corr_60_cls`). Rien qui invalide les chiffres publiés — le panel 31 et les baselines ne sont
pas affectés par le point 1 (scripts filtrés sur `CODES_V3`).
