# Registre des essais évalués (multiplicité / DSR)

Comptage de référence pour la DSR (`--n-trials` dans `scripts/eval_clean.py` et
`scripts/exp_econ_v2.py`). Source : audit `docs/research/eval_audit.md` §2 ligne 6, §3 et
`D:/SKULD/_scratch/research_eval/s04_out.txt` §7 (« TOTAL distinct variants in these reports: 173 »),
vérifié sur les JSON de `reports/`.

| famille | fichier / clé | variantes |
|---|---|---:|
| `econ_1d` | `reports/econ_1d.json` — 31 lignes × h ∈ {1, 5, 20} | 93 |
| `econ_xsec` | `reports/econ_xsec_1d.json` — 5 cellules × h ∈ {1, 5, 20} | 15 |
| `xsec_variants` | `reports/xsec_variants_1d.json` — 10 variantes × h ∈ {5, 20} | 20 |
| `meta_label` | `reports/meta_label_1d.json` — `results` (3 h × 4 seuils × 2 top_fracs × 2 règles, 45 résultats) | 45 |
| **Total audit** | | **173** |
| `V0` (référence) + `V1` (bêta-neutre) | déclarées dans `docs/EXP_ECON_V2.md` / `reports/exp_econ_v2_1d.json` | 2 |
| **Total compté (wt/exp-econ)** | | **175** |
| Vague C (wt/exp-portfolio) | `docs/EXP_PORTFOLIO_V2.md`, `reports/exp_portfolio_v2.json` — P1..P8 | 8 |
| Vague D (wt/exp-barrier) | `docs/EXP_BARRIER_V2.md` — port_barrier h5, h20 ; ts_rule h5 θ=0.1, h20 θ=0.1 | 4 |
| **Total compté (vague D)** | | **187** |
| Réplication CS seed 1 (wt/exp-cs-seed1) | `docs/EXP_CS_SEED1.md`, `reports/exp_cs_seed1.json` — P1 (`cs`/`proj_beta_cls`) seed 1 h5 et ensemble seeds {0,1} h5 ; les h=20 (s0, s1, ensemble) et les contrôles v0 (P3 seed 1 / ensemble, déjà publiés dans `reports/robustness_portfolio_v2.json`) ne sont pas recomptés | 2 |
| **Total compté (réplication CS seed 1)** | | **189** |

## Variance inter-essais empirique

`deflated_sharpe_ratio(..., sr_sd=...)` accepte l'écart-type par période des SR entre essais.
Pour la famille h=5 (46 variantes à Sharpe fini : `econ_1d` + `xsec_variants` + `econ_xsec`),
`scripts/eval_clean.py::empirical_sr_sd` mesure 0,0454 par période, contre 0,0419 pour le null
iid `sqrt(1/(n-1))` à n=571 (même calcul que s06 §C : E[max SR] ann. 0,808 → 0,877 ; DSR 0,617 →
0,535 sur le run 0,907). Les deux DSR sont publiés : `dsr_counted` (sd iid) et `dsr_counted_emp`
(sd empirique).

## Règle

Toute nouvelle variante évaluée (y compris V0 et V1, déjà comptées ici) s'ajoute au tableau et
incrémente N ; le DSR ne doit jamais être rapporté avec un N inférieur au nombre d'essais
réellement évalués. Les chiffres publiés avant ce registre (DSR à 15/30/50) sont conservés dans
les JSON pour comparaison mais ne sont pas le chiffre de référence.
| Vague D2 (wt/exp-barrier2) | `docs/EXP_BARRIER2_V3.md` — P1 sortie barrière σ_combo h5, h20 | 2 |
| **Total compté (vague D2)** | | **191** |
| Vague 1 (wt/w1-ridge) | `docs/EXP_RIDGE_CS.md` — P1_ridge h5 (baseline linéaire, 1 essai) | 1 |
| **Total compté (vague 1)** | | **192** |
| Vague W5a (wt/w5-portfolio) | `docs/EXP_PORTFOLIO_W5.md` — V1 hystérésis h5, V2 vol-target h5, V3 score/σ h5 | 3 |
| **Total compté (après W5a)** | | **195** |
| Vague W1b (wt/w1b-rank) | `docs/EXP_RANK_CS.md` — P1_rank h5 (tête CS lambdarank) | 1 |
| **Total compté (vague W1b)** | | **196** |
| Vague W1c (wt/w1c-consol) | `docs/EXP_RANK_CONSOL.md` — P1_rank seed 1 h5, P1_rank ensemble {0,1} h5, V1 hystérésis sur score rank h5 (réentraînement s0 = contrôle, stress coûts ×2/×3, SPA/RC et h20 non comptés) | 3 |
| **Total compté (vague W1c)** | | **199** |
| Vague W1d (wt/w1d-valid) | `docs/EXP_RANK_VALIDATE.md` — sensibilité P1_rank h5 : q ∈ {0.10, 0.20} et hl ∈ {3, 10} (null permutation 100 tirages non compté) | 4 |
| **Total compté (vague W1d)** | | **203** |
