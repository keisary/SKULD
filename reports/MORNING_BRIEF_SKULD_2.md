# MORNING BRIEF — SKULD v3 — NUIT 2 (25/12/2026 soir) — SESSION BLOQUÉE GPU

**Aucun hold-out scellé (rappel). 0 expérience terminée : la GTX 1660 Ti est restée en état
P8 / 300 MHz (max 2100), 5–8 W → 12–14 s/époque au lieu de 3 s (nuit 1).** Exp A arrêtée après
3 fits (aucune évaluation), Exp B–E non lancées. Tout le code est prêt et commité
(`wt/v3-night2`, commit `d66bc33` + scripts `night2_features.py`, rapports).

| id | config | statut | SR net | SR S1/S2 | α t | β | IC (t) | DSR@N | folds + | GPU |
|---|---|---|---:|---|---:|---:|---|---:|---|---:|
| réf. | Transformer MSE, lr 2e-3, arrêt MSE (3 seeds) | existe | 1,015 | 0,767 / 0,633* | 3,39 | 0,261 | 0,0699 (4,12) | 0,847@50 | 5/5 | 1 081 s |
| Exp A1 | MSE lr 2e-3, arrêt MSE (5 seeds) | non lancée | – | – | – | – | – | – | – | – |
| Exp A2 | MSE lr 2e-3, arrêt val IC, min_epochs 5 | arrêtée à 3/25 fits | – | – | – | – | – | – | – | ~12 s/ép. |
| Exp A3 | MSE lr 3e-4, arrêt MSE | non lancée | – | – | – | – | – | – | – | – |
| Exp A4 | MSE lr 3e-4, arrêt val IC, min_epochs 5 | non lancée | – | – | – | – | – | – | – | – |
| Exp B | D1 (47 élaguées + 49) + 17 exog OROCHI, 5 seeds | code prêt | – | – | – | – | – | – | – | – |
| Exp C | loss IC / utilité nette coût-aware | partiel (loss IC dispo) | – | – | – | – | – | – | – | – |
| Exp D | hybride Transformer + specialists_pooled | non fait | – | – | – | – | – | – | – | – |
| Exp E | innovation (FiLM / hiérarchique / MoE) | non fait | – | – | – | – | – | – | – | – |

\* SR swap S1/S2 du baseline issus de `DIAG_SKULD_2026-12` (S1 0,767 ; S2 0,633). N reste **53**.

## Blocage (mesuré, pas supposé)
`nvidia-smi` : P8, 300 MHz, 5–8 W/80 W, 54 °C, aucun processus étranger ; `nvidia-smi -lgc` refusé
(permission) ; `-pm 1` sans effet ; heater CUDA → P3 525 MHz seulement ; torch CPU 4 min 34 s/fit ;
NumPy `panel_tf` 227 s/fold (contre ~6 s le 24/12) → machine ralentie partout, pas seulement CUDA.

## Ce qui est livré (réutilisable immédiatement quand le GPU redevient normal)
- `src/skuld/models_v3/panel_tf_night.py` : `min_epochs` (correctif `ic_roll`), dropout, cosine, arrêt val IC, loss `ic`.
- `scripts/night_tf.py` : `--min-epochs`, `--ic-roll 5`, `--features {base,d1exog}`.
- `scripts/night2_features.py` : X (140 583 × 113) — 47 base élaguées + 49 D1 + 17 exog OROCHI causaux ; validé (finite 1.000, 9,2 s).
- `scripts/night_eval.py` : évaluation obligatoire (SR net, swap S1/S2, α t, β, IC/IC reb, folds, turnover, DSR@N, par classe).
- Commandes de reprise : §4 de `reports/NIGHT2_SKULD_2026-12-25.md`.

## Protocole court de gel prospectif / paper trading (2017-2026 consommé)
1. Date de gel T0 = 1er jour de bourse suivant la reprise ; figer le modèle courant (Transformer MSE,
   q = 0,15, invvol, h = 20) sans plus aucun choix dessus.
2. Paper trading Exness (compte démo) avec les poids exacts ; journal des exécutions, spreads et
   **swaps réels** (les swaps sont le point le plus fragile : 1 %/an → SR 0,84 ; 2 % → 0,66).
3. Critères pré-enregistrés à 6 et 12 mois : net > 0, Sharpe couvert roulant > 0,5, écart réalisé/simulé
   documenté, DSR recalculé au N courant (53 + essais futurs).
4. Toute variante (q, features, seeds) testée avant T0 compte dans N ; après T0, aucune modification
   sans nouvelle réserve prospective.

## Recommandation
Ne rien conclure des expériences non exécutées. Dès que le GPU remonte (≥ 1 200 MHz / P0–P2),
relancer dans l'ordre : Exp A2/A1 (comparaison arrêt MSE vs val IC à lr 2e-3) → B → C → D → E, avec
`night_eval.py` sur chaque run. En attendant, le candidat reste le baseline (SR 1,015, α t 3,39,
DSR@45 0,857, swap S2 0,633).
