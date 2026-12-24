# Brief — SKULD v3 : vague « diagnostic » (pourquoi A1/A2 échouent ?) — worktree `wt/v3-diag`

## Contexte
Le verdict « échec » de l'approche A1 (lambdarank) a été porté trop vite : les rapports montrent
`best_iteration` = 2–34 arbres (sous-apprentissage), les features n'ont ni lead-lag ni drivers
globaux, les labels triple-barrière existent mais n'ont jamais servi. On lance une vague de
**diagnostic** avant tout nouveau modèle, avec 4 causes possibles : (1) données, (2) features,
(3) labels, (4) calibration/hyperparamètres.

**À lire** : `docs/EXP_V3_APPROACH1.md`, `docs/EXP_V3_RANK.md`, `docs/EXP_V3_APPROACH2.md`,
`docs/EXP_V3_PANEL_TF_TORCH.md`, `docs/TRIALS_V3.md` (N=23), `docs/PHASE0_V3_REPORT.md`,
`docs/EXP_BASELINES_V3.md`, `docs/REVIEW_V3_P0_P1.md`, `docs/METHODOLOGIE_V3.md`,
`docs/briefs/v3_a1.md` (contexte A1).
Code : `scripts/exp_v3_rank.py` (point de départ D0), `scripts/v3a1_common.py`,
`src/skuld/{features_v3,universe_v3,splits_v3,evalp}.py`, `data/panel_v3/1d/*.parquet`.

## Tâches (dans l'ordre ; commit après chaque)

### D0 — calibration / sous-apprentissage (à faire EN PREMIER, ~20 min)
- Reprendre `scripts/exp_v3_rank.py` et refaire les têtes de rang **sans early stopping sur
  ndcg@10** : n_estimators fixés (100, 300, 600) × lr (0.02, 0.05, 0.1) pour lambdarank ET pour
  le contrôle MSE ; sinon arrêt sur **IC de validation** (pas ndcg@10).
- Tracer/rapporter la **courbe d'apprentissage** val IC vs n_estimators (lr=0.05, folds) pour
  montrer si le sous-apprentissage était la cause.
- Évaluer chaque configuration sur le **même harnais** (folds v3, h=20, `run_cs_portfolio` invvol
  q=0.15, scale=rv_20*sqrt(20), spreads_v3, `evalp.FOLD_BOUNDS = FOLD_BOUNDS_V3`) : IC, IC t,
  Sharpe, α t vs EW, folds, DSR au N compté.
- **Verdict D0** : la calibration explique-t-elle l'échec ? (comparer au lambdarank −0.25 et au
  MSE control 0.226 / IC 0.0455 ; seuils de référence : pooled specialists SR 0.760, A2 torch SR 1.015.)

### D1 — features cross-asset manquantes (recherche Google de Jovanny)
Construire (dans un script, **sans modifier** `src/skuld/features_v3.py`) les features :
- **drivers globaux** (séries par date, communes à tous les actifs) : rendements 1j et 5j de
  USA500, USATECH, XAU-USD, LIGHT.CMD-USD (WTI), BRENT, USTBOND.TR-USD (2018+), BUND.TR-EUR
  (2016+), UKGILT.TR-GBP (2017+) — membres du store `data/bars/1d` mais hors panier 31 ;
  `VOL.IDX-USD` (VIX) seulement 2022-10+ → optionnel / déconseillé par défaut ;
- **lead-lag** : rendements décalés t−1 et t−5 des drivers, broadcastés à chaque actif ;
- **spreads/ratios** : log(XAU/XAG), log(LIGHT/BRENT), spreads croisés driver-vs-panier ;
- **corrélations/bêtas roulants 60 j** de chaque actif au driver S&P (USA500) et à l'or ;
- **proxy DXY** : moyenne des rendements des paires USD du panier (USD-JPY, USD-CAD, USD-CHF) ;
- **distance à SMA normalisée par ATR** : (close − SMA20)/ATR14.
Évaluer avec la tête de rang retenue en D0 (même harnais) + **importance des features** (gain
LightGBM ; SHAP si installable via `uv pip install shap` — sinon gain suffit) ; rapport
`reports/exp_v3_diag_d1.json`, `docs/EXP_V3_DIAG.md` §D1.

### D2 — labels alternatifs
- **rendement ajusté du risque à 5 j** (r_h5 / (rv_20·√5), rang cross-sectionnel par date) ;
- **triple-barrière `tb_h20`** : classification 3 classes (1 / −1 / 0 ; −2 ambigu → à traiter :
  exclure ou classe à part), score attendu = P(+1) − P(−1) → portefeuille ;
- comparer au label rang `z_h20` (même harnais). Rapport `reports/exp_v3_diag_d2.json`.

### D3 — données (optionnel si le temps)
Ajouter les drivers obligataires (BUND 2016+, UKGILT 2017+, USTBOND 2018+) comme features ;
attention : folds 2017-2018 → NaN au début (LightGBM gère). Noter aussi que la couverture du
panier commence à 2017 (CHI) — un panel « long historique » FX+indices 2003-2016 pourrait être un
essai séparé (le signaler seulement).

## Livrables
`scripts/exp_v3_diag_{d0,d1,d2}.py`, `reports/exp_v3_diag_{d0,d1,d2}.json`,
`docs/EXP_V3_DIAG.md` (verdict par cause : données / features / labels / calibration — qu'est-ce
qui explique l'échec de A1, et ce qui reste incertain), `docs/briefs/v3_diag_STATUS.md`,
section « **Essais comptés** » dans `docs/EXP_V3_DIAG.md` (chaque config évaluée sur le test = 1
essai ; l'orchestrateur mettra à jour `docs/TRIALS_V3.md`, N=23 au départ).

## Règles dures
- Python : `D:/SKULD/.venv/Scripts/python.exe` uniquement ; **INTERDIT `python -c`, heredocs,
  pip** (utiliser `uv pip install … --python D:/SKULD/.venv/Scripts/python.exe` si un paquet
  manque, ex. shap) ; écrire des `.py` via write_file, exécuter `python <script>` ; tests
  `pytest tests -q -p no:warnings`.
- Git : commits atomiques dans TON worktree (`wt/v3-diag`) seulement ; jamais push/merge dans
  main ; jamais `data/` ni `out/` commités. `data/` = jonction lecture seule vers D:/SKULD/data.
- Ne modifie pas les fichiers partagés : `src/skuld/{features_v3,universe_v3,splits_v3,evalp}.py`,
  `data/spreads_v3.csv`, `docs/TRIALS_V3.md`.
- Résilience : commit à chaque jalon (~10 min), `docs/briefs/v3_diag_STATUS.md` (fait / en cours /
  commande de reprise). Provenance : chaque chiffre = sortie réelle citée. Aucune clarification.
- Règle d'or : **rien n'est sélectionné sur le test** ; on règle hyperparamètres et features sur
  train/validation, puis on évalue une fois.
