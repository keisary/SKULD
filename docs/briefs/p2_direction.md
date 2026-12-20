# Brief recherche — Direction : pourquoi ça échoue, quoi essayer (SKULD phase 2)

## Ton rôle
Chercheur quant. Tu n'écris PAS de code de production. Livrable unique :
`D:/SKULD/docs/research/direction.md` (≤ 160 lignes, en français). Scripts jetables autorisés dans
`D:/SKULD/_scratch/research_dir/`.

## Contexte
Projet SKULD (`D:/SKULD`, branche `phase2`) : prévoir tendance / rendement / bougies à T+H depuis OHLCV
quotidien (93 instruments, 2003–2026, folds 2016–2026). Phase 1 : la tête « direction binaire »
(P(r_h>0)) ne bat pas le taux de base (log-loss 0.6911 vs 0.6930 à h=1 ; ≈ base à h=5/h=20), la
triple-barrière 3-classes bat la base (+4–6 pts). Les résultats : `docs/RESULTS.md` ; le design :
`docs/DESIGN.md` ; les contrats : `docs/CONTRACTS.md` ; le code : `src/skuld/{features,features_cs,labels,panel,splits}.py`,
`scripts/run_heads.py`, `scripts/eval_heads.py`. Données : `D:/SKULD/data/panel/1d/{code}.parquet`
(colonnes features + labels `r_h*`, `z_h*`, `dir_h*`, `tb_h*`, `M_h*`, `m_h*`) ; prédictions :
`D:/SKULD/out/preds/1d/h{1,5,20}/f{1..5}_s0.parquet`.

## Ce que tu dois faire
1. **Diagnostiquer** : pourquoi la direction binaire échoue-t-elle ? Est-ce (a) absence de signal dans
   les features, (b) label mal posé, (c) modèle/optimisation, (d) évaluation inadaptée ? Mesure-le :
   - AUC/Pearson de features simples (momentum 5/20/60, reversal, RSI, vol, cross-section rank) contre
     `dir_h` et `z_h` sur les folds de test (donne les t-stats) ;
   - autocorrélation des rendements, dérive (mean r_h) par instrument, distribution de `p_dir` produite ;
   - calibration des probabilités (reliability), Brier skill ;
   - vérifie si la tête binaire est dominée par sa propre prédiction de volatilité ;
   - vérifie que le pipeline peut apprendre : injecte un signal synthétique connu dans une copie et
     regarde si le modèle l'apprend (test sanity).
2. **Littérature** : que dit la recherche sur la prévisibilité directionnelle depuis OHLCV seul (FX,
   indices, crypto ; horizons 1–20 jours) ? Sois honnête sur les ordres de grandeur (AUC 0.51–0.53 est
   souvent le plafond en daily).
3. **Proposer et classer 4–6 approches concrètes** pour améliorer la direction, chacune avec :
   hypothèse, ce qu'il faut changer (label / features / modèle / horizon), spec d'implémentation
   (fichier(s), fonction(s), hyperparamètres), métrique de validation, coût de calcul, probabilité de
   succès. Idées à examiner (pas une liste fermée) : label = signe du rendement excédentaire au drift
   (ou au trend), seuil de coût dans le label, direction cross-sectionnelle (rang) au lieu d'absolue,
   pondération par l'inverse de la volatilité, échantillonnage par instrument, feature engineering
   (intraday range position, volume, saisonnalité, carry), modèle (régression logistique régularisée
   vs GBM, calibration isotonique, stacking), cibles multiples (h=1/5/20), meta-labeling de la
   triple-barrière, ensemble, 1h→daily features.
4. **Verdict** : l'objectif « direction binaire > base » est-il atteignable depuis OHLCV ? Si non, le
   dire et rediriger vers la formulation qui marche (rang cross-sectionnel, triple-barrière, vol).

## Contraintes
- Python : `D:/SKULD/.venv/Scripts/python.exe` ; **interdit** `python -c` et heredocs ; scripts `.py` only.
- Ne modifie rien hors `docs/research/direction.md` et `_scratch/research_dir/`.
- Chaque chiffre cité doit venir d'une commande exécutée.
