# Brief recherche — Bougies T+H : enveloppe OHLC, évaluation et amélioration (SKULD phase 2)

## Ton rôle
Chercheur quant. Pas de code de production. Livrable unique : `D:/SKULD/docs/research/candles.md`
(≤ 160 lignes, en français). Scripts jetables dans `D:/SKULD/_scratch/research_candles/`.

## Contexte
Projet SKULD (`D:/SKULD`, branche `phase2`) : prévoir les bougies à T+H depuis OHLCV. Phase 1 : deux
têtes quantiles prédisent l'excursion haute `M_h = max_{j=1..h} log(High_{T+j}/C_T)` et basse
`m_h = min_{j=1..h} log(Low_{T+j}/C_T)` (5 niveaux 0.05/0.25/0.5/0.75/0.95, normalisées par σ_t√h).
Résultats : pinball M meilleur que la base aux 3 horizons ; m seulement à h=1 ; couverture 90 % =
0.87–0.88 (nominal 0.90) → trop étroit ; jamais évalué comme **enveloppe OHLC jointe**, cohérence
`high ≥ max(open, close) ≥ low` non testée ; pas de score conjoint M+m. Résultats : `docs/RESULTS.md` ;
design : `docs/DESIGN.md` ; code : `src/skuld/labels.py`, `scripts/run_heads.py`, `scripts/eval_heads.py`,
`src/skuld/metrics.py`, `src/skuld/calib.py`. Données : `D:/SKULD/data/panel/1d/{code}.parquet`
(colonnes `M_h5`, `m_h5`, `r_h5`, `scale`, features) ; prédictions :
`D:/SKULD/out/preds/1d/h{1,5,20}/f{1..5}_s0.parquet` (colonnes `qM_*`, `qm_*`).

## Ce que tu dois faire
1. **Mesurer** : où la prédiction des bougies est-elle bonne/mauvaise ? (par horizon, par classe, par
   niveau de vol, par année ; asymétrie M vs m ; fréquence de croisement des quantiles ; relation
   M_h et m_h — corrélation, dépendance à la volatilité ; couverture jointe : P(M ≤ q_M(0.90) ET
   m ≥ q_m(0.10)) vs 0.80 attendu si indépendants ; enveloppe composée : high_prévu = C_t·exp(qM_0.95),
   low_prévu = C_t·exp(qm_0.05) → la barre est-elle cohérente ?).
2. **Définir une évaluation correcte** d'une prévision de bougies à T+H :
   - scores de pinball par quantile/excursion ; CRPS de la distribution des excursions ;
   - scoring conjoint : couverture de bandes jointes, score d'intervalle prédictif bivarié, énergie
     score bivarié ; ou score sur la barre OHLC synthétique reconstruite (comparer high/low/close
     prévus aux réalisés, ex. erreur relative, F1 de direction) ;
   - calibration : PIT par excursion, PIT joint.
3. **Littérature** : prévision d'intervalles de prévision / prédiction d'enveloppes (prediction
   intervals, conformal prediction multivariate, quantile regression forests, score d'énergie),
   littérature « candle prediction » / « OHLC forecasting » récente (hors LLM : modèles
   quote/models type DeepLOB ne s'appliquent pas ; regarde plutôt forecast intervals).
4. **Proposer et classer 4–6 approches concrètes** pour améliorer les bougies, chacune avec
   hypothèse, spec (fichiers, fonctions, hyperparamètres), métrique, coût, probabilité de succès.
   Idées à examiner : quantiles conjoints (prédire M et m ensemble, ou M, m et r_h ensemble) ;
   contrainte de cohérence (CDF jointe, copule, reparamétrisation en « high = close + wick ») ;
   calibration par horizon/classe ; conformal sur les excursions ; quantiles paramétriques (loi de
   l'excursion d'un Brownian motion avec drift → distribution de max) ; features dédiées
   (vol intraday, Parkinson, gap, saisonnalité) ; prévision de la barre T+1 seulement (récursive) vs
   l'enveloppe sur T+H ; pondération par la vol.
5. **Verdict** : ce qui est atteignable, ce qui ne l'est pas, et la prochaine expérience la plus utile.

## Contraintes
- Python : `D:/SKULD/.venv/Scripts/python.exe` ; **interdit** `python -c` et heredocs ; scripts `.py` only.
- Ne modifie rien hors `docs/research/candles.md` et `_scratch/research_candles/`.
- Chaque chiffre cité doit venir d'une commande exécutée (cite-la).
