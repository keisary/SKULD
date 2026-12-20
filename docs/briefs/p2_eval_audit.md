# Brief recherche — Audit indépendant de la méthodologie d'évaluation (SKULD phase 2)

## Ton rôle
Auditeur externe et adversarial. Tu n'écris PAS de code de production. Tu lis, tu mesures, tu critiques
et tu proposes. Livrable unique : `D:/SKULD/docs/research/eval_audit.md` (≤ 160 lignes, en français).
Tu peux écrire des scripts jetables dans `D:/SKULD/_scratch/research_eval/` et les exécuter.

## Contexte
Projet SKULD (`D:/SKULD`, branche `phase2`) : prévision tendance/rendement/bougies à T+H depuis OHLCV.
Phase 1 gelée sur `main`. Jovanny a jugé les résultats « loin d'être concluants » et demande un audit
de la manière de tester et d'évaluer (bonnes métriques ? bons indicateurs ? bons splits ?).
Plan phase 2 : `docs/PHASE2_PLAN.md`. Résultats phase 1 : `docs/RESULTS.md`. Design : `docs/DESIGN.md`.
Contrats : `docs/CONTRACTS.md`. Un défaut connu est déjà documenté (grille de rebalance civile, §1 du plan).

## À lire (fichiers du dépôt)
`src/skuld/metrics.py`, `src/skuld/splits.py`, `src/skuld/labels.py`, `src/skuld/calib.py`,
`scripts/eval_heads.py`, `scripts/econ_eval.py`, `scripts/econ_xsec.py`, `scripts/econ_xsec_variants.py`,
`scripts/final_strategy.py`, `scripts/calib_diag.py`, `scripts/meta_label.py`, `scripts/run_heads.py`,
`docs/RESULTS.md`, `docs/PHASE2_PLAN.md`.

## Ce que tu dois challenger (au minimum)
1. **Métriques par tête** : CRPS calculé par échantillons de quantiles (approximation) vs CRPS propre
   (pinball / log-score / CRPS exact sur quantiles), choix des niveaux (5/25/50/75/95), pinball pooling,
   comparaison au taux de base / quantiles inconditionnels, comparaison à GARCH-t (comment est ajusté le
   GARCH ? même fenêtre ? même fold ?), DM-HAC (lag, dépendance croisée entre instruments), ECE/Brier.
2. **Direction** : log-loss vs taux de base, accuracy, calibration des probabilités (ECE, Brier,
   skill score), labels `dir_h` (contient la dérive ; pas de seuil de coût), `tb_h` triple-barrière
   (utilisation du même σ_t que la normalisation → circularité ?), classe −2 ambiguë.
3. **Splits** : purge par instrument (h barres) suffisante ? fuite par les features cross-sectionnelles
   (la moyenne de marché au temps t utilise-t-elle des instruments dont le label déborde dans le test ?),
   σ_t causal ? labels construits sur T+1..T+h (OK) mais features `add_cs_features` calculées sur le
   panneau entier (fuite ? vérifier), chevauchement train/test entre folds, early stopping sur le dernier
   15 % du train (même période que le test ?).
4. **Économie** : grille de rebalance (bug connu → mesures), log-rendements sommés vs rendements simples,
   turnover = Σ|Δw| (est-ce ≤ 2 ? demi-spread appliqué au changement de poids), coûts ×2/x3 manquants,
   look-ahead du filtre spread ≤ 15 bps (mesuré sur 2023–2026 = période de test), univers choisi après
   coup (classes gagnantes), benchmark B&H absence de test de signification, PSR/DSR (nombre d'essais
   comptés ? Sharpe de référence ?), bootstrap par blocs (bloc = 13 périodes ; périodes ≠ i.i.d.),
   permutation null (permutation dans la date garde le turnover ? mêmes poids ?), IC quotidien
   chevauchant (t-stat naïve ou HAC ?), sélection du h et des quantiles sur le test.
5. **Statistique** : multiplicité (≈ 40–60 variantes), pas de SPA/Reality Check/ROM tests, DSR utilisé
   avec n_trials « ronds » (15/30/50) sans comptage réel, aucun test de stationnarité.
6. **Bougies** : M et m évalués séparément sans score conjoint, cohérence OHLC non contrainte.

## Format du livrable `docs/research/eval_audit.md`
1. Verdict en 5 lignes (ce qui est fiable, ce qui ne l'est pas).
2. Tableau des constats : `# | fichier:ligne | sévérité (bloquant/important/mineur) | constat | correction proposée`.
3. Top 5 des corrections par impact attendu, chiffré si possible (ex. « le Sharpe 1.12 passe à X sur le
   harnais corrigé »).
4. Protocole d'évaluation corrigé, précis (formules + tests à utiliser) que l'implémentation devra suivre.
5. Erreurs fréquentes dans ce type d'évaluation et références (Lopez de Prado, Hansen, Diebold-Mariano, etc.).

## Contraintes
- Python : `D:/SKULD/.venv/Scripts/python.exe` ; **interdit** `python -c` et heredocs (gate plateforme) ;
  écris des scripts `.py` et lance-les.
- Ne modifie aucun fichier hors `docs/research/eval_audit.md` et `_scratch/research_eval/`.
- Chaque chiffre que tu avances doit venir d'une commande exécutée (cite-la).
