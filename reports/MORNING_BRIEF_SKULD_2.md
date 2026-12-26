# MORNING BRIEF — SKULD v3 — NUIT 2 (25–26/12/2026) — pause après Exp A

**Aucun hold-out scellé (rappel). Le GPU n'était pas bridé par Windows** : la GTX 1660 Ti reste en
P8 / 300 MHz au repos parce que le modèle (7 425 params) est trop petit ; contournement = 5 processus
(1 par seed) en parallèle → 1875–1905 MHz, 63–98 % d'utilisation. Session mise en pause après
**Exp A complète (4 cellules × 5 seeds)** et le début d'**Exp B** (interrompue : seeds 2–4 mortes
après f1, probable RAM avec 5 processus ; `out/night2_B` partiel). N = **57** (A1–A4 comptés).

| id | config (5 seeds sauf réf.) | statut | SR net | swap S1 / S2 | α t | β | IC (t) | IC reb | DSR@57 | folds + |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---|
| réf. | Transformer MSE lr 2e-3 arrêt MSE (3 seeds) | nuit 1 | 1,015 | 0,767 / 0,633 | 3,39 | 0,261 | 0,0699 (4,12) | 0,0829 | 0,847@50 | 5/5 |
| **A1** | MSE lr 2e-3, arrêt MSE | **fait** | **0,915** | 0,716 / 0,610 | 2,57 | −0,007 | 0,0599 (3,25) | 0,0699 | **0,727** | 5/5 |
| **A3** | MSE lr 3e-4, arrêt MSE | fait | 0,769 | 0,581 / 0,480 | 2,53 | −0,002 | 0,0552 (3,05) | 0,0545 | 0,544 | 5/5 |
| **A2** | MSE lr 2e-3, arrêt val IC (min_epochs 5) | fait | 0,664 | 0,453 / 0,341 | 1,77 | 0,087 | 0,0588 (3,08) | 0,0626 | 0,416 | 5/5 |
| **A4** | MSE lr 3e-4, arrêt val IC (min_epochs 5) | fait | 0,650 | 0,424 / 0,300 | 1,78 | 0,286 | **0,0774** (4,22) | 0,0739 | 0,395 | 4/5 |
| B | d1exog (47+49+17), lr 2e-3 arrêt MSE | interrompue | – | – | – | – | – | – | – | – |
| C | loss IC / utilité nette | non lancée | – | – | – | – | – | – | – | – |
| D | hybride Transformer + specialists_pooled | non lancée | – | – | – | – | – | – | – | – |
| E | FiLM / hiérarchique / MoE | non lancée | – | – | – | – | – | – | – | – |

**Décomposition par classe (net, A1)** : indices +0,522, métaux +0,169, FX −0,010.
**Survie S2 (swap 1 % / 3 % / 4 %)** : seul A1 tient le S2 (0,610) ; A2/A4 tombent ~0,30–0,34.
**Verdict Exp A** : arrêt MSE > arrêt val IC aux deux lr ; lr 2e-3 > 3e-4 ; le meilleur modèle
reste le baseline à 5 seeds (0,915 ; DSR@57 0,727). Le « 1,015 » à 3 seeds était chanceux
(seeds 3–4 : 0,250 / 0,290). A4 a le meilleur IC mais un portefeuille plus faible (β 0,286).

## Reprise (état disque)
- Résultats commités : `reports/night2_A{1,2,3,4}_s{0..4}.json`, `reports/night2_A{1,2,3,4}_eval.json`.
- Prédictions : `out/night2_A{1..4}` (gitignoré) ; `out/night2_B` partiel.
- Commandes : § Reprise de `reports/NIGHT2_SKULD_2026-12-25.md` (B : 3–4 processus max à la fois).

## Protocole court de gel prospectif / paper trading (2017-2026 consommé)
1. Date de gel T0 = 1er jour de bourse suivant la reprise ; figer le modèle courant (Transformer MSE
   A1, q = 0,15, invvol, h = 20) sans plus aucun choix dessus.
2. Paper trading Exness (compte démo) avec les poids exacts ; journal des exécutions, spreads et
   **swaps réels** (point le plus fragile : 1 %/an → SR ~0,72 ; 3 % → ~0,61 ; 4 % → ~0,48).
3. Critères pré-enregistrés à 6 et 12 mois : net > 0, Sharpe couvert roulant > 0,5, écart réalisé/simulé
   documenté, DSR recalculé au N courant (54 + essais futurs).
4. Toute variante (q, features, seeds) testée avant T0 compte dans N ; après T0, aucune modification
   sans nouvelle réserve prospective.
