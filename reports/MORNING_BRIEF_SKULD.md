# MORNING BRIEF — SKULD v3 — 25/12/2026 (nuit autonome)

**⚠️ Aucun hold-out scellé sur v3** : tout est mesuré sur les 5 folds OOS 2017-2026 déjà lus.
3 expériences exécutées sur 8 (GPU partagé : temps par fit ×2–4 par moments).
Détail : `reports/NIGHT_2026-12-25.md`.

| id | config | SR net | SR swap S2* | α t vs EW | IC (t) | DSR (N du run) | folds + | GPU |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| réf. | **Transformer MSE lr 2e-3, arrêt MSE** (3 seeds) | **1,015** | 0,633 | **3,39** | **0,0699 (4,12)** | 0,847@50 | 5/5 | 1 081 s |
| Exp 1a | MSE, arrêt val IC, lr 1e-3, drop 0,1, cosine | 0,556 | n.m. | 0,64 | 0,0612 (3,28) | 0,312@51 | 5/5 | 600 s |
| Exp 1b | MSE, arrêt val IC, lr 3e-4, drop 0,1, cosine | 0,687 | n.m. | 2,06 | 0,0665 (3,83) | 0,459@51 | 5/5 | 1 428 s |
| Exp 2 | ListNet τ=0,5, arrêt val IC, lr 1e-3, drop 0,1, cosine | 0,337 | n.m. | 0,05 | 0,0612 (3,33) | 0,128@51 | 5/5 | 1 059 s |

\* SR swap S2 (grille par classe DIAG : FX 1 %, indices 3 %, métaux 4 %) non recalculé pour les
variantes ; pour la référence le facteur est 0,633 / 1,015 ≈ 0,62.
DSR : référence 0,857 à N=45 et 0,847 à N=50 (audit) — non recalculée à N=53 ; variantes au N de leur run (51).
Seed-dispersion : Exp 1a 0,019/0,399/0,590 ; 1b 0,846/0,051/0,610 ; 2 : 0,558/0,525/0,127.

## Réponse à la question de la nuit
« Réparer » l'early stopping (arrêt sur val IC + dropout 0,1 + cosine + lr↓) **ne bat pas** le
baseline MSE (1,015 → 0,556–0,687). ListNet, cette fois entraîné au-delà de l'époque 1, reste
sous le baseline (0,337). Le critère IC s'est révélé **plus bruité** que le MSE ; un défaut de
conception (fenêtre glissante tronquée aux époques 1–2) fige `best_epoch=1` sur certains fits.
→ **Ne pas remplacer le baseline.** Retenter proprement : un seul changement à la fois, critère IC
avec `min_epochs = ic_roll` et fenêtre ≥ 5 époques, sans dropout/cosine, 5 seeds.

## État du registre
N 50 → **53** (Exp 1a, 1b, 2). Non exécutées : Exp 3 (loss IC/utilité), 4 (D1+exog→Transformer),
5 (ensemble hybride), 6–7 (innovation).
Séries exog OROCHI inventoriées (prêtes à brancher) : VIXCLS 1990+, DGS2/DGS10 1962+, DTWEXBGS
2006+, 10Y OECD mensuels, COT (cot_currencies.parquet avec `available_at` ; cftc_cot_futures_only.json).

## Recommandation
1. **Garder le candidat actuel** (Transformer MSE, SR 1,015, α t 3,39, DSR@45 0,857 — gate DSR non
   passé) ; le travail de la nuit ne l'améliore pas.
2. Avant toute nouvelle architecture : refaire l'arrêt IC proprement (min_epochs, fenêtre ≥5,
   sans dropout/cosine) sur le lr 2e-3 du baseline — c'est le seul test qui manque pour trancher.
3. Priorité économique : coûts réels (le baseline tombe à SR 0,662/0,486 à 2 %/3 % de swap par an)
   et confirmation hors des folds déjà lus (réserve prospective / paper trading).
