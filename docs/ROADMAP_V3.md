# SKULD v3 — feuille de route vers un système de prévision fiable et rentable (T+H, 1d, 93 actifs)

But : un système (ou ensemble) qui prévoit à T+H **la direction relative, la distribution du
rendement, l'enveloppe des bougies, la course de barrières ±k·σ coût-aware + temps de touche**, et
dont le portefeuille est **rentable net de coûts**, sans bêta ni pari de classe.
Méthode : une brique = un module, chaque module a un critère chiffré sur le harnais propre
(`src/skuld/evalp.py`), un seul registre d'essais (`docs/TRIALS.md`, N=187 aujourd'hui).

## Ce qu'on sait déjà (faits mesurés, pas des espoirs)

| brique | état 21/12 | verdict |
|---|---|---|
| Harnais propre (grille jours ouvrés, purge, coûts, HAC, EW, bêta, DSR, permutation) | fait | référence unique |
| Portefeuille cross-sectionnel P1/P3 (score `mu_z_cs`, poids projetés hors {1, β, classes}) | **passe** : Sharpe 1.68, α t 4.6–5.4, couvert 1.69–1.74, DSR@183 0.999, null max −0.45 | alpha réel |
| Direction absolue | AUC ~0.53, dominée par la dérive | **cul-de-sac** (ne plus y investir) |
| Rendement (têtes quantiles LightGBM) | CRPS 0.01427 / 0.02888 ; ≈ GARCH(1,1) réel | insuffisant |
| **Volatilité module A** : HAR-RV + GJR-GARCH + tenseur h-jours, combo géométrique | **CRPS 0.01288 / 0.02592** (mieux que tête et GARCH recal. 0.01373/0.02777), QLIKE 0.615/0.428 vs 0.846/0.653 | brique neuve, supérieure |
| Bougies | couverture jointe 90/90 → 0.818/0.820/0.808 ; ATR-14 bat la tête ML à h5/h20 | à reconstruire sur σ_combo |
| Barrières (module D v1) | labels/tau/payoffs OK (99.92 % vs tb) ; proba de course non calibrée (Brier skill <0, AUC 0.53) ; τ +2.5–3.5 % MAE ; règle sortie barrière SR 0.79 h5 vs 0.28 c2c | au point sur les labels, probas à refaire |

## La direction : un pipeline en 6 modules, chacun remplace la brique faible du précédent

```
OHLCV 1d ──► [A] volatilité σ_combo(t, code, h)        ──► échelle commune
                 │
                 ├─► [B] distribution du rendement       r_h ~ t(ν)·σ_combo·√h (calibrée)
                 ├─► [C] enveloppe de bougies            q_M, q_m, conformal joint 90/90
                 ├─► [D] course de barrières             P(haut avant bas | décidé) calibrée + τ (hazard)
                 └─► [E] score cross-sectionnel          μ_z_cs (vague C) + proba de course + σ
                              │
                              ▼
                        [F] portefeuille net de coûts    poids projetés hors {1, β, classes},
                                                         sizing σ, slippage, SPA, coûts ×2/×3
```

## Vagues de travail (ordre et dépendances)

**Vague 2 — « refaire les têtes sur la bonne échelle » (en cours)**
1. **B2 — distribution** : tête = quantiles t(ν)·σ_combo·√h (ν estimé sur résidus, ex. 4–5),
   calibrage d'échelle roll-forward (année Y−1 → Y), comparaison stricte avec la tête LightGBM et
   GARCH recal sur les mêmes lignes. Cible : CRPS ≤ 0.01288 / 0.02592, cov90 ∈ [0.88, 0.92], PIT.
2. **C2 — bougies** : enveloppe dérivée de σ_combo (mélange ATR-14/Parkinson) + conformal par
   (h, classe) ; joint 90/90 ≈ 0.81, pinball ≤ ATR-14 ; cohérence qz·scale > qM.
3. **D2 — barrières** : barrières ±k·σ_combo ; proba de course recalibrée (isotonic/Platt
   roll-forward, shrinkage vers la base) → Brier skill > 0 ; modèle de survie/hazard pour τ ;
   règle de décision = espérance nette en bps (le spread est dans le coût) ; réévaluer la sortie
   barrière vs close-à-close avec le score CS de la vague C.
4. **E2 — robustesse du score CS** : seed 1 + ensemble {0,1} (agent en cours) ; croiser le score CS
   avec la proba de course et σ (ex. μ/σ) pour voir si le Sharpe tient ou monte.
5. **F2 — coûts/validation** : SPA / Reality Check sur les variantes (agent en cours), modèle de
   slippage (0,5 / 1 / 2 bps par côté), stress coûts ×2/×3 sur P1/P3.
6. **R1 — recherche régime** (agent en cours) : le P&L de P1/P3 selon le régime de vol/dispersion ;
   un gate simple aide-t-il ? (à pré-enregistrer avant test).

**Vague 3 — « un seul système »**
7. **Pipeline `skuld_v3`** : `scripts/skuld_v3.py` qui exécute A→B→C→D→E→F et écrit **un rapport
   unifié** (`reports/skuld_v3_1d.json` + `docs/SKULD_V3_1D.md`) : pour chaque (code, ts, h) les
   sorties du système (σ, quantiles r, enveloppe, proba course, τ, score CS, poids) ; un seul
   tableau de gates (G1–G6) avec PASS/FAIL et les chiffres sourcés.
8. **Réplication** : ≥ 2 seeds, ensemble ; re-test complet des critères de passage.

**Vague 4 — extension**
9. **1h** (le pipeline tourne sur `panel/1h` ; splits et features existants) ; 10. carry/taux en
option ; 11. nettoyage final : docs, KB, bundle de livraison.

## Critères de sortie (inchangés, pré-enregistrés)

- **Portefeuille** : α t_hac > 2 **et** Sharpe couvert roulant > 0.5, net de coûts, DSR@N ≥ 0.95,
  folds positifs, coûts ×2/×3 tenus, hors null permutation, SPA p < 0.05, 2 seeds.
- **Distribution** : CRPS < GARCH(1,1)-t réellement refit ; couverture 90 % ≈ 0.90 ; PIT.
- **Bougies** : couverture jointe 90/90 ≈ 0.81 ; pinball ≤ ATR-14 ; cohérence enveloppe.
- **Barrières** : Brier/log-loss calibré (skill > 0) + τ + P&L de règle à seuil net.

## Risques et parades

- **Plafond de prédictibilité absolue** (AUC ~0.53) : ne pas le combattre — la valeur est dans le
  **rang cross-sectionnel** et l'**échelle** (vol, distribution, barrières).
- **Surconfiance des probas** (barrières, direction) : tout passer par une recalibration
  roll-forward avant usage ; en cas d'échec, ne garder qu'un score de classement.
- **Surapprentissage / multiplicité** : chaque variante pré-enregistrée et comptée (N=187,
  TRIALS.md), split temporel strict, rien sélectionné sur le test.
- **429 provider** : 2–3 sous-agents lourds maxi, tâches étroites, commits atomiques fréquents ;
  un worktree par expérience, l'orchestrateur merge dans `phase2`.
- **Temps machine** : l'OMEN crash ~15 fois/j → runs ≤ 1 h, état persisté, runs en arrière-plan.
