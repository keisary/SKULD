# SKULD — bilan au 26 décembre 2026

*Ce qui a été réellement accompli, et ce que le système sait faire aujourd'hui. Tous les chiffres
viennent des rapports cités ; aucun hold-out scellé (2017-2026 a déjà été lu).*

---

## 1. En une page

**SKULD est aujourd'hui un système de prévision multi-actifs sur données journalières** : toutes les
20 séances de bourse, il classe 31 actifs (12 devises, 12 indices, 7 métaux/énergie) et en tire un
portefeuille long/short pondéré par l'inverse de la volatilité. Tout se mesure avec un harnais unique,
net de spread et sur des périodes disjointes.

| | Hybride **D70** (exploratoire) | Transformer **A1** (référence) |
|---|---:|---:|
| Sharpe net (2017-2026, 128 périodes) | **1,18** | **0,915** |
| Rendement annuel net | +7,5 % | +6,6 % |
| Volatilité annuelle | 6,3 % | 7,3 % |
| Perte max (drawdown) | −7,8 % | −8,8 % |
| Alpha t (vs marché équipondéré) | **3,18** | **2,57** |
| Bêta | 0,215 | −0,007 |
| IC quotidien (t) | 0,0794 (3,9) | 0,0599 (3,3) |
| DSR (déflation, N=63 essais) | 0,927 | 0,714 |
| Sharpe avec swap S1 / S2 | 0,94 / 0,81 | 0,72 / 0,61 |
| Folds positifs | 5 / 5 | 5 / 5 |

**Ce qui est acquis** : un modèle à alpha statistiquement solide (α t > 2,5 sur 9 ans hors
échantillon), qui garde l'essentiel de sa performance après coûts de portage (swap) et dont les
gains viennent des indices. **Ce qui manque** : le DSR reste sous 0,95 (gate statistique), les coûts
réels (commission, swap Exness exacts) ne sont que des proxys, et **aucun hold-out scellé** n'existe
sur cette version — tout 2017-2026 a été lu.
**Statut : prêt pour un gel prospectif / paper trading, pas pour du capital réel.**

---

## 2. Ce qui existe concrètement (les actifs livrés dans `D:/SKULD`)

- **Données** : `data/panel_v3/1d/` — 31 actifs × 6 163 dates (2003-05-05 → 2026-12-18),
  140 583 lignes ; labels à 20 jours (rendement `r_h20`, z-score `z_h20`, triple barrière `tb_h20`,
  direction `dir_h20`). `data/spreads_v3.csv` : spread médian par actif, de 0,79 bps (EUR-USD) à
  32,89 bps (GAS), médiane 4,38 bps.
- **Harnais d'évaluation unique** (`src/skuld/evalp.py`, `splits_v3.py`, `multiple_testing.py`) :
  périodes disjointes de 20 séances, rendements simples, filtre spread, coûts réels, t HAC,
  benchmark équipondéré (EW), alpha/bêta, Sharpe couvert roulant, DSR à N compté, null permutation,
  5 folds hors échantillon (2017-18, 19-20, 21-22, 23-24, 25-26).
- **Modèles** :
  - **A1 tabulaire LightGBM** (rangs par date, h=20) : lambdarank négatif, contrôle MSE 0,226,
    spécialistes par classe « pooled » 0,760.
  - **A2 Transformer panel** (PyTorch, GPU, 7 425 paramètres, 60 jours × 54 features, attention
    temporelle + attention entre les 31 actifs) : la version retenue est **A1-night2** ci-dessus.
  - **Hybride D** : moyenne de rangs percentiles Transformer + spécialistes LightGBM (poids 70/30
    exploratoire).
- **Registre des essais** : `docs/TRIALS_V3.md` — **N = 63** essais comptés.
- **Documentation** : `docs/EXP_*.md` (une fiche par expérience), `METHODOLOGIE_V3.md`,
  `RAPPORT_NUIT2` : `reports/NIGHT2_SKULD_2026-12-25.md` + `reports/MORNING_BRIEF_SKULD_2.md` ;
  audit : `reports/audit_a2_metrics.json`.
- **Code** : 20 fichiers de tests (`pytest tests`), venv `D:/SKULD/.venv`, reproductible.

---

## 3. Parcours des essais — ce qui a marché, ce qui a échoué

| étape | résultat |
|---|---|
| Phase 0 — données, panier, harnais | fait : 31 actifs, 2003-2026, 5 folds OOS |
| Phase 1 — 54 features, labels, baselines | fait : EW long = SR 0,48 (référence) |
| Phase 2 — approche **A1** tabulaire (lambdarank) | négatif ; contrôle MSE 0,23 ; spécialistes 0,76 |
| Phase 3 — approche **A2** Transformer panel | NumPy 0,737 → GPU ListNet négatif → **GPU MSE 1,015 (3 seeds)** |
| Diagnostic D0–D3 | causes identifiées : sous-apprentissage, features cross-asset, label trop bruité ; **D1+D2** prometteurs (0,53 / 0,71) en diagnostic |
| Audit | reproduction exacte ; attribution par classe ; swap S1 0,77 / S2 0,63 / S3 0,44 ; q 0,10→1,27 ; commission 1 bp→0,98 |
| **Nuit 2 — Exp A** (arrêt MSE vs val IC × lr 2e-3/3e-4, 5 seeds) | **A1 (MSE, lr 2e-3) = 0,915** ; val IC corrigé = 0,664/0,650 → **MSE gagne** |
| **Exp B** — features D1 + 17 exogènes OROCHI (47+49+17) | 0,768 — IC mieux (0,065) mais portefeuille moins bon |
| **Exp C** — loss IC différentiable | 0,444 — IC max (0,086), mais β 0,631, α t −0,71 |
| **Exp D** — hybride Transformer + specialists | corrélation 0,299 ; **50/50 = 0,807** ; **70/30 = 1,184** (exploratoire) ; 30/70 = 0,624 |
| **Exp E** — FiLM régime (VIX, pente 10-2, vol marché) | 0,174 — **échec net** |

**Leçon des échecs** : ce qui dégrade, ce n'est jamais le signal (l'IC monte souvent avec les
variantes) mais sa **conversion en portefeuille** — le classement capte alors le marché (β élevé,
alpha négatif). Le seul gain réel vient de la **diversification de deux familles de modèles**
(Transformer + LightGBM par classe).

---

## 4. Capacités actuelles de SKULD (ce que le système sait faire)

- **Prévoir, chaque 20 séances, un classement des 31 actifs** et construire un portefeuille long/short
  (q = 15 %, pondération inverse volatilité) avec : Sharpe net **0,92 (A1)** à **1,18 (D70)** ;
  rendement **+6,6 à +7,5 %/an** ; volatilité ~6-7 % ; drawdown max ~−8 % ; turnover ~1,2-1,4 par
  période (≈ 15-18 rééquilibrages annuels) ; 128 périodes disjointes 2017-2026.
- **Tenir les coûts** : spread médian Exness inclus ; avec swaps (grille par classe) : S1 (0,5/2/3 %)
  → 0,72 (A1) / 0,94 (D70) ; S2 (1/3/4 %) → 0,61 / 0,81. Au-delà, la performance s'effondre
  (S3 ~0,44 sur A1) : c'est la limite économique du système.
- **Neutralité au marché** : A1 β ≈ 0 (α t 2,57) ; D70 β 0,22 (α t 3,18).
- **Décomposition** : indices +0,522 (A1) / +0,705 (D70) ; métaux +0,169 / +0,007 ;
  FX −0,010 / +0,046 → **les indices portent le résultat, FX neutre**.
- **Robustesse** : 5/5 folds positifs pour A1 et D70 ; null permutation non recalculée pour A1/D70
  (elle ne l'avait été que pour le baseline 3 seeds de la nuit 1 : max 0,607 < 1,015) ;
  sensibilité q et commissions documentée (audit).
- **Fabrication de variantes** : pipeline complet (features, labels, modèles, loss, early stopping,
  ensemble), GPU/CPU, évaluation automatique par `night_eval.py` (SR net, swap S1/S2, α t, β,
  IC/IC reb, folds, turnover, DSR à N courant, contribution par classe).

---

## 5. Limites, en clair

1. **DSR 0,927 < 0,95** pour D70 (0,714 pour A1) : au regard des 63 essais cumulés, la preuve
   statistique n'est pas encore au niveau exigé.
2. **Aucun hold-out scellé** : la période 2017-2026 a été utilisée pour choisir — le prochain juge
   doit être une période **prospective** (paper trading).
3. **D70 est exploratoire** : le poids 70/30 a été choisi parmi trois (50/50, 70/30, 30/70) ; le
   poids fixe zéro-tuning (50/50) donne 0,807, sous A1 (0,915).
4. **Coûts partiellement réels** : le spread est réel (médiane Exness), mais `commission_bps` et
   `financing_bps_day` de `spreads_v3.csv` sont à 0 (placeholders) ; le swap est traité par grille.
5. **Le modèle « 1,015 » à 3 seeds de la nuit 1** était chanceux : à 5 seeds le même modèle vaut 0,915.
6. Variantes négatives à ne pas refaire : arrêt val IC, D1+exog en features, loss IC seule, FiLM.

---

## 6. Prochaine étape recommandée (courte)

1. **Gel T0** (1er jour de bourse après décision) : figer le modèle — **A1** (5 seeds, base 54, lr 2e-3,
   arrêt MSE) comme référence propre, **D70** en observation secondaire (marqué exploratoire).
2. **Paper trading Exness (démo)** : poids exacts toutes les 20 séances, journal des spreads, swaps et
   exécutions réels ; comparer exécuté vs simulé.
3. **Critères pré-enregistrés** à 6 et 12 mois : net > 0, Sharpe couvert roulant > 0,5,
   DSR recalculé au N courant (63 + essais futurs), écart réalisé/simulé documenté.
4. Après T0, **aucune modification du modèle** sans nouvelle réserve prospective.
