# SKULD v4.0 — Architecture Finale Fusionnée (First-Principles, Carry-First, Double Livre, 2 Axes Strictement Séparés)

**Version** : 4.0.0 — fusion critique des 4 architectures (`Claude`, `gptLuna`, `gpt`, `Gemini`)  
**Date** : 2026-12-29 · **État hérité** : `N_cumule = 72` (`N_eff` conservateur = `73` avec `T71b`), `N_era = 0`, `N_forward = 0`  
**Budget v4 fermé** : **`≤ 24` essais (`16` Axe 1 + `8` Axe 2, soit `N ≤ 96`)**  
**Sources vérifiées** : `SKULD_V3_EXNESS_AND_AUDIT_REPORT.md`, `SKULD_V3_4CHANTIERS_REPORT.md`, `SKULD_V3_SPEC_SNAPSHOT.md`, documentation officielle Exness & recalculs Python.  
**Étiquettes** : `VERIFIE` = source primaire ou recalcul direct · `HERITE` = mesure issue des rapports v3 · `HYPOTHESE` = choix/ordre de grandeur à mesurer · `NON_MESURE` = absent (jamais remplacé par `0` dans une décision).

---

## §0. Diagnostic Forensique Consolidé (Ce que la v3 mesure réellement)

Avant tout nouvel entraînement, la fusion met au jour **9 faits critiques** qui invalident plusieurs hypothèses implicites de v3 :

| # | Constat | Preuve vérifiée | Conséquence pour v4.0 |
|---|---|---|---|
| **D1** | **Swap `USA30` sous-estimé d'un facteur `10`** | Doc officielle Exness (*Indices*) : **`US30 pip size = 1`** (`US500 = 0,1`, `USTEC = 0,1`) `VERIFIE`. Vrai swap long : `−10,50 × 1 / 49 609,199 × 1e4 = −2,117 bps/j` (**`−7,73 %/an`**) et non `−0,212 bps/j`. | Les 3 indices US coûtent tous **`7,73 % à 8,37 %/an`** en long (`0` en short). Tous les scénarios « stressés » v3 de `D70` étaient **optimistes**. |
| **D2** | **Le stress `−3 %/an` n'en est pas un** | Les swaps longs mesurés sur indices US sont `2,6×` à `2,8×` plus élevés que `−3 %/an` (`−0,8219 bps/j`). | **Interdiction** de remplacer un `NON_MESURE` par `0` ou `−3 %/an` en décision finale. |
| **D3** | **`DSR` v3 calculé sur la meilleure phase (`k=0`)** | Recalcul Python (`T = 9,7 ans`, `N = 71`, `SR0_ann ≈ 0,773`, `SE ≈ 0,321–0,330`) : `DSR(k=0, 1,184) ≈ 0,894` (`0,920` avec skew/kurt) ; **`DSR(tranché, 0,718) ≈ 0,433`** `VERIFIE`. | Pour `DSR ≥ 0,95` à `N = 72`, il faut **`SR_ann ≥ 1,30`**. `0,718` est sous la barre candidat (`0,50`). |
| **D4** | **Aucun hold-out historique vierge** | Les folds v3 couvrent `2017 → 2026-12-18`, tous consultés et utilisés pour sélectionner `A1/S/D70/T64–T72`. | Tout l'historique `≤ 2026-12-18` est **`SEEN_DEV`**. Seul le **forward futur gelé** est vierge. |
| **D5** | **Anomalie de réconciliation `beta_neutral` (`1,55×`)** | Ratio `SR tranché / moyenne des 20 phases` : `D70 = 0,93` (`0,717/0,769`), `A1 = 1,08` (`0,577/0,536`), **`D70 beta_neutral = 1,55` (`0,839/0,540`)** `VERIFIE`. | **Audit obligatoire en Phase A** du moteur `beta_neutral` avant d'en croire le `SR 0,839/0,854`. |
| **D6** | **Biais possible `close[t]` & `S` mono-seed** | Features lues à `close[t]` et PnL démarré à `close[t]` ; `S_old = seed 0` (`T65` : seed 0 `0,698` vs 5 seeds `0,482`) `HERITE`. | Tester systématiquement l'exécution décalée **`t+1`, `t+2`** et **≥ 5–10 seeds**. |
| **D7** | **`cs_*` doublons exacts & `dow/month` détruits** | Dans `A1`, `rang(rang) == rang` (`15` colonnes dupliquées) et `dow`/`month` constants par date (leur rang n'encode que le nombre d'actifs présents) `VERIFIE`. | Supprimer ces artefacts ; utiliser 3 flux disjoints **`TS / CS / Contexte`**. |
| **D8** | **Écart `T72` non significatif statistiquement** | `SE(IC_neutre) = 0,0344 / 2,21 = 0,0156` `VERIFIE`. `A1 (0,0344)` vs `T72 (0,0257)` vs `T64 (0,0183)` sont tous dans **`~0,5–1,0 SE`**. | Utiliser uniquement des **tests appariés (`ΔIC`)** avec `MDE` pré-enregistrée. |
| **D9** | **12 paires FX = 7 degrés de liberté** | Le rang algébrique de la matrice de devises est `7` `VERIFIE`. Plus `12` indices fortement corrélés. | Regrouper en blocs/facteurs et mesurer la **largeur effective `(Σλ)²/Σλ²`**. |

*(Correction importante sur `USA500` : le rapport v3 note aussi une incompatibilité entre le spread en points `0,40–0,50 pt` et le `$/lot` all-in `0,28 $/lot` — à lever directement via `symbol_info()` MT5 en Phase A.)*

---

## §1. Porte 0 — Équation Économique du Swing & Double Livre (`A + B`)

### 1.1 Équation maîtresse par actif, direction et horizon

Pour un actif $i$, une direction $s \in \{+1, -1\}$, un horizon $h$ séances ($D(h)$ jours calendaires) :

$$\mu^{\text{net}}_{i,s,h,t} = s \cdot \mathbb{E}_t[r^{\text{gross}}_{i,h}] + s \cdot \mathbb{E}_t[\text{Div}_{i,h}] - C^{\text{tx}}_{i,\text{AR}}(t) + \sum_{\tau \in \mathcal{R}(t,h)} m_{i,\tau}\, q_{i,s,\tau,t}$$

- **$q_{i,s,\tau,t}$** : cashflow de swap **signé** (`< 0` = débit payé, `> 0` = crédit reçu), avec **`m_{i,τ} = 3`** le jour réel de triple swap du symbole (mercredi FX/métaux sauf exceptions comme `USDCAD` jeudi ; vendredi indices/énergies).
- **Dividendes (`Div`)** : les CFDs indices Exness appliquent des ajustements de dividendes selon le sens `VERIFIE` (ignorés en v3).
- **Comparaison au cash (`r_cash`)** : un rendement annualisé de `3,5 %–4,6 %` (swap-free) doit toujours être évalué **au-dessus du taux court USD** (rendement excédentaire, `excess return`).

**Seuil d'amplitude ex ante (`IC_BE`)** :

$$\text{IC}_{\text{BE}}(i,s,h,t) = \frac{C^{\text{tx}}_{i,\text{AR}} - \sum m_{i,\tau} q_{i,s,\tau,t} - s \cdot \text{Div}_{i,h}}{\sigma_{i,h,t} \cdot \mathbb{E}[|z|]}$$

**Nuance critique sur l'horizon `h`** : raccourcir `h` de `20j` à `5j` **ne réduit pas** la facture quotidienne de swap si le portefeuille reste **investi en continu** (`100 %` brut) — cela ne réduit le swap *par trade* que si le moteur reste **en cash** entre les signaux, tout en multipliant le turnover/spread. Ce qui décide vraiment, c'est **`α quotidien > financement quotidien`**.

### 1.2 Architecture Double Livre (`A = CFD Exness MT5` + `B = Futures symétrique`)

Un **seul Axe 1** produit des distributions calibrées ; **deux adaptateurs Axe 2** permettent de combiner continuité immédiate et optimisation structurelle du financement :

| Livre | Véhicule | Financement | Rôle dans SKULD v4.0 |
|---|---|---|---|
| **Livre A** *(continuité immédiate)* | **CFD Exness MT5 (swaps réels)** | Asymétrique : long indices `~7,7–8,4 %/an`, short `0` ; un book L/S paie la somme des marges courtier | Continuité directe sur les `31` instruments v3, **zéro `NON_MESURE`**, adapté aux jambes à portage nul/faible. *(Swap-free = sensibilité/option bonus uniquement : Exness surveille et peut révoquer le statut overnight `VERIFIE`.)* |
| **Livre B** *(cible structurelle)* | **Futures exchange-traded** (`MES/MNQ/MGC/6E/6J` + **taux `ZT/ZF/ZN/ZB`**, **grains/softs**) | **Intégré dans la base, quasi symétrique** entre long et short + frais exchange/clearing & roll | **Supprime le markup asymétrique CFD** et **élargit la largeur effective** (taux, énergie, grains absents de v3). Prix de fill sur contrat actif non back-adjusté ! |

### 1.3 Collecte MT5 automatique & Financement *point-in-time*

1. **Collecte `symbol_info()` via API Python MetaTrader5** : relever automatiquement `swap_long`, `swap_short`, `swap_mode`, `swap_rollover3days`, `point`, `contract_size`, `bid`, `ask`, devise et statut du compte (élimine définitivement les erreurs manuelles type `D1 USA30`).
   - *Test d'invariance automatique* : deux indices en même devise (ex. `US500`, `US30`, `USTEC`) doivent produire des taux annualisés du même ordre de grandeur.
2. **Modèle de financement historique *point-in-time*** (interdit d'appliquer les taux 2026 à 2017–2021 où les taux étaient proches de zéro !) :
   - Indices : $f_{\text{long}}(t) = r_{\text{ref}}(t) + m_L$ ; $f_{\text{short}}(t) = -r_{\text{ref}}(t) + m_S$.
   - FX : $f_{\text{long}}(t) = (r_{\text{cotée}}(t) - r_{\text{base}}(t)) + m_L$ ; inverse en short.
   - `r_ref` tiré de FRED (**décalé de `t−1`**, vintages ALFRED) ; marges courtier `m_L, m_S` calibrées sur les relevés MT5.
3. **Règle dure** : tout couple `(actif, direction, horizon)` avec une seule composante de coût `NON_MESURE` est **exclu (`w = 0`)** de toute décision de portefeuille.

### 1.4 Puissance statistique (`MDE`) & Registre `N_trials`

- Sur `128` blocs de `20j` (`~9,7 ans`), `SE(SR_ann) ≈ 0,32` → **`MDE_SR ≈ 0,88`** (`≈ 3,6 %/an` à `vol 4,1 %`). Deux variantes corrélées à `0,8` ont une `SE` de différence `≈ 0,20` (un écart `+0,007` comme `T71b` ou `+0,12` comme `beta_neutral` est dans le bruit).
- Prouver un `SR = 0,7` en forward (unilatéral `5 %`, puissance `80 %`) demande **`~12,6 ans`** : le forward valide **l'exécution, les swaps réels, la calibration et détecte les dérives** — il ne prétend pas prouver l'edge en 6 mois.
- **Compteurs canoniques** : **`N_cumule = 72`**, **`N_era = 0`**, **`N_forward = 0`**.
- **Borne conservatrice** : publier systématiquement `DSR / PBO / SPA` avec **`N_eff = 73`** (incluant l'essai exploratoire `T71b`).
- **Budget fermé v4** : **`≤ 24` essais (`16` Axe 1 + `8` Axe 2, soit `N ≤ 96`)**. Tout essai (feature, cible, horizon, hyperparamètre, loss, poids de stacking, contrainte QP) est enregistré **avant résultat** dans `trials_registry.jsonl` (append-only, hash chain, valeurs inconnues = `null`).

---

## §2. Axe 1 — Information, Prédiction Probabiliste & Risque (`N1 → N5`)

L'Axe 1 ne connaît ni les swaps Exness, ni les règles de sizing. **Contrat de sortie immuable** : `μ_raw`, `μ_neut`, quantiles `q05…q95`, incertitude épistémique, `σ̂_h`, bêtas dynamiques `β_{i,t}` et matrice de covariance préquentielle `Σ̂_t`.

### N1 — Univers en Blocs Factoriels, Macro *Vintage-Safe* & `Q0`

- **Restructuration des 31 séries (`Livre A`)** : reclasser `LIGHT`, `BRENT`, `GAS` en **`Énergie`** (hors métaux) et `COPPER` en **`Métal industriel`**.
  - **Devises (`12` paires)** → modéliser les **`7` facteurs devise**, reconstruire la partie facteur + isoler le résidu propre à la paire.
  - **Indices US (`4`)**, **Europe (`5`)**, **Asie-Pacifique (`3`)**, **Métaux précieux (`3`: `XAU, XAG, XPT`)**, **Industriel (`1`: `COPPER`)**, **Énergie (`3`: `LIGHT, BRENT, GAS`)**.
- **Extension `Livre B` (Futures)** : ajouter **taux souverains (`ZT, ZF, ZN, ZB`)** et **grains/softs** peu corrélés ; **réserver une sous-liste d'actifs gelée** avant entraînement pour tester la généralisation transversale.
- **Indice de largeur effective** : publier **`(Σλ)² / Σλ²`** chaque année. Tout ajout d'actif doit augmenter la largeur effective.
- **Données externes *point-in-time*** : `ALFRED/FRED` (taux `DGS2/5/10/30`, pente `10Y–2Y`, taux réels `DFII10`, spreads de crédit, `DTWEXBGS`), **`Cboe VIX` + structure par terme**, positionnement **`CFTC` hebdomadaire** (mesuré mardi, **disponible vendredi uniquement !**).
- **`Q0` bloquant** : alignement UTC, détection des sauts de roll CFD, masques de fermeture/fériés, cohérence OHLC, provenance/hash de chaque série.

### N2 — Architecture Features en 3 Flux Disjoints (`TS / CS / Contexte`)

**Suppression définitive des doublons `cs_*` et du rangement de `dow/month` (`D7`).**

1. **Snapshot cross-sectionnel *as-of*** : pour corriger l'asynchronie FX/US/EU/Asie, chaque valeur porte `available_at_utc < t` et **`staleness`**. Les rangs transversaux ne sont calculés que sur les actifs réellement disponibles au snapshot $t$ (masque explicite).
2. **3 flux strictement disjoints** (test de colinéarité `|ρ| < 0,95` à l'admission) :
   - **Flux `TS` (temporel propre à l'actif)** : z-score causal glissant `252j` (clippé `±4`) → *« inhabituel pour cet actif ? »*.
   - **Flux `CS` (transversal *as-of*)** : rang percentile gaussien dans l'univers **et** intra-bloc → *« plus fort que ses pairs aujourd'hui ? »*.
   - **Flux `Contexte` (macro, régimes, calendrier)** : standardisé sur le train uniquement, **jamais mis en rang**.

| Famille | Features clés (`available_at_utc < t`) |
|---|---|
| **Momentum / MR** | `ret` vol-ajustés `1/5/10/20/60/120j`, `252j−21j`, croisements EWMA, z-scores `5/20/60j`, résidu au bloc |
| **Volatilité & Forme** | `RV 5/10/20/60`, `Parkinson`, `Garman-Klass`, *downside semivariance*, `vol-of-vol`, *skew/kurtosis* glissantes, `drawdown/drawup` |
| **Carry de marché** | Différentiel de taux FX, pente de courbe futures, rendement de roll *(les swaps courtier restent **strictement en Axe 2**)* |
| **Cross-asset & Régimes** | Dispersion CS, corrélation moyenne, largeur, `VIX` & structure par terme, courbe des taux, `CFTC` décalé, `HMM/Kalman` filtrés |
| **Calendrier & Qualité** | Jour, fin de mois, réunions banques centrales *(non rangés)*, `staleness`, `missing-mask`, flag de qualité |

### N3 — Cibles Multi-Horizons `{5, 10, 20, 60}j` & Purge/Embargo

- **4 horizons retenus** (`H = {5, 10, 20, 60}` séances — `40j` retiré pour économiser des degrés de liberté ; la tranche marginale `20→60j` couvre l'horizon lent).
- **Double cible physique en `bps` (plus de rang uniforme `[-0,5; +0,5]` !)** :
  - **`r_raw(i,t,h)`** : rendement logarithmique exécuté à **`t+1`** (plus à `close[t]`, corrige `D6` !).
  - **`ε_neut(i,t,h) = r_i,h − β̂_{i,t}ᵀ · F_h`** : résidu orthogonal aux **3 facteurs causaux** (actions, dollar, commodités ; `β̂` par filtre de Kalman strictement passé) — **sans levier implicite `σ_i/σ_mkt`**.
  - Cibles auxiliaires : `log(RV_h)`, quantiles `{0,05 ; 0,10 ; 0,25 ; 0,50 ; 0,75 ; 0,90 ; 0,95}`, `z = ε / (σ̂_t√h)` uniquement pour stabiliser le réseau (reconverti immédiatement en `bps` via `σ̂` préquentiel).
- **Purge & Embargo** :
  - *Walk-forward expansif (train avant test, réentraînement annuel)* : **purge = `h_max = 60` séances**.
  - *Validation bilatérale (`CSCV/PBO`)* : purge `60j` + **embargo conservateur `L_max + h_max = 252 + 60 = 312` séances**.

### N4 — Panel de Modèles (IA / ML / DL)

| Étage | Spécification | Loss & Régularisation | Calcul |
|---|---|---|---|
| **`B0`** | `μ = 0` (+ variante dérive historique), Student-*t* à `σ̂` EWMA/HAR | Barre minimale à battre en **`CRPS`** | CPU (`< 1 min`) |
| **`B1`** | `Ridge` / `ElasticNet` / `Huber` / quantile linéaire + **pooling hiérarchique *empirical Bayes*** (global → bloc → actif) | `λ ∈ {1, 10, 100}` (inner WF uniquement) | CPU (`< 3 min`) |
| **`B2`** | `HMM` `2–3` régimes (**filtré *forward-only***, jamais smoothed) + Kalman des bêtas | Probabilités `P(s_t \| I_t)` en contexte | CPU (`< 5 min`) |
| **`M1`** | **LightGBM CPU Windows** (+ CatBoost challenger), **poolé avec catégorie de bloc** *(fini les 3 spécialistes isolés biaisés `sp500` !)* | `Huber` + quantiles, `num_leaves ∈ {15, 31}`, `min_data_in_leaf ≥ 300–500`, `lr 0,02`, `colsample 0,6–0,7`, `reg_lambda 5–10`, **10 seeds**, early stop chronologique | **CPU Windows** |
| **`M2`** | **Panel Transformer v4 (`TS 60j` + `CS` + `Contexte`)**, `d_model = 32`, `2` têtes, `1–2` blocs temporel + `1` transversal masqué, `≤ 40k` params, **4 têtes multi-horizons `{5,10,20,60}`** | **`0,4·(1−IC_date) + 0,4·Huber + 0,2·Pinball`**, `dropout 0,10–0,25`, `AdamW (wd 1e-3..1e-2)`, cosine + warmup, EMA poids, grad clip, **10 seeds** *(fini `MSE + dropout 0` !)* | **GPU local `GTX 1660 Ti` (`AMP fp16`, `GradScaler`, pas de `bf16`)** |
| **`M3`** | **Moteur de Risque** : `HAR` (range) + `LGB log(RV_h)` ; covariance **`Ledoit-Wolf`** sur rendements `2j` (absorbe l'asynchronie), `DCC` challenger uniquement si gain `QLIKE` | Cible : `E[r²/σ̂²] ∈ [0.9, 1.1]` et matrice PSD stable | CPU Windows |
| **`E`** | **Stacking OOF pondéré** (`w ≥ 0`, `Σw = 1`, rétréci vers équipondéré, appris uniquement sur OOF passé) | Remplace le `0,7 / 0,3` choisi à la main en v3 | CPU (`< 2 min`) |

### N5 — Calibration, Incertitude & Validation Statistique

- **Scores propres** : `CRPS`, `log-score`, `pinball`, `PIT` (par bloc × horizon × régime), **`CQR Mondrian`** (repli hiérarchique si cellule `LOW_N`, mise à jour avec **retard `h`**).
- **4 `IC` obligatoires** : `IC_CS` (quotidien transversal), `IC_TS` (*within-asset*), `IC_bloc`, et **`IC_neutre`** (sur `ε_neut`).
- **Inférence robuste** : `Newey–West` (`lag ≥ h−1`), `Driscoll–Kraay` en panel, bootstrap circulaire par blocs de dates, `LOYO` (avec et sans 2020).
- **Multiplicité (rôles distincts)** : **`DSR`** (Sharpe net final, `N_cumule` conservateur `73+`), **`PBO/CSCV`** (fragilité de sélection sur blocs purgés), **`SPA` Hansen** (amélioration vs référence).
- **Causalité CI (bloquante)** : perturbation future **`max_abs_diff == 0.0`**, signal planté retrouvé, labels permutés → `IC ≈ 0`.

---

## §3. Axe 2 — Audit (`2a`) puis Optimiseur Convexe Carry-Aware (`2b`)

### 3.1 Axe 2a — Audit & Réconciliation (obligatoire avant optimisation)

- Réconciliation exacte **`tranché 1/20` vs moyenne des 20 phases `::20`** (expliquer le `1,55×` de `D70 beta_neutral` `D5`).
- Publication systématique des 3 couches de coûts : **mesurés**, **scénarios (`stress`)**, **`NON_MESURE`**.
- Décomposition complète `α`, `β_sp500`, `β_usd`, `β_commods`, `R²` et IC des bêtas.

### 3.2 Axe 2b — Optimiseur Convexe Multi-Périodes (`w⁺ / w⁻`)

On convertit les prévisions cumulées `{5, 10, 20, 60}j` en **alphas journaliers marginaux par tranche** :

$$\phi_1 = \frac{\hat{\mu}_5}{5}, \quad \phi_2 = \frac{\hat{\mu}_{10} - \hat{\mu}_5}{5}, \quad \phi_3 = \frac{\hat{\mu}_{20} - \hat{\mu}_{10}}{10}, \quad \phi_4 = \frac{\hat{\mu}_{60} - \hat{\mu}_{20}}{40}$$

Avec ajustement **prudent (`LCB`)** : $\tilde{\phi}_{i,b} = \text{signe}(\phi_{i,b}) \cdot \max(|\phi_{i,b}| - \kappa \cdot \text{se}_{i,b},\, 0)$, dividendes signés inclus dans $\tilde{\phi}$, et décomposition convexe **`w_b = w_b⁺ − w_b⁻`** ($w_b^+, w_b^- \ge 0$) :

$$\max_{w^+, w^- \ge 0} \; \sum_{b=1}^{4} \Big[ d_b \big( \tilde{\phi}_b^\top w_b - (f_L^\top w_b^+ + f_S^\top w_b^-) \big) - \frac{\gamma}{2} d_b \, w_b^\top \hat{\Sigma}_t w_b - c_{\text{tx}}^\top |w_b - w_{b,\text{prev}}| \Big]$$

sous contraintes dures :
- **Exclusion stricte** : **`w_i = 0`** si `spread`, `commission` ou `swap` est `NON_MESURE`.
- **Neutralité factorielle** : $|B_t^\top w_b| \le \epsilon$ (actions, USD, commodités).
- **Vol-targeting causal** : $\|\hat{\Sigma}_t^{1/2} w_b\| \le \sigma_{\text{cible}} / \sqrt{252}$ (si une contrainte bloque l'atteinte de la vol cible, garder le risque plus bas sans relâcher les contraintes).
- **Concentration** : $\|w_b\|_1 \le G$, $|w_i| \le u_i$, plafonds par bloc et par devise.
- Seule la **tranche 1** est exécutée ; le problème est ré-optimisé chaque séance (**solveur `cvxpy` / `Clarabel` ou `OSQP`**, `< 10 ms`).

*Convexe dès que `f_L + f_S ≥ 0` (garanti par des marges courtier positives). La pénalité `L1` crée automatiquement la **no-trade zone**.*

### 3.3 Protocole de Stress & Exécution

| Test | Exigence |
|---|---|
| **Carry** | Publier **swap-free / swap réel MT5 / swap `×1,5` / swap `×2`** ; décision sur **swap réel** (`Livre A`) et frais/rolls réels (`Livre B`) |
| **Spread & Latence** | `spread ×2` + exécution testée à **`t`, `t+1`, `t+2`** (doit survivre à `t+1`) |
| **Calendrier** | `tranché 1/20` **ET** distribution des 20 phases `::20` (moyenne, médiane, min, std) + QP continu quotidien |
| **Placebo** | Décalage circulaire temporel `> 60j` (`1 000` tirages) + permutation intra-bloc sur le brut (`> p95`) |
| **Crise** | Corrélations/vols `2020` & `2022` imposées à `Σ̂` + `LOYO` + sensibilité `±30 %` sur `γ, κ, caps` |

---

## §4. Roadmap `A → E`, Budget & Pivots (Zéro Gel / Zéro Abandon)

| Phase | Contenu exact | Essais | Gate `GO / FIX / PIVOT` | Calcul / Disque |
|---|---|---:|---|---|
| **A — Audit Forensique & Coûts** | API MT5 (`symbol_info` 31 actifs + dividendes) ; fix `USA30` (`D1`) & contradiction `USA500` ; réconciliation `1,55×` (`D5`) ; test `t+1` (`D6`) ; financement *point-in-time* ; registre `N=72` (`N_eff=73`) | `0` | Écart réconciliation `< 0,1 %/an` ; **`0 NON_MESURE`** sur actifs tradés ; perturbation future `= 0.0` | `< 2 Go`, `< 2 h` |
| **B — Double Univers & `TS/CS`** | Ajout `ALFRED/FRED`, `VIX`, `CFTC` ; flux `TS/CS/Contexte` *as-of* ; **Livre B** (futures taux + grains) ; `Q0` ; `H = {5, 10, 20, 60}` | `0` | Largeur effective en hausse **`≥ +30 %`** *(sinon rester 31 actifs + FRED)* ; `0` violation *as-of* | `< 3 Go` *(ou devis Databento)* |
| **C — Axe 1 (`B0 → E`)** | `B0/B1/B2`, `M1` (`LGB/CatBoost` CPU, 10 seeds), `M2` (`Panel TF v4` `GTX 1660 Ti AMP fp16`, 10 seeds), `M3` (`Ledoit-Wolf/DCC`), `E` (stack OOF) + `CQR Mondrian` | **`≤ 16`** | `IC_neutre ≥ 0,034` (`t_DK ≥ 2,0`), `ΔIC` apparié vs `A1 ≥ 0`, `CRPS` bat `B0` (IC95), `E[r²/σ̂²] ∈ [0.9, 1.1]`, `LOYO` majoritairement `> 0` | CPU `1–2 h`, GPU `1–4 h` |
| **D — Axe 2 (`QP w⁺/w⁻`) & Stress** | Solveur multi-périodes `φ1..φ4` sur **Livre A** et **Livre B**, stress complets, placebo, `DSR/PBO/SPA` | **`≤ 8`** | `SR_net` **au-delà du cash `≥ 0,60`** en swap réel (`> 0` à `swap ×1,5`), `PBO < 0,30`, `SPA p < 0,10`, `maxDD ≤ 2× vol ann.` *(DSR lu en 3 niveaux : `≥0,95` fort, `0,5–0,95` candidat, `<0,5` shadow seul)* | `< 2 Go`, `< 1 h` |
| **E — Forward Gelé (`N_forward = 1`)** | Hashes figés (`modèle + policy + coûts`), paper/shadow quotidien `≥ 6 mois` avec audit continu des swaps/dividendes/slippage réels | `N_fwd=1` | Coût réalisé `≤ 1,2×` modèle, calibration stable, zéro incident critique | `< 1 Go` |

**Pivots pré-enregistrés (ordre de priorité)** :
1. **`P1` (`Livre B` prioritaire)** : si `Livre A` (CFD) reste négatif/marginal net en swap réel malgré l'optimiseur `w⁺/w⁻` alors que le brut est positif → basculer le capital de recherche sur **Livre B (Futures symétrique)**.
2. **`P2` (`Livre A` asymétrique sélectif)** : tant que `Livre B` est en attente de données, restreindre `Livre A` aux jambes à portage faible/nul en surveillant explicitement le biais directionnel.
3. **`P3` (Turnover)** : si le turnover domine sur `φ1`, augmenter `κ` et allonger les tranches actives.
4. **`P4` (Signal faible)** : enrichir l'univers (`taux, grains, macro`) avant d'agrandir la capacité des réseaux de neurones.
5. **`P5` (Produit de risque)** : si l'alpha directionnel pur reste sous `MDE`, pivoter le cœur sur la **prévision de volatilité/covariance (`M3`)** pour de l'allocation par risque, avec signal directionnel borné.

---

## §5. Synthèse des Ruptures `SKULD v3 → v4.0`

| Dimension | SKULD v3 | SKULD v4.0 (Fusion finale) |
|---|---|---|
| **Coûts & Financement** | `USA30` pip faux (`×10`), stress `−3 %/an`, `23` `NON_MESURE`, dividendes absents | **API Python MT5**, `USA30` corrigé (`−7,73 %/an`), dividendes, **point-in-time `r_ref + m_L`**, **`0 NON_MESURE`** |
| **Véhicule** | CFD Exness seul | **Double Livre** : `Livre A` (CFD MT5 mesuré) + `Livre B` (Futures symétrique + taux/grains) |
| **Univers** | `31` actifs vus comme indépendants | Blocs factoriels (`7` facteurs devise, `Énergie` séparée), largeur effective `(Σλ)²/Σλ²` |
| **Features & `cs_*`** | Doublons `rang(rang)`, `dow/month` constants, date locale | **3 flux disjoints `TS / CS / Contexte`** avec snapshots ***as-of*** (`available_at_utc < t`, `staleness`) |
| **Cibles & Horizons** | Rang uniforme `20j` seul | **`{5, 10, 20, 60}j`**, double cible **`r_raw` + `ε_neut` (bps, sans levier implicite)**, quantiles, `log(RV)` |
| **Modèles** | `A1` (`1` couche, `MSE`, `do=0`) + `LGB` `1` seed `sp500`-biaisé | `B0 → B1 → B2(HMM/Kalman) → M1(LGB/CatBoost CPU 10 seeds) → M2(Panel TF AMP fp16, Huber+Rank+Pinball) → M3(LW/DCC) → E` |
| **Axe 2** | `tranché 1/20` égalitaire + `beta_neutral` instable (`1,55×`) | **Axe 2a (Audit)** puis **Axe 2b (QP convexe `w⁺/w⁻` multi-périodes `φ1..φ4`)** + `LCB` + `L1 turnover` |
| **Validation & Essais** | `DSR` sur `k=0`, `N=72` (dont `T71b` hors budget), `2017–2026` réutilisé | `tranché` + `20` phases + `PBO/SPA/DSR`, **`N_cumule=72` (`N_eff=73`)**, budget **`≤ 24`**, `forward` gelé |
