# SKULD v3 — Phase 3.2 : Transformer temporel + attention cross-actifs (approche A2, h=20)

Statut : **fait (conditionnel)** — meilleur modèle A2 (bat l'EW long en Sharpe brut, 5/5 folds
positifs, null passé) mais **alpha non significatif vs EW** (β = +0.47, α t 1.53 < 2) et
DSR@7 0.81 < 0.95 → ne passe pas tous les gates pré-enregistrés.
Script : `scripts/exp_v3_panel_tf.py` ; rapport : `reports/exp_v3_panel_tf.json` ;
modèle : `src/skuld/models_v3/panel_tf.py` ; tests : `tests/test_panel_tf_v3.py`.

## 1. Déclenchement (conditionnel, raison explicite)

Lancé parce que 3.1 a montré un signal de rang réel (IC journalier 0.0471, t HAC 2.54, 4/5
folds positifs ; cf. `docs/EXP_V3_PANEL_MLP.md` § 6), bien qu'économiquement marginal. Objectif :
tester si l'information temporelle (séquence 60 j) et l'attention cross-actifs extraient mieux
ce signal que la photo instantanée du Panel MLP.

## 2. Modèle (NumPy pur — torch absent du venv, pip interdit)

Pour chaque actif i et date t (rows triées par date) :

1. Séquence `S_i` = 60 derniers jours de features v3 **standardisées sur le fit seul**
   (54 colonnes), découpée en **12 patches de 5 jours** (PatchTST-style : 270 entrées/token).
2. Embedding `E = S_patches @ W_e + b_e + P` (d=16, 12 tokens, position apprise).
3. Bloc Transformer temporel 1 couche, 1 tête : `O = softmax(QKᵀ/√d) V`, `Y = LN(E+O)`,
   `Z = LN(Y + FFN(Y))` (FFN 16→32→16, ReLU, LayerNorm sans affine) ; résumé = **dernier token**.
4. **Attention cross-actifs** par date : les h_i des actifs présents (slots 0..30 de `CODES_V3`,
   masque pour les actifs absents) → self-attention 1 tête (d=16), résiduelle + LN.
5. Tête `16 → 16 → 1` (ReLU) → score par actif.

~7.4 k paramètres. Backprop manuelle validée par gradient numérique (13 paramètres + cas
patché dans `tests/test_panel_tf_v3.py`). Régularisation : petit d=16, weight decay 1e-3,
grad-clip 5, early stopping MSE sur validation interne chronologique (15 % finaux du train
purgé) ; pas de dropout (déterminisme strict).

**Hyperparamètres fixés a priori** (aucun ajustement sur validation) : `patch=5`, `d_model=16`,
`d_ff=32`, `lr=2e-3`, `weight_decay=1e-3`, `batch_dates=16`, `max_epochs=30`, `patience=8`,
`seq_len=60` ; seeds 0 et 1. Le choix 12 tokens de 5 j (au lieu de 60 tokens) est un choix de
coût CPU fait avant tout résultat (un seul essai compté, pas de variante de patch testée).

## 3. Protocole d'évaluation

Identique à 3.1 et A1 : folds v3 (`FOLDS_1D_V3`), purge h=20, cible rang CS continu
`rank_pct(z_h20) − 0.5`, mêmes filtres train/test, `scale = rv_20×√20`, harnais `evalp`
(q=0.15, invvol, min_names=10, spreads v3), IC journalier HAC lag 19, Sharpe, t_hac, alpha t
vs EW, folds, DSR au N compté (N total A2 = 7), coûts ×2/×3, null permutation 100 tirages.
IC sur dates de rebalancement (définition A1) : `reports/a2_ic_reb_dates.json`.

## 4. Résultats (`reports/exp_v3_panel_tf.json`)

Référence EW long même fenêtre 2017-2026 (128 périodes, `reports/ew_test_window_v3.json`) :
**Sharpe 0.663, t 2.89, ann 6.42 %, vol 10.2 %, maxDD −19.2 %**, folds 0.19/0.61/0.52/1.32/1.23.

| modèle | Sharpe | t_hac | ann / vol | maxDD | α t vs EW | β (t) | Sh. couvert roulant | IC jour (t) | IC reb dates (t) | folds (f1..f5) | ×2 / ×3 | null p95 / max | DSR@7 | turn |
|---|---:|---:|---|---:|---:|---|---|---|---|---|---:|---|---:|---:|
| EW long (même fenêtre) | 0.663 | 2.89 | 6.4 % / 10.2 % | −19.2 % | – | 1 | – | – | – | 0.19/0.61/0.52/1.32/1.23 | 0.663/0.663 | – | – | 0.01 |
| panel_tf s0 | 0.459 | 1.55 | 4.0 % / 9.6 % | −30.1 % | +1.30 | +0.074 (0.49) | 0.390 | 0.0560 (2.82) | 0.0691 (3.98) | 0.65/1.28/0.25/2.09/−0.32 | 0.400/0.342 | 0.366/0.706 | 0.524 | 1.39 |
| panel_tf s1 | 0.745 | 3.04 | 4.2 % / 5.7 % | −9.5 % | +1.70 | +0.342 (8.12) | 0.571 | 0.0556 (2.51) | 0.0709 (3.44) | 0.06/0.88/0.57/1.56/0.80 | 0.676/0.608 | 0.362/0.758 | 0.821 | 1.21 |
| **panel_tf ensemble** | **0.737** | **3.36** | 5.1 % / 7.1 % | **−9.3 %** | **+1.53** | **+0.465 (12.25)** | **0.318 (t 0.98)** | **0.0630 (2.95)** | **0.0803 (4.41)** | **0.46/1.02/0.47/1.48/0.24** | **0.674/0.610** | **0.278/0.485** | **0.807** | 1.33 |

IC par fold ensemble (jour) : f1 −0.013, f2 +0.133, f3 +0.057, f4 +0.055, f5 +0.083 (4/5 > 0).
Null ensemble : mean −0.168, p95 0.278, **max 0.485 < observé 0.737** → observé hors de la
distribution nulle (100 tirages). Validation interne : meilleure val MSE 0.0822-0.0837 vs
variance 0.0832 (ΔR² ≤ 0.012, comme 3.1 : signal d'ordre, pas de niveau).

## 5. Lecture

- **Apport du temporel + cross-actifs par rapport à 3.1** : IC journalier 0.063 vs 0.047
  (t 2.95 vs 2.54), IC sur dates de rebalancement 0.080 vs 0.053 (t 4.41 vs 2.59) ; Sharpe
  0.737 vs 0.525 ; folds positifs 5/5 vs 4/5 ; null passé (max 0.485 < 0.737) vs non passé ;
  et le modèle ne s'effondre pas (scores variables partout). L'information séquentielle
  apporte donc quelque chose sur le classement.
- **Mais le gain économique est porté par le β** : β = +0.465 (t 12.25) ; alpha vs EW
  +1.65 bps/période (≈ +2.1 %/an) avec **α t = 1.53 < 2** ; Sharpe couvert roulant 0.318
  (t 0.98) < 0.5. Autrement dit le portefeuille long/short charge les actifs à β élevé dans
  un échantillon où le marché monte : le Sharpe brut 0.737 dépasse l'EW 0.663 de +0.074, mais
  l'alpha indépendant du marché n'est pas établi.
- **Gates pré-enregistrés** (ROADMAP 3.3 / 2.1) : α t > 2 **non** (1.53) ; Sharpe couvert
  roulant > 0.5 **non** (0.318) ; DSR ≥ 0.95 **non** (0.807) ; folds positifs **oui** (5/5) ;
  null **oui** ; coûts ×2/×3 : 0.674 / 0.610 — reste positif mais passe sous l'EW (0.663) à ×3.
- **Seeds** : dispersion importante (s0 SR 0.459 / α t 1.30 vs s1 0.745 / α t 1.70 ; s0 a un
  fold négatif f5). L'ensemble est proche de s1 — pas une garantie de stabilité.
- **Coûts** : turnover 1.33 ; ×2 0.674, ×3 0.610 (vs 0.737 à ×1) → sensible mais positif.

## 6. Verdict 3.2

- **Meilleur modèle A2** : bat l'EW long sur le Sharpe brut et le t_hac sur la même fenêtre,
  folds 5/5 positifs, null passé, IC le plus fort des modèles A2 (0.063 jour / 0.080 reb dates).
- **Pas retenu comme gagnant sans réserve** : l'alpha vs EW n'est pas significatif (t 1.53) et
  s'explique largement par un β marché de +0.47 ; DSR@7 0.81 < 0.95 ; Sharpe couvert roulant
  0.32 < 0.5. Les critères pré-enregistrés ne sont pas tous satisfaits.
- Piste (hors périmètre de ce chantier) : construction β-neutre / poids pénalisés par le β
  pour isoler l'alpha, ou test sur un échantillon hors marché haussier ; sinon l'apport
  démontré est « classement + exposition marché », pas « alpha démontré ».

## 7. Essais comptés

| # | essai | résultat (ensemble) |
|---|---|---|
| 7 | `panel_tf` — Transformer temporel 60 j (12 patches × 5 j) + attention cross-actifs | IC 0.0630 (t 2.95), IC reb 0.0803 (t 4.41), SR 0.737, α t 1.53, DSR@7 0.807, null passé |

**N compté A2 total = 7** (6 en 3.1 + 1 en 3.2). Aucun ajustement d'hyperparamètre sur
validation n'a été fait pour 3.2.
