# SKULD v3 — registre des essais (N compté)

Règle : 1 essai = 1 variante pré-enregistrée évaluée (y compris les ajustements de
paramètres choisis sur le train/validation). Le DSR ne doit jamais être rapporté avec un N
inférieur au nombre d'essais réellement évalués. Les **baselines** (EW, momentum 12-1,
mean-reversion 5j, trend, low-vol, vol-target) et le socle vol (σ_combo) sont des
**références** : ils ne comptent pas comme essais.

La refonte v3 repart de **N = 0** (l'historique de la phase 2 est dans `docs/TRIALS.md`,
N=203 — il reste la référence de la phase 2, pas de la v3).

| vague | contenu | essais | cumul N |
|---|---|---:|---:|
| Phase 0 (23/12) | panel 31, features, labels, folds, spreads, harness check | 0 (références) | **0** |
| Phase 1 (23/12) | baselines naïves + σ_combo (HAR×GJR) — références | 0 (références) | **0** |
| **Total compté au 23/12/2026** | | | **0** |

## À venir (à compléter vague par vague)

- Phase 2 (approche A1 : tabulaire + lambdarank) — chaque variante d'entraînement / de cible /
  d'hyperparamètre testée sur le harnais s'ajoute ici.
- Phase 3 (approche A2 : réseau panel) — idem.
- Phase 4 (validation finale).
