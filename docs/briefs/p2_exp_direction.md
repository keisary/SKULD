# Brief — worktree wt/exp-direction (SKULD phase 2, vague B)

## Contexte
Recherche : `docs/research/direction.md` (verdict : `1{r_h>0}` est dominé par la dérive par instrument ;
AUC plafonnée ~0.53 ; le conditionnel est du bruit ; l'information est cross-sectionnelle — IC 0.036–0.061).
Le bloc `① c)` de `scripts/run_heads.py` (cibles cross-sectionnelles `p_dir_cs`, `mu_z_cs`, `qz_cs_*`)
existe dans le code mais n'a tourné que pour h=20/f1 (colonnes absentes des autres prédictions
`out/preds/1d/h{1,5,20}` sauf h20/f1). Idem `pi` (prior de dérive par instrument) n'existe pas.

## Ta zone de travail
Worktree `D:/SKULD_wt/exp-direction` (branche `wt/exp-direction`). Tu commites TOI-MÊME ici
(dérogation explicite : commits atomiques `feat(...)`, `test(...)`, `docs(...)`), tu ne pousses pas,
tu ne merges pas, tu ne touches jamais `D:/SKULD` en écriture. `<worktree>/data` = jonction vers
`D:/SKULD/data` (LECTURE SEULE). Prédictions phase 1 de référence : `D:/SKULD/out/preds/1d/...`.
Tes sorties d'expérience : `out/` de TON worktree (gitignoré), jamais `D:/SKULD/out`.
Python : `D:/SKULD/.venv/Scripts/python.exe` ; interdit `python -c` / heredocs / pip.
Tests : `cd /d/SKULD_wt/exp-direction && D:/SKULD/.venv/Scripts/python.exe -m pytest tests -q -o addopts="--import-mode=importlib"`.

## À livrer (branche wt/exp-direction)

### 1. Prior de dérive π (approche A1 de direction.md)
Dans `scripts/run_heads.py` (fonction `run_task`, bloc ① b) : `pi_code = (n_code·br_code + k·br_glob) /
(n_code + k)` avec k=1000, `br_code` = moyenne de `dir_h{h}` sur le train purgé du fold, `br_glob` = moyenne
globale du train. Écrire dans les prédictions la colonne `p_dir_prior` (= π). Variante offset (w=0.5) :
`p_dir_offset = sigmoid(logit(p_dir) + w·(logit(pi) − logit(base_p_dir)))`, colonne `p_dir_offset`.

### 2. Direction régularisée sans `code` (approche A2)
Flag CLI `--dir-variant {prod,reg,prior,offset}` (ou paramètre de `run_task`) :
- `reg` : LightGBM `num_leaves=15, learning_rate=0.03, n_estimators=300, min_child_samples=1000,
  subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=5.0`, sans la colonne catégorielle `code`
  (`src/skuld/models/common.py::make_X(..., drop_code=True)` ou équivalent), mêmes folds/early stopping ;
- `prior` : p_dir = π (pas d'entraînement binaire) ; `offset` : p_dir prod + offset ci-dessus.
La tête prod reste le défaut (aucune régression).

### 3. Cibles cross-sectionnelles généralisées
Run `run_heads.py` seed 0, h=5 et h=20, 5 folds, pour produire `p_dir_cs`, `mu_z_cs`, `qz_cs_*`
(code déjà présent ; vérifier qu'il tourne pour les 5 folds — il manque f2..f5 h20 et tout h5).
Écrire dans `out/preds_v2/1d/h{h}/...` (worktree) SANS écraser les prédictions de référence.

### 4. Évaluation
Dans `scripts/eval_heads.py` : ajouter au bloc direction (sans casser les champs existants) :
log-loss/AUC/BSS/ECE vs `base_p_dir` ET vs `p_dir_prior`, par fold ; et un bloc CS : IC de rang
quotidien de `mu_z_cs` / `p_dir_cs` vs `z_h_cs` avec t HAC lag h−1 (moyenne par date). Écrire
`reports/exp_direction_v2.json` via `scripts/exp_direction_v2.py` (CLI simple) qui agrège :
tableau variantes × (h, log-loss, Δ vs base, Δ vs prior, AUC) pour h=1 (prod vs reg),
h=5/20 (prod vs prior vs offset), et IC CS h=5/20 par fold.
Tests unitaires : π (formule, k=1000, bornage), logit offset (identité si π=base).

### 5. Rapport
`docs/EXP_DIRECTION_V2.md` dans le worktree (≤ 80 lignes, français) : fait, chiffres mesurés
(avant/après, par fold), limites, prochaine étape. Réponse finale ≤ 20 lignes : commits (hash + sujet),
chiffres clés, fichiers, reste.

## Contraintes
- Pas de nouvelles dépendances ; style du dépôt ; aucun chiffre inventé (chaque chiffre = sortie réelle citée).
- Si un run dépasse ~20 min, découpe par horizon (`--horizons 5`, puis `20`) et rapporte le temps.
