# Brief — SKULD v3 Phase 3bis : approche A2 refaite en PyTorch sur GPU (worktree `wt/v3-a2g`)

## Contexte — pourquoi ce brief
L'approche A2 (réseau panel multi-actifs, cf. `docs/EXP_V3_APPROACH2.md`) a été réalisée en
**NumPy pur sur CPU** parce que `torch` était absent du venv et que le sous-agent n'avait pas le
droit d'installer. **C'était une erreur** : `torch 2.6.0+cu124` est désormais installé dans
`D:/SKULD/.venv` (CUDA OK, **GTX 1660 Ti 6 Go**, capability 7.5). Il faut **refaire l'entraînement
sur GPU** avec PyTorch, proprement, et évaluer au même harnais.

## Ce qui existe déjà (à réutiliser, dans ton worktree depuis main)
- `src/skuld/models_v3/panel_tf.py` (Transformer NumPy : 60 j en patches, attention cross-actifs)
  et `panel_mlp.py` (Panel MLP/DeepSets) — la référence NumPy, mêmes définitions.
- `scripts/exp_v3_panel_tf.py`, `scripts/exp_v3_panel_mlp.py` — préparation des données, labels
  rang h=20 (z_h20_cs), folds v3, évaluation (harnais `evalp`, `run_cs_portfolio` invvol q=0.15).
- `docs/EXP_V3_APPROACH2.md`, `docs/EXP_V3_PANEL_TF.md`, `docs/EXP_V3_PANEL_MLP.md` — chiffres CPU.
- `docs/CADRAGE_V3_UPDATE_2026-12-23.md`, `docs/ROADMAP_V3_WORK.md`, `docs/METHODOLOGIE_V3.md`,
  `docs/PHASE0_V3_REPORT.md`, `docs/TRIALS_V3.md` (N=20 au 24/12).

## Tâches (dans l'ordre, commit après chaque)
1. **Port PyTorch GPU du Transformer panel** : `src/skuld/models_v3/panel_tf_torch.py` (nn.Module :
   embed des features par actif + encodeur temporel (patches 5 j × 12, attention) + attention
   cross-actifs par date + tête de score par actif), perte rang (listwise/quantiles K=5 ou
   pairwise/softmax sur le rang), AdamW, early stopping validation interne chronologique par fold,
   **seeds 0, 1, 2 au minimum**, `torch.cuda` si disponible (déterminisme : torch.manual_seed +
   cudnn.deterministic).
2. **Script d'expérience** : `scripts/exp_v3_panel_tf_torch.py` — mêmes folds v3, même cible,
   même harnais que `exp_v3_panel_tf.py` ; sort `reports/exp_v3_panel_tf_torch.json`, prédictions
   `out/preds_v3_panel_tf_torch/h20/*.parquet` ; **mesure le temps GPU par fold**.
3. **Évaluation complémentaire bêta-neutre** : évaluer le score du Transformer avec des poids
   **bêta/classes-neutralisés** (le motif `proj_beta_cls` de la phase 2 : cf. `scripts/exp_cs_seed1.py`
   et le module qui expose `weights_projected`) en plus du `run_cs_portfolio` invvol standard.
   Question : le β 0.465 (α t 1.53) de la version CPU tombe-t-il une fois le marché retiré ?
4. **Port MLP (optionnel, si temps)**: `panel_mlp_torch.py` même principe — sinon marquer non fait.
5. **Docs** : `docs/EXP_V3_PANEL_TF_TORCH.md` (comparatif **torch-GPU vs NumPy-CPU** : SR, IC, α t,
   β, DSR, folds, ×2/×3, null ; seeds ; temps) + tes essais comptés dans une section dédiée
   (l'orchestrateur mettra à jour `docs/TRIALS_V3.md`).

## Règles dures
- Python : `D:/SKULD/.venv/Scripts/python.exe` uniquement ; **INTERDIT `python -c`, heredocs, pip**
  (torch est déjà installé — ne rien réinstaller). Écrire des `.py` via write_file, exécuter
  `python <script>` ; tests `pytest tests -q -p no:warnings`.
- Git : commits atomiques dans TON worktree (`wt/v3-a2g`) seulement ; jamais push/merge dans main ;
  jamais `data/` ni `out/` commités. `data/` = jonction lecture seule vers D:/SKULD/data.
- Ne modifie pas les fichiers partagés : `src/skuld/{features_v3,universe_v3,splits_v3,evalp}.py`,
  `data/spreads_v3.csv`, `docs/TRIALS_V3.md`.
- Résilience : commit à chaque jalon (~10 min), `docs/briefs/v3_a2g_STATUS.md` (fait / en cours /
  commande de reprise) ; après coupure : git log/status + STATUS + pytest, puis continue.
- Provenance : chaque chiffre = sortie réelle citée (script + reports/*.json). Aucun chiffre inventé.
  Aucune clarification : lis, décide, documente. GPU partagé : ne pas lancer plusieurs entraînements
  lourds en parallèle (un seul process à la fois) ; si CUDA OOM → réduire batch, pas le modèle par défaut.
