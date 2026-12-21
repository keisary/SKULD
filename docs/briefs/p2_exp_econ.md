# Brief — worktree wt/exp-econ (SKULD phase 2, vague B)

## Contexte
Audit (`docs/research/eval_audit.md`) : le harnais corrigé `src/skuld/evalp.py` + `scripts/eval_clean.py`
(Sharpe 0.907 seed 0, t_hac 3.34) est fiable en comptabilité, mais le résultat n'est pas un résultat de
skill : sur le même univers l'équipondéré long-only passif fait Sharpe 0.999 (t 3.63) ; la stratégie
a un bêta de 1.149 (t 9.49) contre ce marché, un alpha de t 0.78, un Sharpe couvert de 0.245 (t 0.87) ;
la jambe longue a un bêta 2.67 contre 0.26 pour la jambe courte (le « dollar-neutral » est long
indices/crypto, short FX crosses) ; DSR 0.62 à N=173 essais comptés. Détails dans le rapport
(§2 lignes 5–7, §3).

## Ta zone de travail
Worktree `D:/SKULD_wt/exp-econ` (branche `wt/exp-econ`). Tu commites TOI-MÊME ici (dérogation
explicite : commits atomiques `feat(...)`, `test(...)`, `docs(...)`), pas de push, pas de merge,
jamais d'écriture dans `D:/SKULD`. `<worktree>/data` = jonction vers `D:/SKULD/data` (LECTURE SEULE).
Prédictions phase 1 : `D:/SKULD/out/preds/1d/...` ; `data/spreads_pre2016.csv` et `data/spreads.csv`
existent (lecture). Sorties : `out/` de ton worktree + `reports/` de ton worktree (les JSON de rapport
sont commités).
Python : `D:/SKULD/.venv/Scripts/python.exe` ; interdit `python -c` / heredocs / pip.
Tests : `cd /d/SKULD_wt/exp-econ && D:/SKULD/.venv/Scripts/python.exe -m pytest tests -q -o addopts="--import-mode=importlib"`.

## À livrer (branche wt/exp-econ)

### 1. Diagnostic de benchmark dans le harnais (obligatoire, avant toute variante)
Étendre `src/skuld/evalp.py` et `scripts/eval_clean.py` (params CLI par défaut inchangés) pour rapporter
avec le même harnais (grille jours ouvrés, périodes disjointes, coûts) :
- **benchmark passif EW long-only** du même univers filtré (poids 1/N par date de rebalance, mêmes
  coûts de rotation) : Sharpe, t HAC, vol, maxDD, par fold/année ;
- **bêta** de la stratégie sur ce benchmark (OLS des rendements de période, t HAC), **alpha** par
  période (t HAC), **Sharpe couvert** = rendement stratégie − bêta·benchmark (bêta estimé en
  roulement, fenêtre expansive ou 2 ans, et à titre de diagnostic bêta pleine période) ;
- **DSR avec N compté** : ajouter un paramètre `--n-trials` et un registre `docs/TRIALS.md` (ou
  constante) listant les essais déjà évalués (le rapport d'audit en compte 173 : 93 econ + 15 xsec +
  20 xsec_variants + 45 meta — vérifier dans les rapports/`_scratch/research_eval/s04_out.txt`) ;
  DSR calculé à N compté + variance empirique.
Écrire `reports/eval_clean_diag_1d.json` (ou champs ajoutés à eval_clean) et l'afficher.

### 2. Variante pré-enregistrée unique : neutralisation du bêta (V1)
Construction : pour chaque date de rebalance t, bêta_i estimé sur les rendements quotidiens des
250 jours précédant t (régression de l'instrument sur le benchmark EW du panneau, données ≤ t) ;
poids `w_i = rang_signé_i / bêta_i` normalisés (somme nulle, exposition brute 1), top/bottom q
inchangés (15 %), inv-vol et EMA inchangés, mêmes coûts/filtre spread pré-2016 (`--spread-file
data/spreads_pre2016.csv`) que le chiffre de référence 0.820. Variante V2 optionnelle (même
construction, sans neutralisation = référence) déjà connue.
Évaluer V0 (référence) et V1 avec le harnais complet + benchmark/alpha/bêta couverts ; **déclarer
les deux variantes dans le comptage d'essais** (N = 173 + 2 = 175).
Critère de passage pré-enregistré (celui de l'audit) : alpha t > 2 **et** Sharpe couvert > 0.5.

### 3. Rapport
`docs/EXP_ECON_V2.md` (≤ 80 lignes, français) : table V0 vs V1 vs passif (Sharpe, t, bêta, alpha t,
Sharpe couvert, DSR à N compté), verdict, limites. `reports/exp_econ_v2_1d.json`.
Tests : ajouter aux tests existants (benchmark EW toy : poids égaux, P&L exact ; alpha/bêta toy sur
séries synthétiques ; neutralisation : bêta résiduel ≈ 0 sur un exemple jouet).

## Contraintes
- Pas de nouvelles dépendances ; style du dépôt ; chaque chiffre cité = sortie réelle citée.
- Réponse finale ≤ 20 lignes : commits (hash + sujet), chiffres clés (V0/V1/passif), fichiers, reste.
