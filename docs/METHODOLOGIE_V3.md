# SKULD v3 — Méthodologie de travail (skills, mémoire, sous-agents, git, analyse et critique)

Écrit le 23/12/2026. S'applique à toute la refonte v3 (et remplace les règles éparses de la
phase 2 pour les nouveaux travaux). À relire en début de session et à chaque vague.

---

## 1. Skills à charger (outil Hermes : `skill_view(name=...)`)

### Cœur (obligatoires avant de coder / évaluer)
| skill | usage |
|---|---|
| `backtest-evaluation-audit` | grille d'audit d'un backtest — **avant** de croire un chiffre |
| `financial-dataset-audit` | avant de faire confiance à un jeu de données |
| `market-data-source-qualification` | qualifier les sources (coûts réels, historiques) |
| `parallel-agent-orchestration` | organiser la vague de sous-agents |
| `token-efficient-workflow` | lectures par lot, scripts plutôt que lecture ligne à ligne |
| `plan` | écrire le plan de vague dans `.hermes/plans/` |
| `systematic-code-review` | revue fichier par fichier avant merge |
| `merge-reconciler` | résolution neutre des conflits entre branches |
| `hermes-agent` | config délégation / profils / outils |

### Recherche (papers, littérature, web)
- `deep-research`, `literature-search-arxiv`, `read-arxiv-paper`, `arxiv`
- `web-search`, `tavily-search`, `firecrawl`, `parallel-cli`, `scrapling`, `agent-browser`, `playwright-cli`
- `youtube-transcript`, `watch-video`
- `last30days`, `news-search`, `rss-feeds`
- `github-repo-management`, `github-auth`, `github-pr-workflow`, `github-code-review`

### Outils docs
`technical-design-document`, `docx`, `pdf-generation`, `huggingface-hub`, `weights-and-biases`.

**Règle** : le skill se charge **avant** le travail, pas après un incident. Chaque doc/expérience
cite les skills utilisés quand pertinent.

---

## 2. Mémoire et base de connaissances

- **KB** (`C:/Users/User/hermes-kb/`) : `INDEX.md` (registre) ; `projects/skuld.md` (dossier
  canonique du projet, à mettre à jour après chaque vague) ; `conventions.md` (les règles de
  livrables). **Lire le dossier du projet avant d'agir sur le projet.**
- **Mémoire interne** : uniquement les faits stables (préférences, environnement). Pas de
  détails de projet — ils vivent dans la KB.
- **Règles locales** : `D:/SKULD/.hermes.md` (chargé automatiquement).
- **Après chaque vague** : mettre à jour `docs/PHASE2_PLAN.md` ou `docs/ROADMAP_V3_WORK.md` (état
  des étapes), `docs/RESULTS.md` (chiffres), `docs/TRIALS_V3.md` (N), `hermes-kb/projects/skuld.md`.
- **Chaque chiffre** publié dans un rapport à Jovanny cite sa source (script + JSON + doc).

---

## 3. Git et versionning

- **Branches** : `main` (référence phase 1) et `phase2` (état de la phase 2, tag `phase2-final`).
  Pour la refonte v3 : **créer une branche `v3`** (ou `phase3`) depuis `phase2` — ne rien mélanger
  à `phase2` sauf demande explicite.
- **Un worktree + une branche par expérience** :
  `git worktree add D:/SKULD_wt/<nom> -b wt/<nom> v3`
  + jonction Windows `data` (lecture seule : `mklink /J` ou `_winapi.CreateJunction`) et un
  dossier `out/` gitignoré dans le worktree.
- **Les sous-agents** committent **atomiquement dans leur worktree** ; jamais de push, jamais de
  merge dans `v3`/`phase2`/`main`. L'orchestrateur relit, teste (`pytest tests -q -p no:warnings`),
  merge, retire le worktree (`git worktree remove … --force`), nettoie la branche.
- **Commits atomiques**, message en anglais, type clair : `feat(scope): …`, `fix(scope): …`,
  `docs(scope): …`, `test(scope): …`, `reports(scope): …` ; les chiffres clés dans le message
  (ex. « SR 2.288 h5, folds 5/5 »).
- **Jamais** `data/` ni `out/` commités ; jamais un worktree laissé avec des fichiers non commités.
- **Tags** pour les jalons : `v3-phase0`, `v3-approach1`, `v3-approach2`, `v3-final`.
- **Nettoyage après vague** : supprimer les branches `wt/*` fusionnées, `git worktree prune`,
  `git gc --prune=now`, vérifier `git worktree list` et `git status`.

---

## 4. Sous-agents (délégation)

- **Deux types d'agents** :
  - *recherche* : lisent, écrivent **seulement** `docs/research/<sujet>.md` (pas de code) ;
  - *implémentation* : leur worktree, brief `docs/briefs/<nom>.md`, code + tests + rapport
    `docs/EXP_*.md` + commits atomiques.
- **Tâches étroites** : 30–60 min max par agent ; un brief contient : contexte, chemins, faits
  vérifiés (chiffres cités), tâche précise, règles dures, livrables attendus, critère de fin.
- **Débit** : **2–3 agents lourds simultanés maximum** (HTTP 429 du provider) ; les agents de
  recherche légers peuvent être plus nombreux. Un agent = un worktree = un sujet disjoint ; jamais
  deux agents sur le même fichier.
- **Résilience aux 429 / coupures** : commit après chaque jalon (~10 min) ; chaque agent écrit
  `docs/briefs/<nom>_STATUS.md` (fait / en cours / commande de reprise). Si un agent meurt :
  `git status` + lire STATUS + `pytest` + commit + **relance d'une continuation étroite** (pas
  de redépart de zéro).
- **Aucune clarification** : l'agent lit le code, décide, documente ; s'il est bloqué : écrit le
  blocage dans STATUS et rend la main. L'orchestrateur seul merge, seul écrit sur la branche
  d'intégration, seul pose les rapports à Jovanny.
- **Modèle** : par défaut le modèle gratuit `deepseek/deepseek-v4.1-flash-1214-free` ;
  `z-ai/glm-5.3` sur OpenRouter est bloqué (HTTP 402 — crédits épuisés) — ne pas réutiliser sans
  recharge.
- **Provenance** : chaque agent doit citer ses sorties réelles (commande, fichier) ; aucun chiffre
  inventé ; les chiffres venant d'anciens harnais sont marqués comme tels.

---

## 5. Méthode d'analyse et de critique (le juge)

### 5.1 Le harnais propre (hérité de la phase 2, `src/skuld/evalp.py`)
Tout chiffre passe par : grille jours ouvrés, périodes disjointes, rendements simples, filtre
spread pré-test, coûts réels + stress ×2/×3, HAC, benchmark EW passif, bêta/alpha, Sharpe couvert
roulant, DSR à **N compté** (`docs/TRIALS_V3.md`), null permutation par date, SPA/Reality Check.
**Rien n'est sélectionné sur le test.** Split temporel strict, purge = h barres, aucune fuite.
Tout chiffre issu d'un ancien harnais est marqué comme tel.

### 5.2 Critique systématique (avant de croire un résultat)
Pour chaque résultat proposé, répondre par écrit :
1. **Fuite ?** — la feature/label utilise-t-elle une donnée > t ? (test explicite, pas intuition)
2. **Évaluation ?** — coûts réels ? benchmark EW ? bêta ? DSR à N ? null ? stress ×2/×3 ?
3. **Donnée ?** — historique commun ? trous ? sauts ? actif sans volume ?
4. **Cible ?** — le label est-il aligné avec le trading qu'on veut faire (close→close, h=20) ?
5. **Modèle ?** — hyperparamètres hérités ou choisis ? surapprentissage ? seeds ? sur 2 folds ?
6. **Économie** — le résultat survit-il au net après coûts, au benchmark, à la capacité ?
Si une réponse manque : **le résultat n'est pas retenu**, on l'écrit et on continue.

### 5.3 Registre des essais
`docs/TRIALS_V3.md` : 1 essai = 1 variante pré-enregistrée, N compté, DSR à ce N ; les
variantes d'ajustement (paramètres sur train/validation) sont des essais aussi ; le DSR ne doit
jamais être rapporté avec un N inférieur au nombre d'essais réellement évalués.

### 5.4 Échecs et culs-de-sac
Écrits dans `docs/EXP_*.md` (hypothèse, résultat, cause, expérience suivante). Liste noire
existante à ne pas refaire : direction binaire absolue, cible σ_GARCH 7 niveaux, V1 division
par β, méta-labeling, TSMOM/SMA200 (version phase 1), conformal pour l'enveloppe, V1 hystérésis
sur le score rank, calibration conditionnelle au régime de vol.

### 5.5 Revue croisée
- **Avant merge** : relecture du code par l'orchestrateur (fichier par fichier), tests verts,
  `git diff` relu, rapport relu.
- **Chiffres** : vérifier une second fois par un run de réplication (comme P1 répliqué à
  l'arrondi près).
- **Rapport à Jovanny** : en français, court, **chiffres + verdict + suite**, après chaque vague ;
  en cas d'échec : diagnostiquer (évaluation ? donnée ? cible ? modèle ? hypothèse ?) et en
  tirer l'expérience suivante.

---

## 6. Règles d'environnement (héritées, non négociables)

- Python du projet : `D:/SKULD/.venv/Scripts/python.exe` uniquement ; **interdit `python -c`,
  heredocs, pip en commande** ; écrire des `.py` via `write_file`, exécuter `python <script>`.
- Tests : `D:/SKULD/.venv/Scripts/python.exe -m pytest tests -q -p no:warnings`.
- PC instable (~15 crashs/j) : runs longs sur secteur, état persisté (checkpoints JSON), reprise
  par script (`--skip-train`, etc.).
- `data/` = données partagées en lecture seule (jonction dans les worktrees) ; `out/` local.
- `/d/SKULD_wt` : pas de dossier persistant — on nettoie les worktrees après merge.

## 7. Boucle de travail par vague (à suivre)

1. Choisir l'étape suivante de `docs/ROADMAP_V3_WORK.md` (une seule vague à la fois).
2. Écrire brief(s) `docs/briefs/<nom>.md` + worktree(s) + lancer 2–3 agents max (ou faire soi).
3. Récolter : `git status`, tests, JSON(s), doc(s), STATUS.
4. Ordonner : relecture, réplication d'un chiffre, tests, merge dans `v3`, nettoyage worktree.
5. Mettre à jour : ROADMAP (étape cochée), RESULTS, TRIALS_V3, KB, plan de vague suivant.
6. Rapport court à Jovanny (chiffres + verdict + suite ou question qui lui appartient).
